"""Why does the cosine (wrong-schedule) run leave noise behind?

Logs, per sampling step, the size of the model's noise guess and of the
current image, for the true and the cosine run (same noise as Experiment 1).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from sampler import make_noise, sample
from schedules import cosine_alpha_bar, linear_alpha_bar
from stolen import load_stolen_unet


def rms(x):
    return x.pow(2).mean().sqrt().item()


def run_with_trace(unet, alpha_bar, t_labels, start_noise, step_noise):
    """Sample once, recording rms(eps_hat) and rms(x_t) at every step."""
    trace = {"step": [], "eps_rms": [], "x_rms": []}

    def record(i, x, eps_hat):
        trace["step"].append(i)
        trace["eps_rms"].append(rms(eps_hat))
        trace["x_rms"].append(rms(x))

    samples = sample(unet, alpha_bar, t_labels, start_noise, step_noise, on_step=record)
    return samples, trace


def expected_x_rms(alpha_bar, signal_power):
    """What the sampler's arithmetic assumes: sqrt(ab * signal + (1 - ab))."""
    return (alpha_bar * signal_power + (1 - alpha_bar)).sqrt()


def main(num_images=16, num_steps=1000, seed=0, out_path="figures/diag_cosine.png"):
    unet = load_stolen_unet()
    start_noise, step_noise = make_noise(num_images, num_steps, seed)
    step_index = torch.arange(num_steps, dtype=torch.float32)
    schedules = {"true (linear)": linear_alpha_bar(num_steps), "wrong (cosine)": cosine_alpha_bar(num_steps)}

    traces = {}
    for name, ab in schedules.items():
        samples, traces[name] = run_with_trace(unet, ab, step_index, start_noise, step_noise)
        if name == "true (linear)":
            signal_power = samples.pow(2).mean().item()  # power of clean images
    print(f"signal power of true samples: {signal_power:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, ab in schedules.items():
        axes[0].plot(step_index, torch.log(ab / (1 - ab)), label=name)
    axes[0].set_title("log-SNR the sampler assumes at each step")
    axes[0].set_ylabel("ln(ab / (1 - ab))")

    for name, trace in traces.items():
        line, = axes[1].plot(trace["step"], trace["eps_rms"], label=name)
        axes[2].plot(trace["step"], trace["x_rms"], color=line.get_color(), label=f"{name}: measured")
        expected = expected_x_rms(schedules[name][trace["step"]], signal_power)
        axes[2].plot(trace["step"], expected, color=line.get_color(), ls="--", label=f"{name}: arithmetic expects")
    axes[1].axhline(1.0, color="gray", ls=":")
    axes[1].set_title("rms of model's noise guess (ideal = 1)")
    axes[2].set_title("rms of current image x_t")

    for ax in axes:
        ax.set_xlabel("step index t (sampling runs right to left)")
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    Path(out_path).parent.mkdir(exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    for name, trace in traces.items():
        for k in (999, 500, 100, 20, 1):
            j = trace["step"].index(k)
            print(f"{name:15s} step {k:4d}: eps_rms {trace['eps_rms'][j]:.3f}, x_rms {trace['x_rms'][j]:.3f}")


if __name__ == "__main__":
    main()

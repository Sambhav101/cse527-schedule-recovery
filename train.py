"""Train a small class-conditional diffusion model with a chosen schedule.

The result is saved like a "stolen" model: weights in diffusers format, with
the true schedule kept separately in answer_key.json (evaluation only).

Usage:
    python train.py linear                                   # MNIST, noise-predicting
    python train.py linear --prediction v                    # MNIST, v-predicting
    python train.py linear --dataset cifar10 --time unit     # CIFAR, time label t/1000
    python train.py flow --prediction velocity               # MNIST, rectified-flow mixing
    python train.py linear --dataset cifar10 --out /content/drive/MyDrive/cse527/models/x
Re-running the same command resumes from the last checkpoint in --out.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from diffusers import UNet2DModel

from data import load_cifar10, load_mnist
from noising import mix, training_target
from schedules import equivalent_alpha_bar, schedule_coefficients
from stolen import pick_device

SCHEDULES = ("linear", "cosine", "flow")


def dataset_config(name):
    """Images + the U-Net shape that fits them. MNIST ~1.6M params, CIFAR ~9.5M."""
    configs = {
        "mnist": {"load": load_mnist, "unet": {"in_channels": 1, "image_size": 28,
                                               "channels": (32, 64, 64)}},
        "cifar10": {"load": load_cifar10, "unet": {"in_channels": 3, "image_size": 32,
                                                   "channels": (64, 160, 160)}},
    }
    return configs[name]


def time_label_scale(time_scaling, num_steps_t=1000):
    """The number the step index is multiplied by before the model sees it.

    "steps": the model sees t = 0, 1, ..., 999 (the usual DDPM convention).
    "unit":  the model sees t / 1000, i.e. 0 to just under 1.
    """
    return {"steps": 1.0, "unit": 1.0 / num_steps_t}[time_scaling]


def make_unet(num_classes=10, channels=(32, 64, 64), image_size=28, in_channels=1):
    """Small U-Net. 3 blocks = 2 downsamplings (28 -> 14 -> 7, or 32 -> 16 -> 8).

    Class embedding has num_classes + 1 entries: the extra index is the
    "empty" label used for unconditional generation.
    """
    return UNet2DModel(
        sample_size=image_size, in_channels=in_channels, out_channels=in_channels,
        layers_per_block=2, block_out_channels=channels,
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
        num_class_embeds=num_classes + 1,
    )


def empty_label(num_classes=10):
    return num_classes


def train_step(unet, optimizer, x0, t, eps, labels, coeffs, prediction_type="epsilon",
               t_scale=1.0):
    """One step: noise x0 to level t, predict the target (noise or v), MSE against it.

    coeffs = (a, b): picture and noise weight per step, indexed by the integer step t.
    The model is shown t * t_scale.
    All randomness (t, eps, which labels are dropped) is drawn by the caller,
    so this function is deterministic and testable.
    """
    device = unet.device
    x0, eps, labels, t = x0.to(device), eps.to(device), labels.to(device), t.to(device)
    a, b = (c.to(device)[t] for c in coeffs)
    x_t = mix(x0, eps, a, b)
    output = unet(x_t, t.float() * t_scale, class_labels=labels).sample
    loss = torch.nn.functional.mse_loss(output, training_target(x0, eps, a, b, prediction_type))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def update_ema(ema_model, model, decay):
    """EMA: ema <- decay * ema + (1 - decay) * current weights."""
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.lerp_(p, 1 - decay)


def draw_batch(images, labels, batch_size, num_steps_t, p_uncond, gen, num_classes=10):
    """Random images, times, noise and label dropout from one CPU generator."""
    idx = torch.randint(len(images), (batch_size,), generator=gen)
    x0, y = images[idx], labels[idx].clone()
    t = torch.randint(num_steps_t, (batch_size,), generator=gen)
    eps = torch.randn(x0.shape, generator=gen)
    drop = torch.rand(batch_size, generator=gen) < p_uncond
    y[drop] = empty_label(num_classes)
    return x0, t, eps, y


def save_model(unet, schedule_name, coeffs, out_dir, prediction_type="epsilon",
               time_scaling="steps", extra=None):
    """Weights via save_pretrained; the true schedule in a separate answer key.

    alpha_bar is stored as the classic-equivalent a^2 / (a^2 + b^2), so recovered
    schedules of classic and flow models are graded on the same log-SNR scale.
    """
    alpha_bar = equivalent_alpha_bar(*coeffs)
    out_dir = Path(out_dir)
    unet.save_pretrained(out_dir)
    key = {
        "schedule": schedule_name,
        "mixing": "flow" if schedule_name == "flow" else "classic",
        "num_train_timesteps": len(alpha_bar),
        "prediction_type": prediction_type,
        "time_scaling": time_scaling,
        "time_label_scale": time_label_scale(time_scaling, len(alpha_bar)),
        "empty_label": empty_label(),
        "alpha_bar": alpha_bar.tolist(),
        **(extra or {}),
    }
    (out_dir / "answer_key.json").write_text(json.dumps(key))


def save_train_state(path, step, unet, ema, optimizer, gen, losses):
    """Everything needed to continue training exactly where it stopped."""
    torch.save({"step": step, "unet": unet.state_dict(), "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(), "gen": gen.get_state(),
                "losses": losses}, path)


def load_train_state(path, unet, ema, optimizer, gen):
    """Restore a save_train_state file; returns (step, losses)."""
    state = torch.load(path, map_location=unet.device, weights_only=True)
    unet.load_state_dict(state["unet"])
    ema.load_state_dict(state["ema"])
    optimizer.load_state_dict(state["optimizer"])
    gen.set_state(state["gen"].cpu())  # the data generator lives on the CPU
    return state["step"], state["losses"]


def train(schedule_name, out_dir, prediction_type="epsilon", dataset="mnist", time_scaling="steps",
          num_steps=8000, batch_size=128, lr=2e-4, seed=0, ema_decay=0.999, p_uncond=0.1,
          num_steps_t=1000, checkpoint_every=2000, log_every=100):
    device = pick_device()
    config = dataset_config(dataset)
    coeffs = schedule_coefficients(schedule_name, num_steps_t)
    t_scale = time_label_scale(time_scaling, num_steps_t)
    images, labels = config["load"]("train")

    torch.manual_seed(seed)  # same initial weights for every schedule
    unet = make_unet(**config["unet"]).to(device)
    ema = copy.deepcopy(unet).eval()
    optimizer = torch.optim.Adam(unet.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)  # same data order / t / noise for every schedule

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "train_state.pt"
    start, losses = 0, []
    if state_path.exists():
        start, losses = load_train_state(state_path, unet, ema, optimizer, gen)
        print(f"resuming from step {start}", flush=True)

    name = f"{dataset}/{schedule_name}/{prediction_type}/time-{time_scaling}"
    print(f"{name}: {sum(p.numel() for p in unet.parameters()):,} parameters on {device}", flush=True)

    tic = time.time()
    for step in range(start + 1, num_steps + 1):
        x0, t, eps, y = draw_batch(images, labels, batch_size, num_steps_t, p_uncond, gen)
        losses.append(train_step(unet, optimizer, x0, t, eps, y, coeffs, prediction_type, t_scale))
        update_ema(ema, unet, ema_decay)

        if step % log_every == 0:
            recent = sum(losses[-log_every:]) / log_every
            print(f"step {step}/{num_steps}  loss {recent:.4f}  "
                  f"{(time.time() - tic) / (step - start):.3f}s/step", flush=True)
        if step % checkpoint_every == 0 or step == num_steps:
            save_model(ema, schedule_name, coeffs, out_dir, prediction_type, time_scaling,
                       extra={"dataset": dataset, "train_steps": step,
                              "batch_size": batch_size, "seed": seed})
            save_train_state(state_path, step, unet, ema, optimizer, gen, losses)

    (out_dir / "loss.json").write_text(json.dumps(losses))
    print(f"done: {time.time() - tic:.0f}s", flush=True)


def default_out_dir(dataset, schedule, prediction_type, time_scaling):
    """models/<dataset>_<schedule>[_v][_unit], e.g. models/cifar10_linear_unit."""
    parts = [dataset, schedule]
    if prediction_type != "epsilon":
        parts.append(prediction_type)
    if time_scaling != "steps":
        parts.append(time_scaling)
    return "models/" + "_".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("schedule", choices=SCHEDULES)
    parser.add_argument("--dataset", choices=["mnist", "cifar10"], default="mnist")
    parser.add_argument("--prediction", choices=["epsilon", "v", "velocity"], default="epsilon")
    parser.add_argument("--time", choices=["steps", "unit"], default="steps")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--checkpoint-every", type=int, default=2000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out = args.out or default_out_dir(args.dataset, args.schedule, args.prediction, args.time)
    train(args.schedule, out, args.prediction, args.dataset, args.time,
          num_steps=args.steps, checkpoint_every=args.checkpoint_every)


if __name__ == "__main__":
    main()

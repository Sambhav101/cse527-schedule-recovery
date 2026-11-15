"""Train a small class-conditional diffusion model on MNIST with a chosen schedule.

The result is saved like a "stolen" model: weights in diffusers format, with
the true schedule kept separately in answer_key.json (evaluation only).

Usage:  python train.py linear   |   python train.py cosine   |   python train.py linear --prediction v
"""

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from diffusers import UNet2DModel

from data import load_mnist
from noising import add_noise, training_target
from schedules import cosine_alpha_bar, linear_alpha_bar
from stolen import pick_device

SCHEDULES = {"linear": linear_alpha_bar, "cosine": cosine_alpha_bar}


def make_unet(num_classes=10, channels=(32, 64, 64), image_size=28):
    """Small U-Net. 3 blocks = 2 downsamplings (28 -> 14 -> 7).

    Class embedding has num_classes + 1 entries: the extra index is the
    "empty" label used for unconditional generation.
    """
    return UNet2DModel(
        sample_size=image_size, in_channels=1, out_channels=1,
        layers_per_block=2, block_out_channels=channels,
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
        num_class_embeds=num_classes + 1,
    )


def empty_label(num_classes=10):
    return num_classes


def train_step(unet, optimizer, x0, t, eps, labels, alpha_bar, prediction_type="epsilon"):
    """One step: noise x0 to level t, predict the target (noise or v), MSE against it.

    All randomness (t, eps, which labels are dropped) is drawn by the caller,
    so this function is deterministic and testable.
    """
    device = unet.device
    x0, eps, labels = x0.to(device), eps.to(device), labels.to(device)
    ab = alpha_bar.to(device)[t.to(device)]
    x_t = add_noise(x0, eps, ab)
    output = unet(x_t, t.to(device).float(), class_labels=labels).sample
    loss = torch.nn.functional.mse_loss(output, training_target(x0, eps, ab, prediction_type))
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


def save_model(unet, schedule_name, alpha_bar, out_dir, prediction_type="epsilon", extra=None):
    """Weights via save_pretrained; the true schedule in a separate answer key."""
    out_dir = Path(out_dir)
    unet.save_pretrained(out_dir)
    key = {
        "schedule": schedule_name,
        "num_train_timesteps": len(alpha_bar),
        "prediction_type": prediction_type,
        "time_scaling": "integer steps 0..999",
        "empty_label": empty_label(),
        "alpha_bar": alpha_bar.tolist(),
        **(extra or {}),
    }
    (out_dir / "answer_key.json").write_text(json.dumps(key))


def train(schedule_name, out_dir, prediction_type="epsilon", num_steps=8000, batch_size=128, lr=2e-4, seed=0,
          ema_decay=0.999, p_uncond=0.1, num_steps_t=1000, checkpoint_every=2000, log_every=100):
    device = pick_device()
    alpha_bar = SCHEDULES[schedule_name](num_steps_t)
    images, labels = load_mnist("train")

    torch.manual_seed(seed)  # same initial weights for every schedule
    unet = make_unet().to(device)
    ema = copy.deepcopy(unet).eval()
    optimizer = torch.optim.Adam(unet.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)  # same data order / t / noise for every schedule
    print(f"{schedule_name}/{prediction_type}: {sum(p.numel() for p in unet.parameters()):,} parameters on {device}")

    losses, tic = [], time.time()
    for step in range(1, num_steps + 1):
        x0, t, eps, y = draw_batch(images, labels, batch_size, num_steps_t, p_uncond, gen)
        losses.append(train_step(unet, optimizer, x0, t, eps, y, alpha_bar, prediction_type))
        update_ema(ema, unet, ema_decay)

        if step % log_every == 0:
            recent = sum(losses[-log_every:]) / log_every
            print(f"step {step}/{num_steps}  loss {recent:.4f}  {(time.time() - tic) / step:.3f}s/step", flush=True)
        if step % checkpoint_every == 0 or step == num_steps:
            save_model(ema, schedule_name, alpha_bar, out_dir, prediction_type,
                       extra={"train_steps": step, "batch_size": batch_size, "seed": seed})

    Path(out_dir, "loss.json").write_text(json.dumps(losses))
    print(f"done: {time.time() - tic:.0f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("schedule", choices=list(SCHEDULES))
    parser.add_argument("--prediction", choices=["epsilon", "v"], default="epsilon")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    suffix = "" if args.prediction == "epsilon" else f"_{args.prediction}"
    out = args.out or f"models/mnist_{args.schedule}{suffix}"
    train(args.schedule, out, args.prediction, num_steps=args.steps)


if __name__ == "__main__":
    main()

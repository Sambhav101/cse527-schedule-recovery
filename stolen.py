"""Loading the "stolen" model.

Rule: probing / calibration code only ever calls `load_stolen_unet` and
`run_model`. The published schedule lives behind `load_answer_key`, which
only evaluation code (comparing recovered vs. true) is allowed to call.
"""

import json
from pathlib import Path

import torch
from diffusers import UNet2DModel
from huggingface_hub import hf_hub_download


def pick_device():
    """NVIDIA GPU (cuda, e.g. Colab) first, then Apple's GPU (mps), else CPU. Always float32."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_stolen_unet(repo_id="google/ddpm-cifar10-32", device=None):
    """Load ONLY the network weights: no scheduler, no prediction type."""
    device = device or pick_device()
    unet = UNet2DModel.from_pretrained(repo_id, torch_dtype=torch.float32)
    return unet.to(device).eval()


@torch.no_grad()
def run_model(unet, x_noisy, t, class_labels=None):
    """Call the black box: f(x_noisy, t[, label]) -> image-shaped output.

    `t` can be a single number or one value per image. We pass it as a float
    tensor so we can later probe non-integer / differently scaled times.
    `class_labels` is only for conditional models (None for the CIFAR model).
    """
    t = torch.as_tensor(t, dtype=torch.float32, device=x_noisy.device)
    if t.ndim == 0:
        t = t.expand(x_noisy.shape[0])
    if class_labels is not None:
        class_labels = torch.as_tensor(class_labels, device=x_noisy.device)
    return unet(x_noisy, t, class_labels=class_labels).sample


def load_answer_key(repo_id="google/ddpm-cifar10-32"):
    """The TRUE schedule. Evaluation use only.

    For a model we trained ourselves, `repo_id` is its local folder, which
    holds an answer_key.json written at training time.
    """
    local_key = Path(repo_id) / "answer_key.json"
    if local_key.exists():
        key = json.loads(local_key.read_text())
        key["alpha_bar"] = torch.tensor(key["alpha_bar"], dtype=torch.float32)
        return key

    path = hf_hub_download(repo_id, "scheduler_config.json")
    with open(path) as f:
        config = json.load(f)

    num_steps = config["num_train_timesteps"]
    if config["beta_schedule"] != "linear":
        raise ValueError(f"unexpected schedule: {config['beta_schedule']}")
    betas = torch.linspace(config["beta_start"], config["beta_end"], num_steps)
    alpha_bar = torch.cumprod(1 - betas, dim=0)

    return {
        "num_train_timesteps": num_steps,
        "prediction_type": config.get("prediction_type", "epsilon"),
        "betas": betas,
        "alpha_bar": alpha_bar,
        "raw_config": config,
    }

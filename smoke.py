"""Step 1 smoke check: does the stolen model load and run on this machine?"""

import torch

from stolen import load_answer_key, load_stolen_unet, pick_device, run_model


def main():
    device = pick_device()
    unet = load_stolen_unet(device=device)
    num_params = sum(p.numel() for p in unet.parameters())
    print(f"device: {device}, parameters: {num_params:,}")

    x = torch.randn(4, 3, 32, 32, device=device)
    out = run_model(unet, x, 500)
    print(f"output shape: {tuple(out.shape)}, finite: {torch.isfinite(out).all().item()}")

    key = load_answer_key()
    print("answer key config:", key["raw_config"])


if __name__ == "__main__":
    main()

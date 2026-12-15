# Stolen Schedules

Course project for CSE 527 (Computer Vision), Stony Brook University.

To sample from a diffusion model you need more than its weights. You also need the noise schedule, what the network outputs (noise, clean image, v or flow velocity), how time is given to the network, and how image and noise are mixed. This project recovers all four from the weights alone, by probing the model:

1. Add a known amount of noise to some images.
2. Show each noisy image to the model at every possible time label.
3. Keep the label whose clean-image guess has the lowest error.

Doing this at 40 noise levels gives the schedule. A vote across levels finds the output type, and a small search finds the mixing and the label range.

**Report:** [report/cvpr/main.pdf](report/cvpr/main.pdf) (CVPR format, 5 pages).
**Talk:** [slides/pdf/cse527_final_talk.pdf](slides/pdf/cse527_final_talk.pdf).

## Main results

- On eleven models (one pretrained `google/ddpm-cifar10-32`, ten we trained on MNIST and CIFAR-10), the recovered schedule is 0.8 to 6.8 steps off at the median, out of 1000.
- The output type, mixing and label range were found on every model, without looking at the true settings.
- Sampling with a recovered schedule costs 0.2 to 0.6 FID; a wrong schedule costs over 200.
- No training data is needed: CIFAR-100, MNIST digits or the model's own samples work as probe images.
- Limits: the noisiest end of the schedule is not recovered, and only small pixel-space models were tested.

## Code

| File | What it does |
|---|---|
| `calibration.py` | The probing method: noise levels, readings, vote, setup search, order check |
| `schedules.py`, `noising.py`, `sampler.py` | Schedules, the forward noising process, a schedule-agnostic DDPM sampler |
| `recovered_table.py` | Turns probe results into a full 1000-step table for sampling |
| `stolen.py` | Loads a model's weights only; the true settings are kept in a separate file used for grading |
| `train.py` | Trains the small MNIST and CIFAR-10 models, each hiding one setting |
| `experiment1_damage.py` | Damage from a wrong schedule or a constant time label |
| `experiment2_calibration.py` | Recovery on the pretrained CIFAR-10 model |
| `experiment3_mnist.py` | Recovery on the MNIST models |
| `experiment7_recovered_sampling.py` | Sampling with the recovered table |
| `lab/` | Training, calibration (`calibrate_all.py`), FID (`fid.py`) and probe-image tests (`q4_probes.py`) for the CIFAR-10 models |
| `colab/train_cifar.ipynb` | The same CIFAR-10 training on Google Colab |
| `tests/` | Unit tests |
| `report/cvpr/` | LaTeX source of the report |
| `slides/` | Scripts that build the talk |

## Running

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # downloads the public google/ddpm-cifar10-32 weights (~140 MB)
python experiment2_calibration.py
```

Datasets, trained weights and figures are not in the repository (`data/`, `models/` and `figures/` are created when you run the code).

## Use of AI tools

Claude (Anthropic), an AI assistant, was used to generate some of the code for the experiments in this project.

# Recovering a Diffusion Model's Hidden Noise Schedule, Output Type, Time Scaling and Mixing by Probing

Course project for CSE 527 (Computer Vision), Stony Brook University.

**Report:** [report/cvpr/main.pdf](report/cvpr/main.pdf) (CVPR format, 5 pages).

## The problem

To sample from a diffusion model you need more than its weights. Four settings are usually stored outside the weights, in a config file:

1. **Schedule:** which noise level each time label stands for.
2. **Output type:** whether the network predicts the noise, the clean image, *v*, or the flow velocity.
3. **Label range:** whether time is given as 0..999 or 0..1.
4. **Mixing:** how image and noise are combined, classic (`a² + b² = 1`) or flow (`a + b = 1`).

If any of them is wrong, the samples are ruined. This project recovers all four from the weights alone, using forward passes only.

## Method

**Calibration (the schedule).** Because we add the noise ourselves, we know how much there is, and we can ask the model which label fits it best:

1. Pick 40 noise levels, evenly spaced in log signal-to-noise ratio from -10 to 10.
2. At each level, add noise to 64 probe images.
3. Show the same noisy batch to the model at every candidate label, turn its output into a clean-image guess, and measure the error.
4. The label with the lowest error is the model's label for that level.

The 40 (label, noise level) pairs form the recovered schedule. The search is coarse-to-fine: every 20 labels, then every label near the best.

**Output type.** The output is read in all four ways. At each of the 20 middle levels, the reading with the lowest error gets a vote, and the majority wins.

**Mixing and label range.** Before calibrating, both mixings and the label ranges 0..1, 0..10, 0..100 and 0..1000 are tried at three middle levels. The mixing with the lower error is kept, and the smallest label range within 1% of the best error.

**Order check.** A real schedule only goes one way (more noise, larger label). A warning is printed when the recovered table jumps backwards. This needs no answer key.

## Results

Eleven models: the pretrained `google/ddpm-cifar10-32` and ten we trained, five on MNIST and five on CIFAR-10. Each trained model changes one setting of a linear, noise-predicting model. Error is how far the recovered label is from the true one, in steps out of 1000, over the probe levels in the model's trained range (one seed per model).

| Model | Hidden setting | Median error | Max error | Found by probing |
|---|---|---|---|---|
| `google/ddpm-cifar10-32` (pretrained) | linear schedule, noise output | 0.9 | 105 | noise output (20/20 votes) |
| MNIST linear | linear schedule, noise output | 1.2 | 34 | noise output (20/20) |
| MNIST cosine | cosine schedule | 1.7 | 9 | noise output (20/20) |
| MNIST *v* | *v* output | 6.8 | 62 | *v* (20/20) |
| MNIST labels 0..1 | label range | 1.3 | 16 | range 0..1 (8 of 8 runs) |
| MNIST flow | flow mixing, velocity output | 4.9 | 16 | flow, velocity (20/20) |
| CIFAR-10 linear | linear schedule, noise output | 0.8 | 96.8 | noise output (20/20) |
| CIFAR-10 cosine | cosine schedule | 0.9 | 12.1 | noise output (20/20) |
| CIFAR-10 *v* | *v* output | 0.8 | 113.8 | *v* (20/20); the order check warns |
| CIFAR-10 labels 0..1 | label range | 0.9 | 53.0 | range 0..1 (near tie) |
| CIFAR-10 flow | flow mixing, velocity output | 1.1 | 19.9 | flow, velocity (20/20) |

Other findings:

- **Without the mixing and label-range search, probing fails silently.** On the labels-0..1 models the plain test gives a confident table that is 302 (MNIST) and 282 (CIFAR-10) steps off at the median, with no warning.
- **A recovered schedule samples almost as well as the true one.** On the CIFAR-10 linear and flow models (10,000 samples), FID with the recovered table is 0.2 to 0.6 worse than with the true table. A wrong schedule makes FID worse by over 200.
- **No training data is needed.** On the CIFAR-10 linear and flow models, probing with CIFAR-100 images or the model's own samples gives errors close to probing with CIFAR-10 test images, and MNIST digits still work (median 2.0 and 7.8 steps, against 0.8 and 1.1). Smooth gradients do worse, and pure-noise images fail.

**Limits.** The noisiest end of the schedule (true label above about 880) is not recovered well: on the five CIFAR-10 models, every error above 20 steps is there. Only small pixel-space models at 32×32 were tested, each with one seed. Why the CIFAR-10 *v* model has a worse FID (24.2 against 12.4 to 14.6 for the others) is not known.

## Code

| File | What it does |
|---|---|
| `calibration.py` | The probing method: noise levels, readings, vote, setup search, order check |
| `schedules.py`, `noising.py` | Noise schedules and the forward noising process |
| `sampler.py` | A DDPM sampler that takes any schedule table |
| `recovered_table.py` | Turns the 40 probe results into a full 1000-step table for sampling |
| `stolen.py` | Loads a model's weights only; the true settings sit in a separate file used only for grading |
| `train.py` | Trains the small MNIST and CIFAR-10 models, each hiding one setting |
| `data.py`, `probe_sources.py` | Datasets, and probe images from other sources (CIFAR-100, MNIST, noise, gradients) |
| `plotting.py` | Figure helpers |
| `smoke.py` | Checks that the pretrained model loads and runs |
| `experiment1_damage.py` | Damage from a wrong schedule or a constant time label |
| `diagnose_cosine.py` | Why the wrong (cosine) schedule leaves noise in the samples |
| `experiment2_calibration.py` | Recovery on the pretrained CIFAR-10 model; also the calibration entry point used by the other scripts |
| `experiment3_mnist.py` | Sample grids and recovery on the MNIST linear and cosine models |
| `experiment7_recovered_sampling.py` | Sampling with the recovered table |
| `lab/` | CIFAR-10 pipeline: setup, training (`train_all.sh`, or `pc_train.py` without bash), calibration (`calibrate_all.py`), FID (`fid.py`, `make_q7_tables.py`), probe-image tests (`q4_probes.py`), sample grids (`sample_check.py`) |
| `colab/train_cifar.ipynb` | The CIFAR-10 training on Google Colab |
| `tests/` | Unit tests |
| `report/cvpr/` | LaTeX source of the report |

## Running

Python 3 with PyTorch (CUDA, Apple `mps` or CPU).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # downloads the public google/ddpm-cifar10-32 weights (~140 MB)
```

**Pretrained model:**

```bash
python experiment1_damage.py
python experiment2_calibration.py
python experiment7_recovered_sampling.py     # uses the output of experiment 2
```

**MNIST models** (8,000 steps by default; re-running resumes from the last checkpoint):

```bash
python train.py linear
python train.py cosine
python experiment3_mnist.py
```

The other MNIST models are trained with `python train.py linear --prediction v`, `python train.py linear --time unit` and `python train.py flow --prediction velocity`. To probe one with the setup search:

```bash
python -c "import experiment2_calibration as e; from train import empty_label; e.main(model='models/mnist_linear_v', dataset='mnist', class_label=empty_label(), prefix='mnist_v', search_setup=True)"
```

**CIFAR-10 models** (a GPU is needed; about 65 minutes per model on one A100 at 50,000 steps):

```bash
lab/setup.sh                                  # its own venv (.venv-lab), packages, dataset, tests
STEPS=50000 lab/train_all.sh                  # the five models; resumes after an interruption
python lab/calibrate_all.py                   # blind recovery on all five
python lab/fid.py models/cifar10_linear       # FID with the true schedule (~28 min per 10,000 samples on an A100)
```

`lab/time_run.sh` measures training speed first. `colab/train_cifar.ipynb` does the same training on Colab.

**Report:**

```bash
cd report/cvpr && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Datasets, trained weights, logs and figures are not in the repository (`data/`, `models/`, `logs/` and `figures/` are created when you run the code).

## Use of AI tools

Claude (Anthropic), an AI assistant, was used to generate some of the code for the experiments in this project.

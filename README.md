# When Is a Noise Spectrum Enough for Local Denoiser Selection?

Reproduction code for a course research paper using the [ARIS Codex workflows](ARIS.md). The study compares a calibration difference with a surrogate that has exactly the same Fourier magnitude at every frequency. It asks which information is useful for local Monte Carlo SURE. The experiment uses simulated Gaussian measurements on natural image crops. No sensor captures or new network training are claimed.

## Main result

Full bank of 13 outputs on 128 × 128 center crops, 32 × 32 decisions. The 80 photographs come from BSD68 and Set12. Each field has three independent repetitions at a pointwise standard deviation of 25 in 8-bit units. The reported quantity is mean reconstructed-image PSNR in dB. The clean crop only enters evaluation.

| Field | White | Global phases replaced | Block phases replaced | True simulator | Direct pair | Tile oracle |
|---|---:|---:|---:|---:|---:|---:|
| White | 28.539 | 28.548 | 28.546 | 28.544 | 28.541 | 28.601 |
| Horizontal | 23.905 | 26.299 | 26.255 | 26.299 | 26.304 | 26.565 |
| Isotropic | 22.844 | 24.713 | 24.649 | 24.705 | 24.690 | 25.062 |
| Quadrants | 24.236 | 24.991 | 26.157 | 26.192 | 26.185 | 26.463 |
| Ramp | 24.950 | 25.407 | 26.032 | 26.040 | 26.068 | 26.311 |

[Paired differences and image bootstrap intervals](contrasts.csv) · [All classical sensitivity means](sensitivity.csv) · [Regional predictions](projection.csv) · [Protocol](EXPERIMENT_PLAN.md)

For the two nonstationary fields, the direct probe gains 1.194 and 0.661 dB over global phase replacement. Retaining the Fourier magnitude locally reduces the gaps to 0.027 and 0.036 dB. On white noise, running a fixed FFDNet at level 25 scores 28.598 dB and beats local selection. Calibration requires matched, independent exposures and can fail with spatial or amplitude errors.

## Set up

Use a fresh checkout, Python 3.12 and curl. Run commands at the repository root. The code was tested on CPU with the versions in requirements.txt. PyTorch is only needed to recompute the neural outputs and visual examples.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

### Check the supplied measurements without downloading images

    python -m zipfile -e measurements.zip .
    python verify.py
    python analyze.py
    python projection.py
    python tables.py
    python decisions.py
    python distribution.py

The archive unpacks to results/. Extract into a fresh checkout to avoid overwriting local experiments. The verifier checks all 1,200 main records against tile maps with an independent aggregation, plus uniqueness, oracle bounds and row counts for the stress and reuse runs. The main comparison should print 80 image-level wins on each nonstationary field. Analytical and measured biases are both in squared intensity units.

### Run everything from the input images

Use a separate fresh checkout and **skip extracting measurements.zip**. Existing per-field NPZ files are deliberately skipped by the long run.

    python fetch.py
    python checks.py
    python experiment.py --smoke
    python experiment.py
    python stress.py
    python reuse.py
    python analyze.py
    python projection.py
    python tables.py
    python decisions.py
    python verify.py
    python figures.py
    python distribution.py

The last two scripts create the five paper figures. To regenerate images from saved measurements, run fetch.py and then both plotting scripts after the measurement checks. The main experiment took about 500 seconds on the original Apple silicon CPU with four PyTorch threads. Runtime varies. Float32 convolution kernels and decisions near ties can differ across hardware. The packages include platform-specific binary wheels.

## Evidence map

| Files | Purpose |
|---|---|
| experiment.py, network.py, metrics.py | Synthetic observations, finite-difference scoring, FFDNet inference and tile selection |
| results/*_0.npz, *_1.npz, *_2.npz | 15 archives. The stats tensor has shape (80, 6, 13, 8, 8). Axis 1 holds realized error, White, Simulator, Global, Block and Pair. The last axes index mean losses or scores in disjoint 16 × 16 cells. The additive SURE offset cancels. |
| results/main.csv, fixed.csv, runs.csv | Primary PSNR, individual candidates, bank and tile-size ablations |
| results/seed_means.csv, contrasts.csv | Three seed-level means per field, paired comparisons using 10,000 photograph-level bootstrap draws |
| results/projection.csv, score_errors.csv, decisions.csv | Exact regional bias, measured contrasts and quadrant choice counts |
| results/stress.csv, sensitivity.csv | 3,600 classical trials across three scales including the 1,200 overlapping cases at level 25 |
| results/reuse.csv | 480 follow-up trials on the same two sets of nonstationary observations with a single calibration shared per field and repetition |
| workflow.zip | Time-stamped planning outputs, tracking records and analysis notes from ARIS-assisted work |

Repeated root-level CSVs are convenience copies of the corresponding files in measurements.zip. File indices are lexicographic, starting with 68 BSD68 crops and then 12 Set12 crops. Repetitions start at zero. Synthetic noise uses a separate NumPy SeedSequence stream for each role. No externally hosted model service or paid API is required.

## Data and acknowledgment

The test images and pretrained weights remain with their original distributors. See [BSD68 in DnCNN](https://github.com/cszn/DnCNN/tree/e93b27812d3ff523a3a79d19e5e50d233d7a8d0a/testsets/BSD68), [Set12 in KAIR](https://github.com/cszn/KAIR/tree/fc1732f4a4514e42ce15e5b3a1e18c828af47a1e/testsets/set12), the [KAIR FFDNet model definition](https://github.com/cszn/KAIR/blob/fc1732f4a4514e42ce15e5b3a1e18c828af47a1e/models/network_ffdnet.py) and [official weights](https://github.com/cszn/KAIR/releases/tag/v1.0). The manifest pins Git blob IDs and the checkpoint SHA-256. Consult the providers for use terms.

Method references include [Stein (1981)](https://doi.org/10.1214/aos/1176345632), [Monte Carlo SURE](https://doi.org/10.1109/TIP.2008.2001404), [correlated Gaussian SURE](https://doi.org/10.1007/s10851-021-01035-1), [Fourier surrogates](https://doi.org/10.1016/0167-2789(92)90102-S) and [FFDNet](https://doi.org/10.1109/TIP.2018.2839891).

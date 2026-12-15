# Experiment plan

ARIS Codex mirror, experiment-plan. 2026-12-14 (local start).
How much spatial information from one pair of independent same-scene calibration exposures is useful in local Monte Carlo SURE? Use their normalized difference directly, with no learned noise model. Evaluate simulated measurements only.

## Claim map

| Claim | Alternative explanation | Minimum evidence |
|---|---|---|
| C1. A matched calibration difference should reduce local selection regret under colored Gaussian noise compared with an amplitude-correct white probe. | Medium or high noise level alone explains the effect. | Identical per-pixel variance, same candidate bank and call count, white control, independent matched generator. |
| C2. Spatial arrangement should matter when correlation changes within the image. | Global power spectrum suffices. | Compare with exact global magnitude preservation and local phase randomization. Seek a gain against global on spatially varying fields, and examine stationary counterexamples. |

## Scope and blocks

1. Verify finite differences and covariance weights on a toy linear problem. Confirm that flat calibration offsets cancel, noise draws are independent and data match source hashes. Stop and debug on failure.
2. Main table. All 68 BSD68 and 12 Set12 center crops (128 square), three independent repetitions (0,1,2). White, horizontal, separable blur, four quadrants, continuous white-to-blur transition. Standard deviation 25 everywhere in 8-bit units. No clipping. Direct, white, independent simulator, global and 32-square local Fourier phase controls. Forward step 0.01 times the noise probe. Score each of sixteen 32-square regions. Main metric is mean image PSNR and paired PSNR difference with image-cluster bootstrap intervals after averaging the three draws. Also report exact selection and regret to a tile-wise hindsight reference. Strong reference is a fixed pretrained FFDNet at the true marginal scale. No training or grid tuning.
3. Mechanism. Same data, use global decisions, neural-only and classical-only candidate subsets. Score coarser and finer tiles. Diagnose score bias and distinguish a useful control from a novel estimator. A tie with local spectra supports the locality interpretation.
4. Robustness. Check calibration amplitude errors, number of pairs, spatial displacement and reusing one pair across photos. Use a separate lighter classical bank to permit controlled sweeps (additional noise levels 15 and 40). Report loss of benefit under mismatch. Extra: finite step sensitivity.
5. Qualitative successes and failures, include a representative case selected by median gain. Keep all non-favorable results. If white performs equally well for colored noise, narrow or reject C1. If global phase ties direct on the nonstationary tasks, reject C2.

## Order and budget

| Stage | Test | Cost estimate | Gate |
|---|---|---|---|
| M0 | Data checks, affine toy and single-case smoke | under 1 CPU minute | finite scores, correct ordering and formula |
| M1 | White and ordinary matched baselines together with paired main comparisons | 8 to 20 CPU wall minutes | 1,200 unique records |
| M2 | Re-aggregate stored task scores and ablate | 1 minute | nested oracle consistent |
| M3 | Calibration stress tests | 2 to 6 minutes | all settings complete |
| M4 | Figures and audit | several minutes | recompute from saved records |

No GPU budget. The network is a fixed candidate source. No claim of a new denoiser, real-sensor validation, or a general advantage over covariance-aware SURE. An adaptive minimum can be optimistic even when each score is unbiased. Different photos receive fresh calibration unless explicitly testing reuse.

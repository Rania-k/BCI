# Roadmap: next improvements

Status on 23 December 2026: notebook 03 protocol A is complete (ensemble 77.9%, kappa 0.71, 9 participants). Protocols B and C still need participants 1 and 6.

## 1. Finish protocols B and C (about 20 min of GPU)
- Open `03_advanced_pipeline.ipynb` from GitHub, keep `USE_DRIVE = True`, then Run all.
- Protocol A is skipped automatically; only participants 1 and 6 of B/C are re-run.
- Then update the README results table with the complete B/C numbers.

## 2. Repeat with 3 random seeds (about 3 × 2.5 h of GPU)
- Deep-model results move a few points between runs (participant 1 EEGNet: 0.80, then 0.74).
- Run seeds 42, 1 and 2 and report mean ± standard deviation for every model.
- Keep every run; never report only the best seed.

## 3. Non-transductive version of the ensemble (CPU-friendly part first)
- Current re-centering uses the unlabelled trials of session 2 (transductive).
- Add a variant that re-centers with session 1 statistics only, as a real-time BCI would have to.
- Report both numbers side by side.

## 4. ATCNet closer to the original paper
- Our ATCNet averages 70%; published results are higher.
- Try 250 Hz (no downsampling) and the original 4.5 s window; check training length and validation split.
- Needs more GPU memory and time.

## 5. Smaller items
- Statistical comparison of every model pair (Wilcoxon, corrected for multiple comparisons).
- Confusion matrices per protocol (which classes are confused, e.g. feet versus tongue).
- Add a leakage demonstration to notebook 01: time-point split versus trial split, to show where the earlier ~86% came from.
- A second dataset (for example BNCI2014_004 / BCI IV 2b) to check that conclusions generalise.

## How to describe the current results honestly
Riemannian + deep-learning ensemble, 77.9% (kappa 0.71) session 1 → session 2 on BCI Competition IV 2a, better than the baseline for all 9 participants (Wilcoxon p = 0.004); re-centering uses unlabelled test-session data. Not state of the art, not a new architecture.

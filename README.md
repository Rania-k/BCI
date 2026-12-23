# Deep learning for motor-imagery EEG: from a random split to cross-subject decoding

**Rania Kherba** · BSc (Hons) Computer Science· [github.com/Rania-k](https://github.com/Rania-k)

This repository contains my work on decoding **imagined movements from EEG** with the public **BCI Competition IV 2a** dataset (9 participants, 22 EEG channels, 4 classes: left hand, right hand, feet, tongue).

It has two parts:

| Notebook | What it does | Open |
|---|---|---|
| [`01_baseline_reproduction.ipynb`](01_baseline_reproduction.ipynb) | Re-implements my original experiments: Conv1D CNN, SimpleRNN, deep belief network (stacked RBMs) and a variational autoencoder (VAE) that generates synthetic EEG. Then runs a **leave-one-subject-out reality check**. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rania-k/BCI/blob/main/01_baseline_reproduction.ipynb) |
| [`02_improved_pipeline.ipynb`](02_improved_pipeline.ipynb) | Rebuilds the study with honest evaluation and current methods: MNE/MOABB preprocessing, CSP + LDA, Riemannian tangent space, **EEGNet**, **Euclidean alignment** for cross-subject transfer, and a **quantitative evaluation of synthetic EEG** with a class-conditional VAE. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rania-k/BCI/blob/main/02_improved_pipeline.ipynb) |
| [`03_advanced_pipeline.ipynb`](03_advanced_pipeline.ipynb) | Pushes accuracy further: longer motor-imagery window, per-session re-centering, filter-bank tangent space, EEGNet with augmentation, **ATCNet** (attention + temporal convolutions), an ensemble, and **few-shot calibration** of a cross-subject model with 48 trials from a new person. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rania-k/BCI/blob/main/03_advanced_pipeline.ipynb) |

## Why two notebooks

In my first experiments, a SimpleRNN reached about **86% validation accuracy**. Looking more closely, I realised the data had been split **by random trials**, so recordings from the same participants were in both the training and validation sets. That result measures how well a model recognises people it has already seen, not how well it decodes the brain activity of a new person.

The same imagined movement can produce very different EEG patterns in different people. Notebook 01 makes this visible with a leave-one-subject-out test; notebook 02 is built around it.

## Methods

**Data and preprocessing** (both notebooks): BCI Competition IV 2a via [MOABB](https://github.com/NeuroTechX/moabb) (`BNCI2014_001`), band-pass filtering, the 0.5–2.5 s window after the cue, resampling to 128 Hz.

**Notebook 01 (reproduction)**
- Conv1D CNN: Conv1D (64 filters, kernel 2) → max-pooling → dense (50, L2) → dropout (0.5) → softmax; EarlyStopping and ReduceLROnPlateau
- SimpleRNN (50 units, ReLU) → softmax; Adam, categorical cross-entropy
- Deep belief network: two Bernoulli RBMs + logistic regression
- VAE: dense encoder → mean and log-variance → reparameterisation → dense decoder; synthetic EEG compared with real EEG visually and by power spectrum
- Protocols: random trial split (original) and leave-one-subject-out (reality check)

**Notebook 02 (improved)**
- Protocol A: **session 1 → session 2** for each participant (the official competition protocol)
- Protocol B: **leave-one-subject-out** across participants
- Models: CSP + LDA; Riemannian tangent space + logistic regression; **EEGNet-8,2**
- **Euclidean alignment**: each participant's trials are re-centred so their mean covariance is the identity (uses unlabelled data only)
- Metrics: accuracy and **Cohen's kappa**, per participant
- Synthetic EEG: **class-conditional VAE**, evaluated with C3/C4 spectra, a real-vs-synthetic classifier test (AUC) and **train-on-synthetic, test-on-real**

## How to run

Click a Colab badge above, select **Runtime → Change runtime type → GPU**, then **Runtime → Run all**. The dataset (~600 MB) downloads automatically on the first run. Results are saved as CSV files in `results/`.

To run locally: `pip install -r requirements.txt`, then open the notebooks in Jupyter.

## Results

Results are written to `results/`.

| Notebook | Protocol | Best model | Accuracy | Kappa |
|---|---|---|---|---|
| 01 | random trial split | SimpleRNN | 28.3% | 0.04 |
| 01 | leave-one-subject-out | SimpleRNN | 27.8% | 0.04 |
| 02 | session 1 → session 2 | Riemannian tangent space + LR | **66.5%** | **0.55** |
| 02 | leave-one-subject-out | EEGNet + Euclidean alignment | **46.5%** | **0.29** |
| 03 | session 1 → session 2 | Ensemble (TS, filter-bank TS, EEGNet, ATCNet) | **77.9%** | **0.71** |
| 03 | leave-one-subject-out / few-shot calibration | *2 of 9 participants being re-run* | | |

Chance level is 25% (4 balanced classes). Kappa is the official competition metric.

**What the results show**
- With a strict trial-level split, the original CNN, RNN and DBN stay at chance level (notebook 01). The ~86% obtained in my earlier experiments was therefore not reproducible under a clean evaluation.
- Established methods work well within a person across days (66.5%, kappa 0.55), with large differences between participants (45% to 83%).
- Decoding a person the model has never seen is much harder (46.5%); Euclidean alignment helps only slightly.
- Notebook 03 raises session-to-session accuracy from 66.5% to **77.9%** (kappa 0.71) by averaging four models (Riemannian tangent space, filter-bank tangent space, EEGNet, ATCNet), with a 0.5–4 s window and per-session re-centering. The ensemble beats notebook 02's best model for every one of the 9 participants (gains of 6 to 17 points; Wilcoxon signed-rank p = 0.004). Re-centering uses the unlabelled trials of session 2, so this is a semi-supervised (transductive) setting, not a strictly online one.
- The conditional VAE's synthetic EEG is easily distinguished from real EEG (AUC 1.00) but still carries some class information (34% train-on-synthetic, test-on-real, vs 52% train-on-real).

## Next steps

Planned improvements are listed in [ROADMAP.md](ROADMAP.md).

## Citing this work

Author: Rania Kherba. If you use this code or its results, please cite it (see `CITATION.cff`, or use GitHub's "Cite this repository" button).

## References

- Brunner, C. et al. (2008). *BCI Competition 2008 – Graz data set A.*
- Lawhern, V. J. et al. (2018). EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering*, 15, 056013.
- He, H. & Wu, D. (2020). Transfer learning for brain–computer interfaces: a Euclidean space data alignment approach. *IEEE Transactions on Biomedical Engineering*, 67(2), 399–410.
- Barachant, A. et al. (2012). Multiclass brain–computer interface classification by Riemannian geometry. *IEEE Transactions on Biomedical Engineering*, 59(4), 920–928.
- Kingma, D. P. & Welling, M. (2014). Auto-encoding variational Bayes. *ICLR*.
- Hinton, G. E., Osindero, S. & Teh, Y.-W. (2006). A fast learning algorithm for deep belief nets. *Neural Computation*, 18(7), 1527–1554.
- Gramfort, A. et al. (2013). MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience*, 7, 267.
- Jayaram, V. & Barachant, A. (2018). MOABB: trustworthy algorithm benchmarking for BCIs. *Journal of Neural Engineering*, 15, 066011.

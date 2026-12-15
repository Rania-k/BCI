# Deep learning for motor-imagery EEG: from a random split to cross-subject decoding

**Rania Kherba** · BSc (Hons) Computer Science, Albukhary International University · [github.com/Rania-k](https://github.com/Rania-k)

This repository contains my work on decoding **imagined movements from EEG** with the public **BCI Competition IV 2a** dataset (9 participants, 22 EEG channels, 4 classes: left hand, right hand, feet, tongue).

It has two parts:

| Notebook | What it does | Open |
|---|---|---|
| [`01_baseline_reproduction.ipynb`](01_baseline_reproduction.ipynb) | Re-implements my original experiments: Conv1D CNN, SimpleRNN, deep belief network (stacked RBMs) and a variational autoencoder (VAE) that generates synthetic EEG. Then runs a **leave-one-subject-out reality check**. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rania-k/BCI/blob/main/01_baseline_reproduction.ipynb) |
| [`02_improved_pipeline.ipynb`](02_improved_pipeline.ipynb) | Rebuilds the study with honest evaluation and current methods: MNE/MOABB preprocessing, CSP + LDA, Riemannian tangent space, **EEGNet**, **Euclidean alignment** for cross-subject transfer, and a **quantitative evaluation of synthetic EEG** with a class-conditional VAE. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rania-k/BCI/blob/main/02_improved_pipeline.ipynb) |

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

Results are written to `results/` when the notebooks are run. Summary tables will be added here after the full runs.

| Notebook | Protocol | Best model | Accuracy | Kappa |
|---|---|---|---|---|
| 01 | random trial split | | | |
| 01 | leave-one-subject-out | | | |
| 02 | session 1 → session 2 | | | |
| 02 | leave-one-subject-out (with EA) | | | |

## Status and next steps

- [x] Reproduce the original models with a documented pipeline
- [x] Honest evaluation protocols (session-to-session and cross-subject)
- [ ] Full runs and results tables
- [ ] Few-shot calibration with a handful of trials from a new user
- [ ] CVAE data augmentation inside the cross-subject loop

## Related work

These experiments come from a manuscript in preparation with B. Riskhan and K. Hussain (Albukhary International University) on deep learning for brain–computer interfaces.

## References

- Brunner, C. et al. (2008). *BCI Competition 2008 – Graz data set A.*
- Lawhern, V. J. et al. (2018). EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering*, 15, 056013.
- He, H. & Wu, D. (2020). Transfer learning for brain–computer interfaces: a Euclidean space data alignment approach. *IEEE Transactions on Biomedical Engineering*, 67(2), 399–410.
- Barachant, A. et al. (2012). Multiclass brain–computer interface classification by Riemannian geometry. *IEEE Transactions on Biomedical Engineering*, 59(4), 920–928.
- Kingma, D. P. & Welling, M. (2014). Auto-encoding variational Bayes. *ICLR*.
- Hinton, G. E., Osindero, S. & Teh, Y.-W. (2006). A fast learning algorithm for deep belief nets. *Neural Computation*, 18(7), 1527–1554.
- Gramfort, A. et al. (2013). MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience*, 7, 267.
- Jayaram, V. & Barachant, A. (2018). MOABB: trustworthy algorithm benchmarking for BCIs. *Journal of Neural Engineering*, 15, 066011.

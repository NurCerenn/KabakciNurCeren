# Predicting antimicrobial peptides, and the negative-data problem

A machine learning project that predicts whether a short protein (a peptide)
can kill bacteria, and reports a calibrated probability rather than a bare
yes/no.

The project has a second aim. Benchmarks in this field are known to be biased
by how their **negative** examples were chosen: if the non-AMPs happen to be
four times longer than the AMPs, a model can score well by measuring length
and learning no chemistry at all. So the choice of negative set is treated
here as an experimental variable. Every model is trained against four
different negative sets, five times each, and finally tested on data from a
different research group.

**Headline result.** The same model and the same features score anywhere from
0.936 to 0.994 ROC-AUC depending only on which negatives they were shown, and
every model loses much of that when tested on an outside dataset. A frozen
protein language model (ESM-2) is the only approach that holds up: 0.819
ROC-AUC on external, length-matched data against 0.715 for hand-built
features.

## Quick start

```bash
git clone <this repository>
cd FinalProject
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd code
python 01_explore.py
```

Run the scripts in numbered order. Python 3.9 or newer.

The data and the ESM-2 embeddings are committed, so nothing is downloaded and
the language model never has to run. Whole project from a clean clone:

| Script | Runtime | What it does |
|---|---|---|
| `01_explore.py` | ~15 s | Data checks, length and composition figures |
| `02_features_rf.py` | ~4 min | Random forest, feature importance |
| `03_nn.py` | ~3 min | Neural network on the same features |
| `04_transfer_esm.py` | ~1 min | ESM-2 embeddings (cached) + head |
| `05_compare.py` | ~2 min | Curves, calibration, failure analysis |
| `06_external.py` | ~2 min | External validation |

Delete `cache/` to force the embeddings to be recomputed, which takes about
twenty minutes on a CPU and needs `pip install transformers`.

## Repository layout

```
FinalProject/
├── code/
│   ├── amp_utils.py        paths, FASTA reading, dataset construction, metrics
│   ├── features.py         35 physicochemical and composition features
│   ├── esm_features.py     ESM-2 embeddings (the only file needing torch)
│   ├── models.py           model definitions, kept apart from the scripts
│   └── 01_… 06_…           the six steps, run in order
├── data/                   datasets and their provenance (see data/README.md)
├── cache/                  ESM-2 embeddings; committed so a clone runs fast
└── results/                figures and tables; rebuilt by running the scripts
```

## Method

**Data.** AMPBenchmark (Sidorczuk et al. 2022): 1,039 antimicrobial peptides
from DBAASP against negatives drawn by 11 published sampling strategies, in 5
independent replicates — 55 datasets in one file. Four strategies were used,
chosen to contrast the kinds of bias present:

| Negative set | Why it was chosen |
|---|---|
| `AmpGram` | Length-matched to the AMPs and otherwise unremarkable: the honest baseline |
| `iAMP-2L` | Negatives about four times longer than the AMPs |
| `Witten&Witten` | Negatives contain no cysteine whatsoever |
| `ampir-mature` | Negatives capped at 39 residues, biasing length the other way |

**Validation.** Stratified 80/20 split, fixed seed, 5-fold cross-validation
inside the training part, test set scored once. Repeated across the five
replicates, so every number has a spread. A separately assembled dataset was
held back entirely for step 6.

**Metrics.** ROC-AUC, PR-AUC, Matthews correlation coefficient, sensitivity,
specificity, plus a calibration check on the predicted probabilities.

**Models.** A random forest on 35 interpretable features; a small neural
network on the same features; and a classifier on top of frozen **ESM-2**
protein language model embeddings (`facebook/esm2_t6_8M_UR50D`, 320 numbers
per peptide).

## Results

### Step 1 — the negative sets differ enormously

Median negative length runs from 18 residues (`AmpGram`, matching the AMPs) to
78 (`dbAMP`, `iAMP-2L`). `Witten&Witten` negatives contain 0.00% cysteine
against 3.40% in the AMPs. The signal that holds against *every* negative set
is charge: AMPs are 22.6% lysine + arginine against 11–14%, and 3.8% glutamate
+ aspartate against 7.8–13.5%.

`fig1_length_distributions.pdf`, `fig2_composition_amp_vs_ampgram.pdf`,
`fig3_composition_difference.pdf`, `benchmark_summary.csv`

### Steps 2–4 — the same models against four negative sets

ROC-AUC, mean ± sd over five replicates:

| Negative set | Random forest | Neural net (features) | Neural net (ESM-2) |
|---|---|---|---|
| `AmpGram` | 0.945 ± 0.007 | 0.939 ± 0.008 | **0.955 ± 0.006** |
| `iAMP-2L` | **0.994 ± 0.000** | 0.983 ± 0.002 | 0.992 ± 0.001 |
| `Witten&Witten` | 0.964 ± 0.006 | 0.957 ± 0.006 | **0.968 ± 0.001** |
| `ampir-mature` | **0.936 ± 0.010** | 0.922 ± 0.009 | 0.928 ± 0.003 |

Permutation importance explains the pattern. Where `length` ranks out of 35
features: 20th against `AmpGram`, 2nd against `iAMP-2L`, 34th against
`Witten&Witten`, 1st against `ampir-mature`. Against `iAMP-2L` negatives, net
charge falls from 1st place to 26th with negative importance — the model has
stopped using chemistry entirely.

Against the honest baseline the top features are net charge, cysteine content
and hydrophobic moment. Partial dependence shows a threshold rather than a
gradient: predicted P(AMP) is flat until net charge reaches about +2.

`fig4_rf_performance.pdf`, `fig5_rf_importance.pdf`,
`fig6_partial_dependence.pdf`, `fig7_nn_vs_rf.pdf`, `fig8_model_comparison.pdf`

### Step 5 — calibration and failures

All three models are well calibrated; ESM-2 sits almost exactly on the
diagonal, so its output can be read as a probability. 6.2% of held-out
peptides were missed by all three models. The misses are concentrated in
anionic and neutral AMPs, which are 8.4% of the positives and do not follow
the cationic mechanism the models learned. The single most confident "error",
`GRVHRLLRK` at 0.969, is a fragment of buforin II — a real antimicrobial
peptide that appears as a positive in the external dataset. The label is
wrong, not the model.

`fig9_roc_pr.pdf`, `fig10_calibration.pdf`, `baseline_errors.csv`

### Step 6 — does it generalise?

Trained on AMPBenchmark `AmpGram`, tested on an outside dataset with
overlapping sequences removed:

| Model | Internal held-out | External, unmatched | External, length-matched |
|---|---|---|---|
| Random forest | 0.945 | 0.850 ± 0.011 | 0.715 ± 0.009 |
| Neural net (features) | 0.939 | 0.696 ± 0.120 | 0.703 ± 0.016 |
| Neural net (ESM-2) | 0.955 | 0.923 ± 0.005 | **0.819 ± 0.021** |

Internally ESM-2 beat the random forest by 0.010 ROC-AUC. Externally it beats
it by 0.104. The advantage of the protein language model is not that it fits
the benchmark better but that what it learned transfers.

`fig11_external.pdf`, `external_scores.csv`

## Data and citation

See `data/README.md`. The benchmark dataset is from:

> Sidorczuk K, Gagat P, Pietluch F, et al. (2022). Benchmarks in antimicrobial
> peptide prediction are biased due to the selection of negative data.
> *Briefings in Bioinformatics* 23(5):bbac343.

The protein language model is:

> Lin Z, Akin H, Rao R, et al. (2023). Evolutionary-scale prediction of
> atomic-level protein structure with a language model. *Science* 379:1123–1130.

## Author

Nur Ceren Kabakci — final project, Machine Learning in Biology.
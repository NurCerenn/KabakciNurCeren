# Purpose: Shared helpers for the AMP (antimicrobial peptide) prediction project.

# Anything that more than one script needs lives here, so that the numbered
# scripts stay short and readable:

#  * where the data and the results live, on any machine
#  * reading FASTA files
#  * turning AMPBenchmark's headers into a tidy table
#  * building one trainable dataset (positives + one chosen negative set)
#  * the figure style and colours used by every plot
# %%
import os
os.chdir(r"c:\Users\nurce\OneDrive\Masaüstü\MLinBio\KabakciNurCeren\FinalProject\code")
print(os.getcwd())
print([f for f in os.listdir() if f.endswith(".py")])

# %% packages 

from pathlib import Path
import gzip
import re

import numpy as np
import pandas as pd

# %% paths

PROJECT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_ROOT.parent

DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
CACHE_DIR = REPO_ROOT / "cache" 

RANDOM_SEED = 101

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# %%
def find_data_file(pattern):
    """Locate a data file by glob pattern and return its Path."""
    candidates = [
        DATA_DIR,                 # FinalProject/data
        PROJECT_ROOT / "data",    # FinalProject/code/data
        PROJECT_ROOT,
        REPO_ROOT,
        Path.cwd(),
        Path.cwd() / "data",
    ]
    for folder in candidates:
        matches = sorted(folder.glob(pattern))
        if matches:
            return matches[0]
    searched = "\n  ".join(str(folder) for folder in candidates)
    raise FileNotFoundError(
        f"No file matching {pattern!r}. Looked in:\n  {searched}"
    )
# %% reading fasta file

def read_fasta(path):
    """Read a FASTA file and return a list of (header, sequence) pairs.

    FASTA format is: a line starting with '>' holds the name of a sequence,
    and the lines after it hold the sequence itself, possibly wrapped over
    several lines. So we collect lines into a buffer and flush the buffer
    whenever the next '>' arrives.

    The header is returned without its leading '>'. Sequences are upper-cased
    because some databases use lower case to mark low-complexity regions, and
    we treat 'a' and 'A' as the same amino acid.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open

    records = []
    header, chunks = None, []
    with opener(path, "rt") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header, chunks = line[1:], []
            else:
                chunks.append(line.upper())
    if header is not None:                      # don't lose the last record
        records.append((header, "".join(chunks)))
    return records
# %% AMPBenchmark headers

# AMPBenchmark encodes everything we need in the header line. Two shapes exist:
#
#   positive:  DBAASP_10018_AMP=1_rep1
#   negative:  Seq1011_sampling_method=AmpGram_AMP=0_rep3

_LABEL_RE = re.compile(r"AMP=(\d)")
_REP_RE = re.compile(r"_(rep\d+)")
_METHOD_RE = re.compile(r"sampling_method=(.+?)_AMP=")
POSITIVE_LABEL = "positive"

def parse_header(header):
    """Pull (seq_id, label, method, rep) out of one AMPBenchmark header."""
    label_match = _LABEL_RE.search(header)
    rep_match = _REP_RE.search(header)
    method_match = _METHOD_RE.search(header)

    if label_match is None or rep_match is None:
        raise ValueError(f"Header is not in AMPBenchmark format: {header!r}")

    label = int(label_match.group(1))                 # 1 = AMP, 0 = non-AMP
    method = method_match.group(1) if method_match else POSITIVE_LABEL
    return header.split("_")[0], label, method, rep_match.group(1)
# %%
def load_benchmark(path=None):
    """Load AMPBenchmark into a tidy DataFrame, one row per record.

    Columns
    -------
    seq_id    : the identifier from the header
    sequence  : the amino acid sequence, upper case
    length    : number of residues
    label     : 1 for AMP, 0 for non-AMP
    method    : how the negative was sampled ('positive' for the AMPs)
    rep       : 'rep1' .. 'rep5', the replicate the record belongs to
    """
    if path is None:
        path = find_data_file("*AMPBenchmark*.fasta*")

    rows = []
    for header, sequence in read_fasta(path):
        seq_id, label, method, rep = parse_header(header)
        rows.append((seq_id, sequence, len(sequence), label, method, rep))

    return pd.DataFrame(
        rows, columns=["seq_id", "sequence", "length", "label", "method", "rep"]
    )

# %%
NEGATIVE_METHODS = [
    "AMAP", "AMPScannerV2", "AMPlify", "AmpGram", "CS-AMPPred",
    "Gabere&Noble", "Wang-et-al", "Witten&Witten", "ampir-mature",
    "dbAMP", "iAMP-2L",
]

CHOSEN_METHODS = ["AmpGram", "iAMP-2L", "Witten&Witten", "ampir-mature"]

REPLICATES = ["rep1", "rep2", "rep3", "rep4", "rep5"]


# %%
def make_dataset(benchmark, method, rep):
    """Cut one trainable dataset out of the benchmark table.

    Returns a DataFrame with the same columns as load_benchmark(), index reset
    so that row numbers are 0..n-1.
    """
    if method not in NEGATIVE_METHODS:
        raise ValueError(f"Unknown method {method!r}. Expected one of {NEGATIVE_METHODS}")
    if rep not in REPLICATES:
        raise ValueError(f"Unknown replicate {rep!r}. Expected one of {REPLICATES}")

    keep = (benchmark["rep"] == rep) & (
        (benchmark["method"] == POSITIVE_LABEL) | (benchmark["method"] == method)
    )
    return benchmark.loc[keep].reset_index(drop=True)

# %%
def amino_acid_frequencies(sequences):
    """Percentage of each amino acid across a collection of sequences.

    This pools every residue of every sequence and asks what share of them is
    alanine, cysteine and so on. It is a property of the GROUP, not an average
    over sequences, so long sequences contribute more residues. That is the
    right thing when describing what a class looks like overall.

    Returns a pandas Series indexed by the 20 one-letter codes.
    """
    counts = pd.Series(0, index=list(AMINO_ACIDS), dtype=float)
    for sequence in sequences:
        for residue in sequence:
            if residue in counts.index:
                counts[residue] += 1
    total = counts.sum()
    return counts / total * 100 if total else counts


# %% to have more fancy, matching figures I defined the color codes because why not

COLOUR_AMP = "#257de0"        
COLOUR_NONAMP = "#f47230"     
COLOUR_TEXT = "#191919"
COLOUR_MUTED = "#666666"
COLOUR_GRID = "#e6e6e6"

def use_project_style():
    """Set matplotlib defaults so every figure in the repository matches.

    Called once at the top of each plotting script. Keeping it in one place
    means a change to the look of the report is a change to one function.
    """
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelcolor": COLOUR_TEXT,
        "axes.edgecolor": COLOUR_MUTED,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,       
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": COLOUR_GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,         
        "text.color": COLOUR_TEXT,
        "xtick.color": COLOUR_MUTED,
        "ytick.color": COLOUR_MUTED,
        "legend.frameon": False,
    })
# %%
def ensure_results_dir():
    """Create results/ if it is not there yet and return it."""
    RESULTS_DIR.mkdir(exist_ok=True)
    return RESULTS_DIR

# %%
def ensure_cache_dir():
    """Create cache/ if it is not there yet and return it."""
    CACHE_DIR.mkdir(exist_ok=True)
    return CACHE_DIR

# %%evaluation

def evaluate(y_true, y_probability, threshold=0.5):
    """Score predicted probabilities against true labels.

    roc_auc      probability that a randomly chosen AMP is scored above a
                 randomly chosen non-AMP. Threshold-free. 0.5 = coin flip.
    pr_auc       area under the precision-recall curve. More informative than
                 ROC when the positive class is the smaller one.
    mcc          Matthews correlation coefficient: a correlation between
                 predicted and true labels, from -1 to +1. The one number
                 that stays honest under class imbalance.
    sensitivity  share of real AMPs that were found (recall).
    specificity  share of real non-AMPs that were correctly rejected.
    precision    share of predicted AMPs that really are AMPs.
    f1           harmonic mean of precision and sensitivity.
    accuracy     share of all predictions that were right.
    """
    from sklearn.metrics import (
        roc_auc_score, average_precision_score, matthews_corrcoef,
        precision_score, recall_score, f1_score, accuracy_score,
        confusion_matrix,
    )

    y_true = np.asarray(y_true)
    y_probability = np.asarray(y_probability)
    y_predicted = (y_probability >= threshold).astype(int)

    true_negative, false_positive, false_negative, true_positive = \
        confusion_matrix(y_true, y_predicted, labels=[0, 1]).ravel()

    return {
        "roc_auc": roc_auc_score(y_true, y_probability),
        "pr_auc": average_precision_score(y_true, y_probability),
        "mcc": matthews_corrcoef(y_true, y_predicted),
        "sensitivity": recall_score(y_true, y_predicted, zero_division=0),
        "specificity": true_negative / (true_negative + false_positive),
        "precision": precision_score(y_true, y_predicted, zero_division=0),
        "f1": f1_score(y_true, y_predicted, zero_division=0),
        "accuracy": accuracy_score(y_true, y_predicted),
    }


# %%
def split_train_test(dataset, test_size=0.2, seed=RANDOM_SEED):
    """Stratified train/test split of a dataset DataFrame.

    Spare and do not touch the vault. Everything up to then uses cross-validation inside the
    training part.
    """
    from sklearn.model_selection import train_test_split

    train_index, test_index = train_test_split(
        np.arange(len(dataset)),
        test_size=test_size,
        random_state=seed,
        stratify=dataset["label"].to_numpy(),
    )
    return (dataset.iloc[train_index].reset_index(drop=True),
            dataset.iloc[test_index].reset_index(drop=True))
# %%
CACHE_DIR = REPO_ROOT / "cache"


def ensure_cache_dir():
    CACHE_DIR.mkdir(exist_ok=True)
    return CACHE_DIR
# %%

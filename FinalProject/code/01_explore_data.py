# the purpose of this script is to explore and understan the AMP dataset

# Three questions:
#  1. What is actually in the AMPBenchmark file? (its structure is unusual)
#  2. How long are the peptides in each class, and does length alone give the
#     answer away?
#  3. Which amino acids separate AMPs from non-AMPs?

# Outputs (all written to results/):
#  benchmark_summary.csv              one row per negative-sampling method
#  fig1_length_distributions.pdf      length of positives vs each method
#  fig2_composition_amp_vs_ampgram.pdf
#  fig3_composition_difference.pdf


# %% imports and setup
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from amp_utils import (
    load_benchmark, make_dataset, amino_acid_frequencies,
    AMINO_ACIDS, NEGATIVE_METHODS, CHOSEN_METHODS, REPLICATES, POSITIVE_LABEL,
    COLOUR_AMP, COLOUR_NONAMP, COLOUR_MUTED,
    use_project_style, ensure_results_dir, find_data_file, read_fasta,
)

use_project_style()
results_dir = ensure_results_dir()

# %%
# 1. load and check the structure
# This file is not one dataset. It is every combination of 5 replicates with
# the positives and 11 different negative-sampling methods, stacked into one
# FASTA. Reading it takes a few seconds.

benchmark = load_benchmark()
print(f"records in file: {len(benchmark):,}")
print(f"  AMP=1: {(benchmark['label'] == 1).sum():,}")
print(f"  AMP=0: {(benchmark['label'] == 0).sum():,}")
print(f"  replicates: {sorted(benchmark['rep'].unique())}")
print(f"  methods: {sorted(benchmark['method'].unique())}")

# %% data check
positives = benchmark[benchmark["method"] == POSITIVE_LABEL]  #positive records: 5,195  unique peptides: 1,039
unique_positive_sequences = set(positives["sequence"])
print(f"\npositive records: {len(positives):,}  "
      f"unique peptides: {len(unique_positive_sequences):,}")

# %%

for rep in REPLICATES:
    rep_positives = set(positives.loc[positives["rep"] == rep, "sequence"])
    assert rep_positives == unique_positive_sequences, f"positives differ in {rep}"
print("check: the positive set is identical in all 5 replicates")

# check: the positive set is identical in all 5 replicates


# %%
ampgram = benchmark[benchmark["method"] == "AmpGram"]
rep1_negatives = set(ampgram.loc[ampgram["rep"] == "rep1", "sequence"])
rep2_negatives = set(ampgram.loc[ampgram["rep"] == "rep2", "sequence"])
print(f"check: AmpGram rep1 and rep2 share "
      f"{len(rep1_negatives & rep2_negatives)} negative sequences")

# check: AmpGram rep1 and rep2 share 0 negative sequences

# %%
alphabet = set("".join(benchmark["sequence"].head(20000)))
print(f"check: alphabet is {''.join(sorted(alphabet))}")
assert alphabet <= set(AMINO_ACIDS), "unexpected residue codes present"

# check: alphabet is ACDEFGHIKLMNPQRSTVWY

# %%
# per-method summary table

def summarise_group(frame):
    """Descriptive statistics for one set of sequences."""
    frequencies = amino_acid_frequencies(frame["sequence"])
    lengths = frame["length"]
    return {
        "n": len(frame),
        "length_median": lengths.median(),
        "length_min": lengths.min(),
        "length_max": lengths.max(),
        "pct_K_plus_R": frequencies["K"] + frequencies["R"],   # cationic
        "pct_C": frequencies["C"],                             # disulfides
        "pct_E_plus_D": frequencies["E"] + frequencies["D"],   # anionic
    }

# %%

rows = {POSITIVE_LABEL: summarise_group(positives[positives["rep"] == "rep1"])}
for method in NEGATIVE_METHODS:
    group = benchmark[(benchmark["method"] == method) & (benchmark["rep"] == "rep1")]
    rows[method] = summarise_group(group)

summary = pd.DataFrame(rows).T
summary.index.name = "method"
summary.to_csv(results_dir / "benchmark_summary.csv")
print("\n--- replicate 1 summary (the top row is the AMPs) ---")
print(summary.round(2).to_string())

# %%
# figure 1: length distributions

panels = [POSITIVE_LABEL] + NEGATIVE_METHODS
bins = np.arange(0, 155, 5)

figure, axes = plt.subplots(3, 4, figsize=(11, 6.5), sharex=True, sharey=True)
positive_lengths = positives.loc[positives["rep"] == "rep1", "length"]

for axis, panel in zip(axes.flat, panels):
    if panel == POSITIVE_LABEL:
        axis.hist(positive_lengths, bins=bins, density=True,
                  color=COLOUR_AMP, label="AMP")
        axis.set_title("AMPs (positives)", color=COLOUR_AMP)
    else:
        # the AMPs behind, faint, as a fixed reference in every panel
        axis.hist(positive_lengths, bins=bins, density=True,
                  color=COLOUR_AMP, alpha=0.30, label="AMP")
        group = benchmark[(benchmark["method"] == panel) & (benchmark["rep"] == "rep1")]
        axis.hist(group["length"], bins=bins, density=True,
                  histtype="step", linewidth=1.8,
                  color=COLOUR_NONAMP, label="non-AMP")
        axis.set_title(panel)
    axis.set_xlim(0, 150)

for axis in axes[-1]:
    axis.set_xlabel("peptide length (residues)")
for axis in axes[:, 0]:
    axis.set_ylabel("density")



handles, labels = axes.flat[1].get_legend_handles_labels()
figure.suptitle("Peptide length: AMPs versus each negative-sampling method "
                "(replicate 1)", y=1.00)
figure.tight_layout()

figure.legend(handles, labels, loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, 0.015))
figure.savefig(results_dir / "fig1_length_distributions.pdf")
plt.close(figure)
print("\nwrote fig1_length_distributions.pdf")

# %%
# figure 2: composition, AMPs versus the honest baseline

baseline = make_dataset(benchmark, "AmpGram", "rep1")
amp_frequencies = amino_acid_frequencies(baseline.loc[baseline["label"] == 1, "sequence"])
neg_frequencies = amino_acid_frequencies(baseline.loc[baseline["label"] == 0, "sequence"])

positions = np.arange(len(AMINO_ACIDS))
width = 0.4

figure, axis = plt.subplots(figsize=(8, 3.4))
axis.bar(positions - width / 2, amp_frequencies.values, width,
         color=COLOUR_AMP, label="AMP")
axis.bar(positions + width / 2, neg_frequencies.values, width,
         color=COLOUR_NONAMP, label="non-AMP (AmpGram)")
axis.set_xticks(positions)
axis.set_xticklabels(list(AMINO_ACIDS))
axis.set_xlabel("amino acid")
axis.set_ylabel("% of all residues")
axis.set_title("Amino acid composition, AMPs versus length-matched negatives")
axis.legend()
figure.savefig(results_dir / "fig2_composition_amp_vs_ampgram.pdf")
plt.close(figure)
print("wrote fig2_composition_amp_vs_ampgram.pdf")

# %%
# figure 3: how composition differs, per negative set

figure, axes = plt.subplots(1, len(CHOSEN_METHODS), figsize=(12, 3.0),
                            sharey=True)

for axis, method in zip(axes, CHOSEN_METHODS):
    dataset = make_dataset(benchmark, method, "rep1")
    difference = (
        amino_acid_frequencies(dataset.loc[dataset["label"] == 1, "sequence"])
        - amino_acid_frequencies(dataset.loc[dataset["label"] == 0, "sequence"])
    )
    colours = [COLOUR_AMP if value >= 0 else COLOUR_NONAMP for value in difference]
    axis.bar(positions, difference.values, color=colours)
    axis.axhline(0, color=COLOUR_MUTED, linewidth=0.8)
    axis.set_xticks(positions)
    axis.set_xticklabels(list(AMINO_ACIDS), fontsize=7)
    axis.set_title(method)
    axis.set_xlabel("amino acid")

axes[0].set_ylabel("AMP % minus non-AMP %\n(percentage points)")
figure.suptitle("Enriched in AMPs (blue, above zero) or in non-AMPs "
                "(orange, below zero)", y=1.04)
figure.tight_layout()
figure.savefig(results_dir / "fig3_composition_difference.pdf")
plt.close(figure)
print("wrote fig3_composition_difference.pdf")
# %%
try:
    external_amp = {sequence for _, sequence in
                    read_fasta(find_data_file("*train_AMP*.fasta*"))}
    external_non = {sequence for _, sequence in
                    read_fasta(find_data_file("*train_nonAMP*.fasta*"))}
except FileNotFoundError:
    print("\nexternal dataset not present, skipping overlap check")
else:
    negative_sequences = set(benchmark.loc[benchmark["label"] == 0, "sequence"])
    print(f"\n--- external dataset ---")
    print(f"external AMPs: {len(external_amp):,}   "
          f"external non-AMPs: {len(external_non):,}")
    print(f"external AMPs also used as AMPBenchmark positives: "
          f"{len(external_amp & unique_positive_sequences):,}")
    print(f"external AMPs used as AMPBenchmark NEGATIVES (label conflict): "
          f"{len(external_amp & negative_sequences):,}")
    print(f"external non-AMPs also in AMPBenchmark negatives: "
          f"{len(external_non & negative_sequences):,}")

print("\ndone. Figures and benchmark_summary.csv are in results/")
# %%

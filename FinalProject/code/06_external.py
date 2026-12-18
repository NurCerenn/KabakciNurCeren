# purpose is to train on AMPBenchmark, test on a dataset assembled by a different
# group. Everything so far has been measured inside one benchmark; this asks
# whether any of it transfers.

# Two test sets are built from the external data:

#  unmatched       2,000 AMPs and 2,000 non-AMPs, drawn at random. Its AMPs
#                  are much shorter than its non-AMPs, so a model can score
#                  well here by measuring length. Included precisely to show
#                  that inflation happening.
#  length-matched  equal numbers of AMPs and non-AMPs in every length bin,
#                  so length carries no information at all. This is the
#                  number to believe.

#Outputs (results/):
#  external_scores.csv
#  fig11_external.pdf


#%%
# imports and setup
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from amp_utils import (
    load_benchmark, make_dataset, evaluate, read_fasta, find_data_file,
    REPLICATES, RANDOM_SEED,
    COLOUR_AMP, COLOUR_NONAMP,
    use_project_style, ensure_results_dir, ensure_cache_dir,
)
from features import build_lookup, feature_table
from models import fit_and_predict

use_project_style()
results_dir = ensure_results_dir()
cache_dir = ensure_cache_dir()

BASELINE_METHOD = "AmpGram"       # the length-matched training condition
MODEL_NAMES = ["random forest", "neural net (features)", "neural net (ESM-2)"]
MODEL_COLOURS = {"random forest": COLOUR_AMP,
                 "neural net (features)": COLOUR_NONAMP,
                 "neural net (ESM-2)": "#00b894"}

benchmark = load_benchmark()
benchmark_sequences = set(benchmark["sequence"])
# %%
#the external dataset, with overlaps removed

rows = []
for pattern, label in [("*train_AMP*.fasta*", 1),
                       ("*train_nonAMP*.fasta*", 0)]:
    for _, sequence in read_fasta(find_data_file(pattern)):
        rows.append((sequence, len(sequence), label))

external = pd.DataFrame(rows, columns=["sequence", "length", "label"])
external = external.drop_duplicates(subset="sequence")

before = len(external)
external = external[~external["sequence"].isin(benchmark_sequences)]
print(f"external sequences: {before:,} -> {len(external):,} after removing "
      f"{before - len(external):,} that appear in AMPBenchmark")
print(f"  AMPs {int((external['label'] == 1).sum()):,}   "
      f"non-AMPs {int((external['label'] == 0).sum()):,}")
print(f"  median length: "
      f"AMPs {external[external.label == 1].length.median():.0f}, "
      f"non-AMPs {external[external.label == 0].length.median():.0f}")

#external sequences: 13,045 -> 12,259 after removing 786 that appear in AMPBenchmark
#  AMPs 2,833   non-AMPs 9,426
#  median length: AMPs 33, non-AMPs 163

#%% 
# build the two test sets
def length_matched(frame, bin_width=10, seed=RANDOM_SEED):
    """Equal numbers of AMPs and non-AMPs in every length bin.
    """
    generator = np.random.default_rng(seed)
    positives = frame[frame["label"] == 1]
    negatives = frame[frame["label"] == 0]

    keep = []
    for low in range(0, int(frame["length"].max()) + bin_width, bin_width):
        in_bin = lambda f: (f["length"] >= low) & (f["length"] < low + bin_width)
        positive_pool = positives[in_bin(positives)]
        negative_pool = negatives[in_bin(negatives)]
        take = min(len(positive_pool), len(negative_pool))
        if take:
            keep.extend(generator.choice(positive_pool.index, take, replace=False))
            keep.extend(generator.choice(negative_pool.index, take, replace=False))

    return frame.loc[keep].reset_index(drop=True)


# %%
def cap_per_class(frame, limit=2000, seed=RANDOM_SEED):

    generator = np.random.default_rng(seed)
    parts = []
    for label in (0, 1):
        part = frame[frame["label"] == label]
        if len(part) > limit:
            part = part.loc[generator.choice(part.index, limit, replace=False)]
        parts.append(part)
    return pd.concat(parts).reset_index(drop=True)


matched = length_matched(external)
unmatched = cap_per_class(external)
test_sets = {"unmatched": unmatched, "length-matched": matched}

for name, test_set in test_sets.items():
    print(f"\n{name}: {len(test_set):,} sequences "
          f"({int((test_set['label'] == 1).sum()):,} AMPs, "
          f"{int((test_set['label'] == 0).sum()):,} non-AMPs)")
    print(f"  median length: "
          f"AMPs {test_set[test_set.label == 1].length.median():.0f}, "
          f"non-AMPs {test_set[test_set.label == 0].length.median():.0f}")

needed = pd.unique(pd.concat([unmatched["sequence"], matched["sequence"]]))
print(f"\n{len(needed):,} distinct external peptides to represent")

# %%
# features and embeddings
external_features = feature_table(needed)
external_features.index = needed
training_features = build_lookup(benchmark, [BASELINE_METHOD])

external_cache = cache_dir / "esm2_embeddings_external.npz"
if external_cache.exists():
    cached = np.load(external_cache, allow_pickle=True)
    external_esm = pd.DataFrame(cached["embeddings"].astype(np.float32),
                                index=cached["sequences"])
    print(f"loaded cached external embeddings: {external_esm.shape}")
else:
    from esm_features import load_esm, embed_sequences
    print("embedding the external peptides (a few minutes, cached after) ...")
    tokenizer, encoder = load_esm()
    embeddings = embed_sequences(needed, tokenizer, encoder)
    np.savez_compressed(external_cache,
                        embeddings=embeddings.astype(np.float16),
                        sequences=np.array(needed, dtype=object))
    external_esm = pd.DataFrame(embeddings, index=needed)

cached_training = np.load(cache_dir / "esm2_embeddings.npz", allow_pickle=True)
training_esm = pd.DataFrame(cached_training["embeddings"].astype(np.float32),
                            index=cached_training["sequences"])


#%% 
#train on AMPBenchmark, test on the external data

score_rows = []

for rep in REPLICATES:
    train = make_dataset(benchmark, BASELINE_METHOD, rep)
    y_train = train["label"].to_numpy()

    for model_name in MODEL_NAMES:
        if model_name == "neural net (ESM-2)":
            train_lookup, test_lookup = training_esm, external_esm
        else:
            train_lookup, test_lookup = training_features, external_features

        x_train = train_lookup.loc[train["sequence"]].to_numpy()
        x_all = test_lookup.loc[needed].to_numpy()

        probability = pd.Series(
            fit_and_predict(model_name, x_train, y_train, x_all), index=needed)

        for test_name, test_set in test_sets.items():
            scores = evaluate(test_set["label"].to_numpy(),
                              probability.loc[test_set["sequence"]].to_numpy())
            scores.update(model=model_name, rep=rep, test_set=test_name)
            score_rows.append(scores)

            print(f"{rep}  {model_name:22s} {test_name:14s} "
                  f"ROC-AUC {scores['roc_auc']:.3f}  MCC {scores['mcc']:.3f}")

scores = pd.DataFrame(score_rows)
scores.to_csv(results_dir / "external_scores.csv", index=False)

metric_columns = ["roc_auc", "pr_auc", "mcc", "sensitivity", "specificity"]
summary = scores.groupby(["test_set", "model"])[metric_columns].agg(["mean", "std"])
print("\n--- external validation, mean +/- sd over 5 replicates ---")
print(summary.round(3).to_string())


# %%
# figure 11: internal versus external

internal = {}
for model_name, filename in [("random forest", "rf_scores.csv"),
                             ("neural net (features)", "nn_scores.csv"),
                             ("neural net (ESM-2)", "esm_scores.csv")]:
    frame = pd.read_csv(results_dir / filename)
    frame = frame[frame["method"] == BASELINE_METHOD]
    internal[model_name] = (frame["roc_auc"].mean(), frame["roc_auc"].std())

figure, axis = plt.subplots(figsize=(7.5, 3.2))
positions = np.arange(len(MODEL_NAMES))

series = [
    ("AMPBenchmark held-out", "internal", COLOUR_AMP, "o", -0.25),
    ("external, unmatched", "unmatched", COLOUR_NONAMP, "s", 0.0),
    ("external, length-matched", "length-matched", "#00b894", "^", 0.25),
]

for label, source, colour, marker, offset in series:
    means, deviations = [], []
    for model_name in MODEL_NAMES:
        if source == "internal":
            mean, deviation = internal[model_name]
        else:
            subset = scores[(scores["model"] == model_name)
                            & (scores["test_set"] == source)]["roc_auc"]
            mean, deviation = subset.mean(), subset.std()
        means.append(mean)
        deviations.append(deviation)
    axis.errorbar(means, positions + offset, xerr=deviations, fmt=marker,
                  color=colour, capsize=3, markersize=7, label=label)

axis.set_yticks(positions)
axis.set_yticklabels(MODEL_NAMES)
axis.invert_yaxis()
axis.set_xlabel("ROC-AUC")
axis.legend(loc="lower left", fontsize=8)
figure.suptitle("Does it generalise? Trained on AMPBenchmark AmpGram, "
                "tested elsewhere", y=1.04)
figure.tight_layout()
figure.savefig(results_dir / "fig11_external.pdf")
plt.close(figure)
print("\nwrote fig11_external.pdf")
print("done.")
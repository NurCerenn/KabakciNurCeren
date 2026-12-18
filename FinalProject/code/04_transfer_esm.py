# replace the 35 hand-built features with 320 numbers from a frozen
# ESM-2 protein language model, and train the same head on them.


# Outputs (results/):
#  esm2_embeddings.npz      the cached embeddings (delete to recompute)
#  esm_scores.csv
#  esm_scores_summary.csv
#  fig8_model_comparison.pdf


#%% 
# imports and setup
import time

import os
os.environ["KERAS_BACKEND"] = "torch" 
import keras

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from amp_utils import (
    load_benchmark, make_dataset, split_train_test, evaluate,
    CHOSEN_METHODS, REPLICATES, ensure_cache_dir,
    COLOUR_AMP, COLOUR_NONAMP,
    use_project_style, ensure_results_dir,
)
from models import build_dense_network

use_project_style()
results_dir = ensure_results_dir()
cache_path = ensure_cache_dir() / "esm2_embeddings.npz"

benchmark = load_benchmark()
wanted = benchmark[benchmark["method"].isin(["positive"] + CHOSEN_METHODS)]
unique_sequences = pd.unique(wanted["sequence"])
print(f"{len(unique_sequences):,} distinct peptides to embed")


# %%
# embeddings
if cache_path.exists():
    cached = np.load(cache_path, allow_pickle=True)
    esm_lookup = pd.DataFrame(cached["embeddings"], index=cached["sequences"])
    print(f"loaded cached embeddings: {esm_lookup.shape}")
else:
    from esm_features import load_esm, embed_sequences

    print("loading ESM-2 ...")
    tokenizer, encoder = load_esm()
    parameter_count = sum(p.numel() for p in encoder.parameters())
    print(f"   {parameter_count:,} parameters, all frozen")

    start = time.perf_counter()
    embeddings = embed_sequences(unique_sequences, tokenizer, encoder)
    print(f"   embedded in {time.perf_counter() - start:.0f} s")

    np.savez_compressed(cache_path,
                        embeddings=embeddings,
                        sequences=np.array(unique_sequences, dtype=object))
    esm_lookup = pd.DataFrame(embeddings, index=unique_sequences)
    print(f"cached to {cache_path.name}")


# %%
#train the head


score_rows = []

for method in CHOSEN_METHODS:
    for rep in REPLICATES:
        dataset = make_dataset(benchmark, method, rep)
        train, test = split_train_test(dataset)

        x_train = esm_lookup.loc[train["sequence"]].to_numpy()
        x_test = esm_lookup.loc[test["sequence"]].to_numpy()
        y_train = train["label"].to_numpy()
        y_test = test["label"].to_numpy()

        scaler = StandardScaler().fit(x_train)
        x_train = scaler.transform(x_train)
        x_test = scaler.transform(x_test)

        counts = np.bincount(y_train)
        class_weight = {0: len(y_train) / (2 * counts[0]),
                        1: len(y_train) / (2 * counts[1])}

        model = build_dense_network(input_dim=x_train.shape[1],
                                    units=(32,), rates=(0.3,))

        
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True)

        history = model.fit(
            x_train, y_train,
            epochs=200, batch_size=32, validation_split=0.2,
            class_weight=class_weight, callbacks=[early_stop], verbose=0,
        )

        probability = model.predict(x_test, verbose=0).ravel()
        scores = evaluate(y_test, probability)
        scores.update(method=method, rep=rep,
                      epochs_run=len(history.history["loss"]))
        score_rows.append(scores)

        print(f"{method:14s} {rep}  "
              f"ROC-AUC {scores['roc_auc']:.3f}  "
              f"MCC {scores['mcc']:.3f}")

scores = pd.DataFrame(score_rows)
scores.to_csv(results_dir / "esm_scores.csv", index=False)

metric_columns = ["roc_auc", "pr_auc", "mcc", "sensitivity",
                  "specificity", "accuracy"]
summary = scores.groupby("method")[metric_columns].agg(["mean", "std"])
summary = summary.reindex(CHOSEN_METHODS)
summary.to_csv(results_dir / "esm_scores_summary.csv")
print("\n--- ESM-2 + head, mean +/- sd over the 5 replicates ---")
print(summary.round(3).to_string())

# %%
# figure 8: all three models
def summarise(filename):
    frame = pd.read_csv(results_dir / filename)
    return (frame.groupby("method")[metric_columns]
            .agg(["mean", "std"]).reindex(CHOSEN_METHODS))

all_models = {
    "random forest (35 features)": (summarise("rf_scores.csv"), COLOUR_AMP, "o"),
    "neural net (35 features)": (summarise("nn_scores.csv"), COLOUR_NONAMP, "s"),
    "neural net (ESM-2, 320)": (summary, "#00b894", "^"),
}

figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
positions = np.arange(len(CHOSEN_METHODS))

for axis, metric, label in zip(axes, ["roc_auc", "mcc"],
                               ["ROC-AUC", "Matthews correlation"]):
    for offset, (name, (table, colour, marker)) in zip(
            [-0.22, 0.0, 0.22], all_models.items()):
        axis.errorbar(table[(metric, "mean")], positions + offset,
                      xerr=table[(metric, "std")], fmt=marker,
                      color=colour, capsize=3, markersize=7, label=name)
    axis.set_yticks(positions)
    axis.set_yticklabels(CHOSEN_METHODS)
    axis.set_xlabel(label)

axes[0].invert_yaxis()
axes[0].legend(loc="lower left", fontsize=8)
figure.suptitle("Hand-built features versus a frozen protein language model",
                y=1.04)
figure.tight_layout()
figure.savefig(results_dir / "fig8_model_comparison.pdf")
plt.close(figure)
print("\nwrote fig8_model_comparison.pdf")
print("done.")
# the purpose of this file is to train a neural network instead of a random forest. 
# The only thing that changes is the learner, so any difference in score 
# is attributable to the model and not to the inputs. 

# Outputs (results/):
#  nn_scores.csv            every metric for every method and replicate
#  nn_scores_summary.csv    mean and sd across the five replicates
#  fig7_nn_vs_rf.pdf        the two models side by side

# %% imports and setup
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

import os
os.environ["KERAS_BACKEND"] = "torch" 
import keras

from amp_utils import (
    load_benchmark, make_dataset, split_train_test, evaluate,
    CHOSEN_METHODS, REPLICATES, RANDOM_SEED,
    COLOUR_AMP, COLOUR_NONAMP,
    use_project_style, ensure_results_dir,
)
from features import build_lookup, ALL_FEATURES
from models import build_dense_network

use_project_style()
results_dir = ensure_results_dir()

benchmark = load_benchmark()
lookup = build_lookup(benchmark, CHOSEN_METHODS)
print(f"features ready for {len(lookup):,} distinct peptides")



# %%
#fit and score, for every method and every replicate


score_rows = []

for method in CHOSEN_METHODS:
    for rep in REPLICATES:
        dataset = make_dataset(benchmark, method, rep)
        train, test = split_train_test(dataset)

        x_train = lookup.loc[train["sequence"]].to_numpy()
        x_test = lookup.loc[test["sequence"]].to_numpy()
        y_train = train["label"].to_numpy()
        y_test = test["label"].to_numpy()

        scaler = StandardScaler().fit(x_train)
        x_train = scaler.transform(x_train)
        x_test = scaler.transform(x_test)

        counts = np.bincount(y_train)
        class_weight = {0: len(y_train) / (2 * counts[0]),
                        1: len(y_train) / (2 * counts[1])}

        model = build_dense_network(input_dim=x_train.shape[1])

        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True)

        history = model.fit(
            x_train, y_train,
            epochs=200, batch_size=32, validation_split=0.2,
            class_weight=class_weight, callbacks=[early_stop], verbose=0,
        )

        probability = model.predict(x_test, verbose=0).ravel()

        probability = model.predict(x_test, verbose=0).ravel()

        scores = evaluate(y_test, probability)
        scores.update(method=method, rep=rep,
                      epochs_run=len(history.history["loss"]))
        score_rows.append(scores)

        print(f"{method:14s} {rep}  "
              f"ROC-AUC {scores['roc_auc']:.3f}  "
              f"MCC {scores['mcc']:.3f}  "
              f"({scores['epochs_run']} epochs)")

scores = pd.DataFrame(score_rows)
scores.to_csv(results_dir / "nn_scores.csv", index=False)

metric_columns = ["roc_auc", "pr_auc", "mcc", "sensitivity",
                  "specificity", "accuracy"]
summary = scores.groupby("method")[metric_columns].agg(["mean", "std"])
summary = summary.reindex(CHOSEN_METHODS)
summary.to_csv(results_dir / "nn_scores_summary.csv")
print("\n--- neural network, mean +/- sd over the 5 replicates ---")
print(summary.round(3).to_string())
        







# %%
# figure 7: the two models side by side

forest = pd.read_csv(results_dir / "rf_scores.csv")
forest_summary = forest.groupby("method")[metric_columns].agg(["mean", "std"])
forest_summary = forest_summary.reindex(CHOSEN_METHODS)

figure, axes = plt.subplots(1, 2, figsize=(9, 3.2))
positions = np.arange(len(CHOSEN_METHODS))
offset = 0.16

for axis, metric, label in zip(axes, ["roc_auc", "mcc"],
                               ["ROC-AUC", "Matthews correlation"]):
    axis.errorbar(forest_summary[(metric, "mean")], positions - offset,
                  xerr=forest_summary[(metric, "std")], fmt="o",
                  color=COLOUR_AMP, capsize=3, markersize=7,
                  label="random forest")
    axis.errorbar(summary[(metric, "mean")], positions + offset,
                  xerr=summary[(metric, "std")], fmt="s",
                  color=COLOUR_NONAMP, capsize=3, markersize=7,
                  label="neural network")
    axis.set_yticks(positions)
    axis.set_yticklabels(CHOSEN_METHODS)
    axis.set_xlabel(label)

axes[0].invert_yaxis()
axes[1].legend(loc="lower right")
figure.suptitle("Same features, same splits: random forest versus "
                "neural network", y=1.04)
figure.tight_layout()
figure.savefig(results_dir / "fig7_nn_vs_rf.pdf")
plt.close(figure)
print("\nwrote fig7_nn_vs_rf.pdf")
print("done.")


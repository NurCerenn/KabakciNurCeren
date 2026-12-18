# purpose here is to build interpretable features, fit a random forest, and find out which
# properties separate AMPs from non-AMPs. 
# 
# Outputs (results/):
#  rf_scores.csv                  every metric for every method and replicate
#  rf_scores_summary.csv          mean and sd across the five replicates
#  rf_importance.csv              permutation importance, per method
#  fig4_rf_performance.pdf        how performance depends on the negative set
#  fig5_rf_importance.pdf         which features the forest actually used
#  fig6_partial_dependence.pdf    which direction each top feature pushes

#%% imports and setup

import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.model_selection import cross_val_score, StratifiedKFold

from amp_utils import (
    load_benchmark, make_dataset, split_train_test, evaluate,
    CHOSEN_METHODS, REPLICATES, RANDOM_SEED,
    COLOUR_AMP, COLOUR_NONAMP, COLOUR_MUTED,
    use_project_style, ensure_results_dir,
)
from features import feature_table, ALL_FEATURES
from models import build_random_forest

use_project_style()
results_dir = ensure_results_dir()
BASELINE_METHOD = "AmpGram" 

# %%

benchmark = load_benchmark()
wanted = benchmark[benchmark["method"].isin(["positive"] + CHOSEN_METHODS)]
unique_sequences = pd.unique(wanted["sequence"])
print(f"computing {len(ALL_FEATURES)} features for "
      f"{len(unique_sequences):,} distinct peptides ...")

start = time.perf_counter()
lookup = feature_table(unique_sequences)
lookup.index = unique_sequences            # look features up by sequence
print(f"   done in {time.perf_counter() - start:.0f} s")


def features_for(dataset):
    """Feature matrix (n_sequences x 35) for the rows of a dataset."""
    return lookup.loc[dataset["sequence"]].to_numpy()


#%%
# fit and score, for every method and every replicate
score_rows = []
importance_rows = []
fitted_models = {}            

for method in CHOSEN_METHODS:
    for rep in REPLICATES:
        dataset = make_dataset(benchmark, method, rep)
        train, test = split_train_test(dataset)

        x_train, y_train = features_for(train), train["label"].to_numpy()
        x_test, y_test = features_for(test), test["label"].to_numpy()

        model = build_random_forest()

        folds = StratifiedKFold(n_splits=5, shuffle=True,
                                random_state=RANDOM_SEED)
        cv_auc = cross_val_score(model, x_train, y_train,
                                 cv=folds, scoring="roc_auc")

        model.fit(x_train, y_train)
   
   
        probability = model.predict_proba(x_test)[:, 1]

        scores = evaluate(y_test, probability)
        scores.update(method=method, rep=rep,
                      cv_roc_auc=cv_auc.mean(),
                      n_train=len(train), n_test=len(test),
                      positive_rate=float(np.mean(y_train)))
        score_rows.append(scores)

        permutation = permutation_importance(
            model, x_test, y_test, scoring="roc_auc",
            n_repeats=10, random_state=RANDOM_SEED, n_jobs=-1,
        )
        for name, drop, gini in zip(ALL_FEATURES,
                                    permutation.importances_mean,
                                    model.feature_importances_):
            importance_rows.append({"method": method, "rep": rep,
                                    "feature": name,
                                    "permutation": drop, "gini": gini})

        fitted_models[(method, rep)] = (model, x_train)
        print(f"{method:14s} {rep}  "
              f"ROC-AUC {scores['roc_auc']:.3f}  "
              f"MCC {scores['mcc']:.3f}  "
              f"(cv {cv_auc.mean():.3f})")

scores = pd.DataFrame(score_rows)
scores.to_csv(results_dir / "rf_scores.csv", index=False)

metric_columns = ["roc_auc", "pr_auc", "mcc", "sensitivity",
                  "specificity", "accuracy"]
summary = scores.groupby("method")[metric_columns].agg(["mean", "std"])
summary = summary.reindex(CHOSEN_METHODS)
summary.to_csv(results_dir / "rf_scores_summary.csv")
print("\n--- mean +/- sd over the 5 replicates ---")
print(summary.round(3).to_string())

importance = pd.DataFrame(importance_rows)
importance.to_csv(results_dir / "rf_importance.csv", index=False)

# %%
# figure 4: performance against each negative set

figure, axes = plt.subplots(1, 2, figsize=(9, 3.0))
positions = np.arange(len(CHOSEN_METHODS))

for axis, metric, label in zip(axes, ["roc_auc", "mcc"],
                               ["ROC-AUC", "Matthews correlation"]):
    means = summary[(metric, "mean")].to_numpy()
    deviations = summary[(metric, "std")].to_numpy()
    axis.errorbar(means, positions, xerr=deviations, fmt="o",
                  color=COLOUR_AMP, capsize=3, markersize=7, linewidth=1.5)
    axis.set_yticks(positions)
    axis.set_yticklabels(CHOSEN_METHODS)
    axis.invert_yaxis()
    axis.set_xlabel(label)
    for y, value in zip(positions, means):
        axis.annotate(f"{value:.3f}", (value, y), textcoords="offset points",
                      xytext=(0, 9), ha="center", fontsize=8)


axes[0].axvline(0.5, color=COLOUR_MUTED, linestyle=":", linewidth=1)
axes[0].annotate("chance", xy=(0.5, 1.0), xycoords=("data", "axes fraction"),
                 xytext=(3, -10), textcoords="offset points",
                 fontsize=8, color=COLOUR_MUTED, va="top")
figure.suptitle("Random forest performance depends on which negatives "
                "it was trained against", y=1.04)
figure.tight_layout()
figure.savefig(results_dir / "fig4_rf_performance.pdf")
plt.close(figure)
print("\nwrote fig4_rf_performance.pdf")


# %%
# figure 5: which features were used

mean_importance = (importance.groupby(["method", "feature"])["permutation"]
                   .mean().unstack(0).reindex(columns=CHOSEN_METHODS))


top_features = mean_importance.mean(axis=1).sort_values(ascending=False).head(12).index
top_in_panels = mean_importance.loc[top_features]

figure, axes = plt.subplots(1, len(CHOSEN_METHODS), figsize=(12, 3.6),
                            sharey=True, sharex=True)
y_positions = np.arange(len(top_features))

for axis, method in zip(axes, CHOSEN_METHODS):
    values = top_in_panels[method].to_numpy()
    axis.barh(y_positions, values, color=COLOUR_AMP, height=0.7)
    axis.set_yticks(y_positions)
    axis.set_yticklabels(top_features)
    axis.set_title(method)
    axis.set_xlabel("drop in ROC-AUC")


axes[0].invert_yaxis()

figure.suptitle("Permutation importance: how far ROC-AUC falls when one "
                "feature is shuffled", y=1.04)
figure.tight_layout()
figure.savefig(results_dir / "fig5_rf_importance.pdf")
plt.close(figure)
print("wrote fig5_rf_importance.pdf")


# %%
# figure 6: which direction does each feature push?

baseline_model, baseline_x = fitted_models[(BASELINE_METHOD, "rep1")]
baseline_top = (mean_importance[BASELINE_METHOD]
                .sort_values(ascending=False).head(3).index)
top_three = [ALL_FEATURES.index(name) for name in baseline_top]

figure, axes = plt.subplots(1, 3, figsize=(9.5, 3.0))
PartialDependenceDisplay.from_estimator(
    baseline_model, baseline_x, features=top_three,
    feature_names=ALL_FEATURES, ax=axes, line_kw={"color": COLOUR_AMP},
)
for axis in axes:
    axis.set_ylabel("")
axes[0].set_ylabel("predicted P(AMP)")
figure.suptitle(f"Partial dependence of the three most important features "
                f"({BASELINE_METHOD} negatives)", y=1.05)
figure.tight_layout()
figure.savefig(results_dir / "fig6_partial_dependence.pdf")
plt.close(figure)
print("wrote fig6_partial_dependence.pdf")

print("\ndone. Tables and figures are in results/")


# %%

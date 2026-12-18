# purpose here is to compare the three models properly, ask 
# whether their probabilities can be believed, and look at what they get wrong.

#Everything here uses AmpGram negatives, the length-matched condition, because 
# that is the only one where a high score means the model learned chemistry 
# rather than an artifact of how the negatives were chosen.

#Outputs (results/):
#  baseline_predictions.csv   every held-out prediction, all models, all reps
#  baseline_errors.csv        the peptides every model got wrong
#  fig9_roc_pr.pdf            ROC and precision-recall curves
#  fig10_calibration.pdf      are the predicted probabilities honest?


#%%
# imports and setup
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import StandardScaler

from amp_utils import (
    load_benchmark, make_dataset, split_train_test, evaluate,
    CHOSEN_METHODS, REPLICATES, RESULTS_DIR,
    COLOUR_AMP, COLOUR_NONAMP, COLOUR_MUTED,
    use_project_style, ensure_results_dir, ensure_cache_dir
)
from features import build_lookup
from models import build_random_forest, build_dense_network

use_project_style()
results_dir = ensure_results_dir()

BASELINE_METHOD = "AmpGram"
MODEL_NAMES = ["random forest", "neural net (features)", "neural net (ESM-2)"]
MODEL_COLOURS = {"random forest": COLOUR_AMP,
                 "neural net (features)": COLOUR_NONAMP,
                 "neural net (ESM-2)": "#00b894"}

benchmark = load_benchmark()
feature_lookup = build_lookup(benchmark, CHOSEN_METHODS)

cached = np.load(ensure_cache_dir() / "esm2_embeddings.npz", allow_pickle=True)
esm_lookup = pd.DataFrame(cached["embeddings"], index=cached["sequences"])
print(f"features {feature_lookup.shape}, embeddings {esm_lookup.shape}")

# features (18872, 35), embeddings (18872, 320)

# %%

tables = {"random forest": "rf_scores.csv",
          "neural net (features)": "nn_scores.csv",
          "neural net (ESM-2)": "esm_scores.csv"}

paired = {}
for name, filename in tables.items():
    frame = pd.read_csv(results_dir / filename)
    frame = frame[frame["method"] == BASELINE_METHOD].set_index("rep")
    paired[name] = frame.reindex(REPLICATES)["mcc"]
paired = pd.DataFrame(paired)

difference = paired["neural net (ESM-2)"] - paired["random forest"]
print(f"\n--- MCC on {BASELINE_METHOD}, paired by replicate ---")
print(paired.round(3).to_string())
print(f"\nESM-2 minus random forest, per replicate: "
      f"{difference.round(3).tolist()}")
print(f"mean difference {difference.mean():+.3f}, "
      f"sd {difference.std():.3f}, "
      f"wins in {int((difference > 0).sum())} of {len(difference)} replicates")


# %%
# collect held-out predictions from all three models

def fit_and_predict(model_name, train, test):
    """Train one model on `train` and return its P(AMP) for `test`."""
    y_train = train["label"].to_numpy()

    if model_name == "neural net (ESM-2)":
        lookup, units = esm_lookup, (32,)
    else:
        lookup, units = feature_lookup, (64, 32)

    x_train = lookup.loc[train["sequence"]].to_numpy()
    x_test = lookup.loc[test["sequence"]].to_numpy()

    if model_name == "random forest":
        model = build_random_forest()
        model.fit(x_train, y_train)
        return model.predict_proba(x_test)[:, 1]

    scaler = StandardScaler().fit(x_train)
    x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)

    counts = np.bincount(y_train)
    class_weight = {0: len(y_train) / (2 * counts[0]),
                    1: len(y_train) / (2 * counts[1])}

    import keras
    model = build_dense_network(input_dim=x_train.shape[1],
                                units=units,
                                rates=tuple(0.3 for _ in units))
    model.fit(x_train, y_train, epochs=200, batch_size=32,
              validation_split=0.2, class_weight=class_weight,
              callbacks=[keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=15,
                  restore_best_weights=True)],
              verbose=0)
    return model.predict(x_test, verbose=0).ravel()


# %%
prediction_rows = []
for rep in REPLICATES:
    dataset = make_dataset(benchmark, BASELINE_METHOD, rep)
    train, test = split_train_test(dataset)
    for model_name in MODEL_NAMES:
        probability = fit_and_predict(model_name, train, test)
        prediction_rows.append(pd.DataFrame({
            "rep": rep,
            "model": model_name,
            "sequence": test["sequence"].to_numpy(),
            "label": test["label"].to_numpy(),
            "probability": probability,
        }))
    print(f"  {rep} done")

predictions = pd.concat(prediction_rows, ignore_index=True)
predictions.to_csv(results_dir / "baseline_predictions.csv", index=False)


# %%
# figure 9: ROC and precision-recall curves

rep1 = predictions[predictions["rep"] == "rep1"]

figure, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
for model_name in MODEL_NAMES:
    subset = rep1[rep1["model"] == model_name]
    colour = MODEL_COLOURS[model_name]

    false_positive, true_positive, _ = roc_curve(
        subset["label"], subset["probability"])
    axes[0].plot(false_positive, true_positive, color=colour,
                 linewidth=2, label=model_name)

    precision, recall, _ = precision_recall_curve(
        subset["label"], subset["probability"])
    axes[1].plot(recall, precision, color=colour, linewidth=2,
                 label=model_name)

axes[0].plot([0, 1], [0, 1], color=COLOUR_MUTED, linestyle=":", linewidth=1)
axes[0].set_xlabel("false positive rate")
axes[0].set_ylabel("true positive rate (sensitivity)")
axes[0].set_title("ROC")
axes[1].set_xlabel("recall")
axes[1].set_ylabel("precision")
axes[1].set_title("Precision-recall")
axes[1].legend(loc="lower left", fontsize=8)
figure.suptitle(f"Held-out performance, {BASELINE_METHOD} negatives "
                f"(replicate 1)", y=1.03)
figure.tight_layout()
figure.savefig(results_dir / "fig9_roc_pr.pdf")
plt.close(figure)
print("\nwrote fig9_roc_pr.pdf")



#%% 
# figure 10: calibration

figure, axis = plt.subplots(figsize=(4.4, 4.0))
axis.plot([0, 1], [0, 1], color=COLOUR_MUTED, linestyle=":", linewidth=1,
          label="perfectly calibrated")

for model_name in MODEL_NAMES:
    subset = predictions[predictions["model"] == model_name]
    observed, predicted = calibration_curve(
        subset["label"], subset["probability"],
        n_bins=10, strategy="quantile")
    axis.plot(predicted, observed, "o-", color=MODEL_COLOURS[model_name],
              linewidth=1.8, markersize=5, label=model_name)

axis.set_xlabel("predicted P(AMP)")
axis.set_ylabel("observed fraction that are AMPs")
axis.set_title("Calibration, all 5 replicates pooled")
axis.legend(loc="upper left", fontsize=8)
figure.savefig(results_dir / "fig10_calibration.pdf")
plt.close(figure)
print("wrote fig10_calibration.pdf")

# %%
wide = predictions.pivot_table(index=["rep", "sequence", "label"],
                               columns="model", values="probability")
wide = wide.reset_index()

wrong = pd.Series(True, index=wide.index)
for model_name in MODEL_NAMES:
    predicted_amp = wide[model_name] >= 0.5
    wrong &= (predicted_amp != (wide["label"] == 1))

errors = wide[wrong].copy()
errors["mean_probability"] = errors[MODEL_NAMES].mean(axis=1)
# How wrong: distance from the truth, so 1.0 is a confident mistake.
errors["confidence_in_error"] = np.where(
    errors["label"] == 1, 1 - errors["mean_probability"],
    errors["mean_probability"])
errors["length"] = [len(s) for s in errors["sequence"]]
errors["net_charge"] = feature_lookup.loc[errors["sequence"], "net_charge"].to_numpy()
errors = errors.sort_values("confidence_in_error", ascending=False)
errors.to_csv(results_dir / "baseline_errors.csv", index=False)

total_tested = len(wide)
print(f"\n--- failures ---")
print(f"{len(errors)} of {total_tested} held-out peptides "
      f"({100 * len(errors) / total_tested:.1f}%) were missed by all three models")
print(f"  missed AMPs (false negatives):    {int((errors['label'] == 1).sum())}")
print(f"  false alarms (false positives):   {int((errors['label'] == 0).sum())}")
print("\nthe ten most confident shared mistakes:")
print(errors.head(10)[["sequence", "label", "length", "net_charge",
                       "mean_probability"]].round(3).to_string(index=False))

print("\ndone.")
# %%

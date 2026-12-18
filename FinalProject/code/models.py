# purpose of this script is to define models, build the model without trainining it, 
# so that we can use it in the main.py

# %%
from amp_utils import RANDOM_SEED


def build_random_forest(n_estimators=300, seed=RANDOM_SEED, **kwargs):

    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        **kwargs,
    )

# %%

def build_dense_network(input_dim, units=(64, 32), rates=(0.3, 0.2),
                        seed=RANDOM_SEED):
    """A small dense network for the 35-feature table.
    The probability of "AMP" and 1 minus it is the probability of "not".
    The matching loss is binary_crossentropy.
    """
    import os
    os.environ.setdefault("KERAS_BACKEND", "torch")   # before importing keras
    import keras
    from keras import layers

    keras.utils.set_random_seed(seed)

    model = keras.Sequential()
    model.add(keras.Input(shape=(input_dim,)))
    for unit_count, rate in zip(units, rates):
        model.add(layers.Dense(units=unit_count, activation="relu"))
        model.add(layers.Dropout(rate=rate))
    model.add(layers.Dense(units=1, activation="sigmoid"))

    model.compile(
        loss="binary_crossentropy",
        optimizer=keras.optimizers.Adam(),
        metrics=["accuracy"],
    )
    return model
# %%
def fit_and_predict(model_name, x_train, y_train, x_test, seed=RANDOM_SEED):
    """Train one of the three project models and return P(AMP) for x_test.

    Kept here rather than in a script so that every script fits the models
    in exactly the same way. model_name is one of:
        "random forest"            forest on whatever features it is given
        "neural net (features)"    (64, 32) head, for the 35-feature table
        "neural net (ESM-2)"       (32,) head, for the 320 embeddings
    """
    import numpy as np

    if model_name == "random forest":
        model = build_random_forest(seed=seed)
        model.fit(x_train, y_train)
        return model.predict_proba(x_test)[:, 1]

    from sklearn.preprocessing import StandardScaler
    import keras

    scaler = StandardScaler().fit(x_train)
    x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)

    counts = np.bincount(y_train)
    class_weight = {0: len(y_train) / (2 * counts[0]),
                    1: len(y_train) / (2 * counts[1])}

    units = (32,) if model_name == "neural net (ESM-2)" else (64, 32)
    model = build_dense_network(input_dim=x_train.shape[1], units=units,
                                rates=tuple(0.3 for _ in units), seed=seed)
    model.fit(x_train, y_train, epochs=200, batch_size=32,
              validation_split=0.2, class_weight=class_weight,
              callbacks=[keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=15,
                  restore_best_weights=True)],
              verbose=0)
    return model.predict(x_test, verbose=0).ravel()
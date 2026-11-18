import os
os.environ["KERAS_BACKEND"] = "torch"
import keras
import torch
import numpy as np
from keras import layers
print(keras.__version__, torch.__version__, keras.backend.backend())


#rng = np.random.default_rng(1)
#x = rng.normal(size=(200, 4)).astype("float32")
#y = (x[:, 0] + x[:, 1] > 0).astype("float32")
#model = keras.Sequential([keras.Input(shape=(4,)),
#layers.Dense(8, activation="relu"),
#layers.Dense(1, activation="sigmoid"),
#])
#model.compile(optimizer="adam", loss="binary_crossentropy",
#metrics=["accuracy"])
#model.fit(x, y, epochs=5, verbose=2)



# Purpose of this scrpit is to classify Medical MNIST using Xception pretrained on ImageNet as a 
#frozen feature extractor, with a small new classifier trained on top.

#%%#%%Keras Backend
import os
os.environ["KERAS_BACKEND"] = "torch"   # must come before "import keras"
import keras
from keras import layers

#%%packages
import time
import numpy as np
import matplotlib.pyplot as plt
from nn_utils import (find_data_dir, load_images, make_train_test,
                      plot_history, history_summary, extract_features, review)


#%% 
keras.utils.set_random_seed(101)
results_dir = find_data_dir().parent / "results"
results_dir.mkdir(exist_ok=True)

# %% 
# same data and same split as every other model, so comparisons are fair

x, y, class_names = load_images(find_data_dir(), max_per_class=2000)
x_train, y_train, x_test, y_test = make_train_test(x, y)

# %%the pretrained base
base = keras.applications.Xception(
    weights="imagenet",        
    include_top=False,         
    input_shape=(96, 96, 3),   # the size we will feed it
    pooling="avg",             
)
base.trainable = False         
base.summary()                 # Trainable params: 0
# %% timing test first: a CPU run can take minutes, so measure on 128 images
t0 = time.perf_counter()
_ = extract_features(base, x_train[:128])
per_image = (time.perf_counter() - t0) / 128
print(f"{per_image*1000:.0f} ms per image -> "
      f"about {per_image * len(x) / 60:.1f} minutes for all {len(x)} images")

# %%
t0 = time.perf_counter()
f_train = extract_features(base, x_train)       # (9600, 2048)
f_test = extract_features(base, x_test)         # (2400, 2048)
print("extraction seconds:", round(time.perf_counter() - t0))
np.savez(results_dir / "xception_features.npz",
         f_train=f_train, f_test=f_test)

# %% new classifier on top of the features 
head = keras.Sequential([
    keras.Input(shape=(2048,)),
    layers.Dropout(0.2),
    layers.Dense(units=6, activation="softmax"),
])

head.summary()   # 2048*6 + 6 = 12,294 parameters
head.compile(loss="sparse_categorical_crossentropy",
             optimizer=keras.optimizers.Adam(), metrics=["accuracy"])

#%% 
history_tl = head.fit(f_train, y_train, epochs=20, batch_size=128,
                      validation_split=0.2)
history_summary(history_tl)
print("mean val_acc last 5:",
      round(np.mean(history_tl.history["val_accuracy"][-5:]), 4))
plot_history(history_tl).savefig(results_dir / "transfer_history.pdf")
head.save(results_dir / "transfer_head.keras")
plt.show()

#%% open the test set once
loss, acc = head.evaluate(f_test, y_test)
preds = head.predict(f_test)
bad = np.where(preds.argmax(axis=1) != y_test)[0]
print("transfer test acc:", acc, "| errors:", len(bad), "of", len(y_test))
for ind in range(len(bad)):
    review(ind, bad, preds, y_test, x_test, class_names)
# %%

#NN exercise using keras 3 (with the PyTorch backend). The emphasis here is on
#convolutional NNs, and on options for optimization. Based on the classic
#cifar10 data set. Continues from Day01to02_NN_cifar10.py. Python version of
#Day03to04_NN_cifar10.R.
#
#The dataset is explained a bit here: https://keras.io/api/datasets/cifar10/,
#at least it tells you the names of the 10 image categories.
#
#The main differences from the R, each noted where it comes up: keras in python
#hands back the labels as an N by 1 array, which is flattened to a vector; keras
#in python has no plot() method for a history, so one is written here (as in
#the day 1-2 script, but now returning the figure so it can be saved to pdf);
#system.time() becomes time.perf_counter(); and neural net training is random,
#so the numbers differ from the R run. Saved files get a _py suffix so they do
#not overwrite what the R script saves.
#
#Reuman

# %% **basic setup

import os
os.environ["KERAS_BACKEND"] = "torch" #must come before "import keras"
import keras
from keras import layers
import numpy as np
import matplotlib.pyplot as plt
import json
import time

# %% **Get the cifar10 data and explore it a bit. cifar10 is 50000 low-resolution
#color images of objects of 10 different types for training, and 10000 more for
#testing. All labelled. Stored as 32 by 32 by 3 images (the 3 is for red, green
#and blue components).
#
#This section of this script much the same as an earlier script.

d = keras.datasets.cifar10.load_data()
(x_train, y_train), (x_test, y_test) = d

print(type(x_train))
print(x_train.shape)
print(y_train.shape) #the labels come as an N by 1 array in python, so flatten
#them to a vector, which is what the rest of the code expects
y_train = y_train.flatten()
y_test = y_test.flatten()
print(np.unique(y_train))
codes = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

#function to facilitate looking at these images (same as the earlier script)
def plotter(x, ind):
  xs = x[ind]
  plt.imshow(xs); plt.show()

ind = 0
plotter(x_train, ind)
print(codes[y_train[ind]])

ind = 1
plotter(x_train, ind)
print(codes[y_train[ind]])

ind = 2
plotter(x_train, ind)
print(codes[y_train[ind]])

# %% **Put data in a suitable format for our first use of keras. Unlike in the
#day 1-2 script, we do NOT reshape the data because we will use convolutional
#layers and those exploit the 2d shape of an image

#rescale all predictors, makes NNs work better
print(x_train.min(), x_train.max())
x_train = x_train.astype("float32") / 255
x_test = x_test.astype("float32") / 255

#In R, plot(history) draws the loss and accuracy by epoch, for the training and
#validation data, and typing the history shows the final values. Python keras
#has no such built-ins, so here they are (as in the day 1-2 script, except that
#plot_history now returns the figure instead of showing it, so it can be saved
#to pdf further down).
def plot_history(h):
  ep = range(1, len(h.history["loss"]) + 1)
  fig, ax = plt.subplots(2, 1, sharex=True)
  ax[0].plot(ep, h.history["loss"], "o-", label="training")
  ax[0].plot(ep, h.history["val_loss"], "o-", label="validation")
  ax[0].set_ylabel("loss"); ax[0].legend()
  ax[1].plot(ep, h.history["accuracy"], "o-", label="training")
  ax[1].plot(ep, h.history["val_accuracy"], "o-", label="validation")
  ax[1].set_ylabel("accuracy"); ax[1].set_xlabel("epoch")
  return fig

def history_summary(h):
  print("Final epoch (" + str(len(h.history["loss"])) + "):")
  for k, v in h.history.items():
    print("  " + k + ": " + str(round(v[-1], 4)))

# %% **First model with some convolutional ideas included

#Now the input shape is the whole 32 x 32 x 3 image, not a flattened vector
model1 = keras.Sequential([
  keras.Input(shape=(32, 32, 3)),

  # Start with hidden 2D convolutional layer being fed 32x32 pixel images,
  # so tensors are (batch size)x32x32x3 at first. After this layer the tensors
  # will be (batch size)x32x32x16, since we have 16 filters. Should involve
  # 16*3*3*3+16=448 parameters to learn (3x3 kernel, 3 input channels, 16
  # filters, plus 16 biases).
  layers.Conv2D(filters=16, kernel_size=(3,3), padding="same",
    activation="relu"),

  # Use max pooling. After this, tensors are (batch size)x16x16x16. The default
  # stride is pool_size. No parameters.
  layers.MaxPooling2D(pool_size=(2,2)),

  # An additional convolutional layer. After this, tensors are
  # (batch size)x16x16x32. 3x3x16x32+32=4640 parameters to learn.
  layers.Conv2D(filters=32, kernel_size=(3,3), padding="same",
    activation="relu"),

  # Use max pooling once more. After this, tensors are (batch size)x8x8x32.
  # No parameters.
  layers.MaxPooling2D(pool_size=(2,2)),

  # Flatten max filtered output into feature vector and feed into dense layer.
  # Since the last max pooling layer has 8x8x32=2048 outputs, the dense layer
  # automatically has that many inputs. The flatten layer has no parameters, and
  # the dense layer has 2048*256+256=524544 parameters to learn. More than all
  # the rest of the layers put together!
  layers.Flatten(),
  layers.Dense(256, activation="relu"),

  # Outputs from dense layer are projected onto 10 unit output layer. Has
  #256x10+10=2570 parameters to learn. The softmax activation function is used
  #because this is a multi-category classification problem.
  layers.Dense(units=10, activation="softmax")
])

model1.summary()

model1.compile(
  loss="sparse_categorical_crossentropy",
  optimizer=keras.optimizers.RMSprop(),
  metrics=["accuracy"]
)

history1 = model1.fit(
  x_train, y_train,
  batch_size=32,
  epochs=10,
  validation_split=.2)

history_summary(history1) #OK, there are some overfitting problems but the
#performance is still much better than last time using the non-convolutional
#networks!

# %% **Add some dropout layers to try to address the overfitting

model2 = keras.Sequential([
  keras.Input(shape=(32, 32, 3)),
  layers.Conv2D(filters=16, kernel_size=(3,3), padding="same",
    activation="relu"),
  layers.MaxPooling2D(pool_size=(2,2)),
  layers.Dropout(.4),
  layers.Conv2D(filters=32, kernel_size=(3,3), padding="same",
    activation="relu"),
  layers.MaxPooling2D(pool_size=(2,2)),
  layers.Dropout(.3),
  layers.Flatten(),
  layers.Dense(256, activation="relu"),
  layers.Dropout(.2),
  layers.Dense(units=10, activation="softmax")
])

model2.summary()

model2.compile(
  loss="sparse_categorical_crossentropy",
  optimizer=keras.optimizers.RMSprop(),
  metrics=["accuracy"]
)

history2 = model2.fit(
  x_train, y_train,
  batch_size=32,
  epochs=10,
  validation_split=.2)

history_summary(history1)
history_summary(history2) #Overfitting eliminated! One might want to fit this
#one for additional epochs.

# %% **Here is a model I found on the internet, pretty similar to what we have
#done, but beefed up a bit and with a few bells and whistles.

model3p1 = keras.Sequential([
  keras.Input(shape=(32, 32, 3)),
  layers.Conv2D(filters=16, kernel_size=(3,3), padding="same"),
  layers.LeakyReLU(0.1), #This is to prevent flat gradients and neurons that
  #drop out as a result. Note the previous layer is now without an activation,
  #instead we have the activation here. The 0.1 is the slope on the negative
  #side of the leaky relu.
  layers.Conv2D(filters=32, kernel_size=(3,3)),
  layers.LeakyReLU(0.1),
  layers.MaxPooling2D(pool_size=(2,2)),
  layers.Dropout(0.25),
  layers.Conv2D(filters=32, kernel_size=(3,3), padding="same"),
  layers.LeakyReLU(0.1),
  layers.Conv2D(filters=64, kernel_size=(3,3)),
  layers.LeakyReLU(0.1),
  layers.MaxPooling2D(pool_size=(2,2)),
  layers.Dropout(0.25),
  layers.Flatten(),
  layers.Dense(256),
  layers.LeakyReLU(0.1),
  layers.Dropout(0.5),
  layers.Dense(units=10, activation="softmax")
])

model3p1.summary()

model3p1.compile(
  loss="sparse_categorical_crossentropy",
  optimizer=keras.optimizers.RMSprop(),
  metrics=["accuracy"]
)

#R's system.time() becomes a pair of time.perf_counter() calls, giving elapsed
#seconds
t0 = time.perf_counter()
history3p1 = model3p1.fit(
  x_train, y_train,
  batch_size=32,
  epochs=10,
  validation_split=.2)
time3p1 = time.perf_counter() - t0

history_summary(history1)
history_summary(history2)
history_summary(history3p1) #An additional big improvement! Looks like we could
#maybe get even better with more epochs.

# %% **Now try working with model 3, but using different optimizers. Everything
#else the same.

#You have to start from a fresh, untrained copy of the model to start over the
#fitting process, while keeping the fitted model3p1 for comparison. clone_model
#copies the architecture with new random weights (and no compile settings), so
#there is no need to re-type the model.
model3p2 = keras.models.clone_model(model3p1)

#The rmsprop optimizer does not use momentum by default, so put some in. Though
#it does use a rho parameter to accomplish something similar.
model3p2.compile(
  loss="sparse_categorical_crossentropy",
  optimizer=keras.optimizers.RMSprop(momentum=.7),
  metrics=["accuracy"]
)

t0 = time.perf_counter()
history3p2 = model3p2.fit(
  x_train, y_train,
  batch_size=32,
  epochs=10,
  validation_split=.2)
time3p2 = time.perf_counter() - t0

model3p3 = keras.models.clone_model(model3p1)

#Try the adam optimizer. Considered to be one of the more modern and effective
#ones.
model3p3.compile(
  loss="sparse_categorical_crossentropy",
  optimizer=keras.optimizers.Adam(),
  metrics=["accuracy"]
)

t0 = time.perf_counter()
history3p3 = model3p3.fit(
  x_train, y_train,
  batch_size=32,
  epochs=10,
  validation_split=.2)
time3p3 = time.perf_counter() - t0

model3p4 = keras.models.clone_model(model3p1)

#Try the nadam optimizer. This is adam with Nesterov momentum added.
model3p4.compile(
  loss="sparse_categorical_crossentropy",
  optimizer=keras.optimizers.Nadam(),
  metrics=["accuracy"]
)

t0 = time.perf_counter()
history3p4 = model3p4.fit(
  x_train, y_train,
  batch_size=32,
  epochs=10,
  validation_split=.2)
time3p4 = time.perf_counter() - t0

history_summary(history3p1)
history_summary(history3p2) #In the R run, adding momentum to rmsprop actually
#made it worse
history_summary(history3p3)
history_summary(history3p4) #In the R run, adam and nadam did noticably better
#than the others!

#In R, pdf() + plot(history) + dev.off(). Here, plot_history returns the figure
#and savefig writes it.
plot_history(history3p1).savefig("Optimizer1_py.pdf"); plt.show()
plot_history(history3p2).savefig("Optimizer2_py.pdf"); plt.show()
plot_history(history3p3).savefig("Optimizer3_py.pdf"); plt.show()
plot_history(history3p4).savefig("Optimizer4_py.pdf"); plt.show()
#In the R run, trajectories were the smoothest for adam and nadam

print(time3p1)
print(time3p2)
print(time3p3)
print(time3p4) #In the R run, all pretty similar in time except nadam was a bit
#slower

#There is still a lot of room for improvement, but the CNNs did way better
#than the dense networks we used before.

# %% **Save results

#The models go in .keras files, which hold the architecture, the trained
#weights, and the compile settings. The histories are plain dictionaries of
#lists (history.history), and the timings are plain numbers, so json is fine
#for them. The _py suffix keeps these separate from what the R script saves.

model1.save("cnn_model1_py.keras", overwrite=True)
model2.save("cnn_model2_py.keras", overwrite=True)
model3p1.save("cnn_model3p1_py.keras", overwrite=True)
model3p2.save("cnn_model3p2_py.keras", overwrite=True)
model3p3.save("cnn_model3p3_py.keras", overwrite=True)
model3p4.save("cnn_model3p4_py.keras", overwrite=True)
with open("cnn_history1_py.json", "w") as f:
  json.dump(history1.history, f)
with open("cnn_history2_py.json", "w") as f:
  json.dump(history2.history, f)
with open("cnn_history3p1_py.json", "w") as f:
  json.dump(history3p1.history, f)
with open("cnn_history3p2_py.json", "w") as f:
  json.dump(history3p2.history, f)
with open("cnn_history3p3_py.json", "w") as f:
  json.dump(history3p3.history, f)
with open("cnn_history3p4_py.json", "w") as f:
  json.dump(history3p4.history, f)
with open("cnn_times_py.json", "w") as f:
  json.dump({"time3p1": time3p1, "time3p2": time3p2,
             "time3p3": time3p3, "time3p4": time3p4}, f)

#To reload in a fresh session without retraining, run the setup and data
#sections above, then e.g.:
#model3p4 = keras.saving.load_model("cnn_model3p4_py.keras")
#with open("cnn_history3p4_py.json") as f:
#  history3p4_dict = json.load(f)
#with open("cnn_times_py.json") as f:
#  times = json.load(f)
#The reloaded history is the dictionary, not the History object, so to use
#plot_history or history_summary on it, wrap it:
#class H: pass
#history3p4 = H(); history3p4.history = history3p4_dict

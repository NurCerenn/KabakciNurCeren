#Basic, first-ever NN exercise using keras 3 (with the PyTorch backend). Based
#on the classic MNIST data set. Python version of Day01to02_NN_MNIST.R.
#
#The main differences from the R, each noted where it comes up: numpy arrays
#are row-major so the reshape to vectors and the image plotting are simpler;
#keras in python has no plot() method for a history, so one is written here;
#python indexes from 0, so review(0) is the first mistake, not review(1); and
#neural net training is random, so the fitted weights, the accuracy, and which
#test images come out wrong all differ from the R run. Saved files get a _py
#suffix so they do not overwrite what the R script saves.
#
#Reuman

# %% **setup

import os
os.environ["KERAS_BACKEND"] = "torch" #must come before "import keras"
import keras
from keras import layers
import numpy as np
import matplotlib.pyplot as plt
import json

# %% **Get the mnist data and explore it a bit. MNIST is 60000 handwritten
#digits for training and 10000 more for testing, labelled. Stored as 28 by 28
#greyscale images. It's a classic dataset for leaning NNs.

#explore basic structure
d = keras.datasets.mnist.load_data()
print(type(d)) #a tuple of two tuples, (train, test)
print(len(d))
print(type(d[0])) #train is itself a tuple, (x, y)
print(len(d[0]))
print(type(d[0][0])) #a numpy array
print(d[0][0].shape) #60000 images, each 28 by 28 with a single channel (so grayscale)
print(d[1][0].shape) #10000 test images
print(d[0][1].shape) #60000 labels, each a single integer 0 to 9
print(d[1][1].shape)
print(d[0][1][:6]) #this is what digit each image shows

(x_train, y_train), (x_test, y_test) = d

#look at some of them as actual images. numpy stores the image with row 0 at
#the top, which is how imshow draws it, so no transposing or flipping is needed
#(unlike the R).
print(x_train[0])
plt.imshow(x_train[0], cmap="gray"); plt.show()
print(y_train[0]) #so this is a 5

plt.imshow(x_train[1], cmap="gray"); plt.show()
print(y_train[1]) #this one is a 0

plt.imshow(x_train[2], cmap="gray"); plt.show()
print(y_train[2]) #this one is meant to be a 4

#the y values are the digits 0 to 9
print(np.unique(y_train))

# %% **put data in a convenient format for our first use of keras

#reshape so that each image is a vector of length 28^2 instead of a 28 x 28
#matrix
x_train = x_train.reshape(x_train.shape[0], 28**2)
print(x_train.shape)
x_test = x_test.reshape(x_test.shape[0], 28**2)
print(x_test.shape)

#rescale all predictors, makes NNs work better
print(x_train.min(), x_train.max())
print(x_test.min(), x_test.max()) #So these are integers 0 to 255, pretty
#standard for images
x_train = x_train.astype("float32") / 255
x_test = x_test.astype("float32") / 255

# %% **establish the model

#Code the model
model1 = keras.Sequential([
  #this line tells it the shape of the input to the whole model
  keras.Input(shape=(784,)),

  #The first layer is dense, with 784 inputs (declared above) and and 256
  #outputs, and using a rectified linear unit activation function
  layers.Dense(units=256, activation="relu"),

  #The next layer drops 40% of outputs of the previous layer, randomly, at each
  #training update. This is known to help with overfitting. No parameters.
  #Number of outputs is the same as inputs, it's just that a random 40% of them
  #have been zeroed out.
  layers.Dropout(rate=0.4),

  #Another dense layer, connecting the 256 outputs from the prior layer to 128
  #outputs from this layer. It figures out the number of inputs it needs.
  layers.Dense(units=128, activation="relu"),

  #Another dropout layer, with a lower dropout rate. The heuristic reason to
  #pick a lower rate is because "noise compounds" in successive layers, so you
  #taper the rate to prevent later layers from being unduly influenced by noise.
  #But this is only a heuristic and people do it other ways, too.
  layers.Dropout(rate=0.3),

  #The output layer. Use units=10 because there are 10 digits. Use softmax for
  #categorical problems with more than 2 categories. More on this later.
  layers.Dense(units=10, activation="softmax")
])

model1.summary()
#Often a good idea (especially when learning) to make sure parameters counts
#match with expectation.
#Layer 1, dense, 784->256: Should be 784*256+256=200960 parameters, which is
#what it shows. Check.
#Layer 2, dropout: No params, which is what it shows. Check.
#Layer 3, dense, 256->128: Should be 256*128+128=32896, which is what it shows.
#Check.
#Layer 4, dropout: No params, which is what it shows. Check.
#Layer 5: dense, 128->10: Should be 128*10+10=1290, which is what it shows.
#Check.

# %% ***"Compile" the model. Also specifies some things about how it will be
#handled later.

#"sparse_categorical_crossentropy" is what you use for a multi-category
#classification where the response variable is coded as a single column of
#integers from 0 to N.
#No need to concern ourselves with what optimizer is being used, not yet.
#The "metrics" argument is just for reporting of fitting progress. More below
#on this.
model1.compile(
  loss="sparse_categorical_crossentropy",
  optimizer=keras.optimizers.RMSprop(),
  metrics=["accuracy"]
)

# %% **Fit/train the model

history1 = model1.fit(
  x_train, y_train,
  epochs=30, batch_size=128,
  validation_split=0.2 #Note, keras just takes the last part (20% in this
  #case) of the data and uses it for validation (separate from x_test and y_test
  #which are not supplied here because we are holding them in the vault). This
  #means if your data are not pre-shuffled you might have problems, e.g., if
  #they are sorted by response variable value. So remember to pre-shuffle them.
  #Also note: There are no k folds.
)
#Arguments here explained in class.
#Note that printed and plotted outputs include both the loss function value and
#the accuracy of the classifier, the latter because it was in "metrics" above.
#The "val" values are on the held-out 20% of the data. The other values are on
#the non-held-out data. Note that the non-val values keep going down but the
#"val" values level off.

#Why is loss so much higher than val loss initially?
#1) The loss is calculated through the epoch and averaged, and training improves
#while the epoch is ongoing
#2) Also the dropouts were on. They are switched off for the validation data.
#3) Makes results pessimistic.

#In R, plot(history1) draws the loss and accuracy by epoch, for the training
#and validation data. Python keras has no such built-in, so here is one. The
#history object holds a dictionary, history1.history, with one list per
#quantity, each of length epochs.
def plot_history(h):
  ep = range(1, len(h.history["loss"]) + 1)
  fig, ax = plt.subplots(2, 1, sharex=True)
  ax[0].plot(ep, h.history["loss"], "o-", label="training")
  ax[0].plot(ep, h.history["val_loss"], "o-", label="validation")
  ax[0].set_ylabel("loss"); ax[0].legend()
  ax[1].plot(ep, h.history["accuracy"], "o-", label="training")
  ax[1].plot(ep, h.history["val_accuracy"], "o-", label="validation")
  ax[1].set_ylabel("accuracy"); ax[1].set_xlabel("epoch")
  plt.show()

#shows the history - very similar to what came out as it trained
plot_history(history1)

#In R, typing history1 shows the final values. Same here.
def history_summary(h):
  print("Final epoch (" + str(len(h.history["loss"])) + "):")
  for k, v in h.history.items():
    print("  " + k + ": " + str(round(v[-1], 4)))

#Shows final values. Pretty good for a first try!
history_summary(history1)

# %% **make a couple alternative models

#remove the dropout layers to see what difference it makes
model2 = keras.Sequential([
  keras.Input(shape=(784,)),
  layers.Dense(units=256, activation="relu"),
  layers.Dense(units=128, activation="relu"),
  layers.Dense(units=10, activation="softmax")
])
model2.summary()

#put the dropout layers back and add one more dense layer and one more dropout
#layer
model3 = keras.Sequential([
  keras.Input(shape=(784,)),
  layers.Dense(units=256, activation="relu"),
  layers.Dropout(rate=0.4),
  layers.Dense(units=128, activation="relu"),
  layers.Dropout(rate=0.3),
  layers.Dense(units=648, activation="relu"),
  layers.Dropout(rate=0.2),
  layers.Dense(units=10, activation="softmax")
])
model3.summary()

model2.compile(
  loss="sparse_categorical_crossentropy",
  optimizer=keras.optimizers.RMSprop(),
  metrics=["accuracy"]
)

model3.compile(
  loss="sparse_categorical_crossentropy",
  optimizer=keras.optimizers.RMSprop(),
  metrics=["accuracy"]
)

history2 = model2.fit(
  x_train, y_train,
  epochs=30, batch_size=128,
  validation_split=0.2
)
#the overfitting seems worse than model 1

history3 = model3.fit(
  x_train, y_train,
  epochs=30, batch_size=128,
  validation_split=0.2
)

history_summary(history1)
history_summary(history2)
history_summary(history3)
#Model 2 is worse (and overfitted), but the other two about the same.
#So let's use model 1, henceforth - it's simpler.

# %% **Now evaluate the best model on the vault test data

#make the predictions
preds = model1.predict(x_test)
print(type(preds))
print(preds.shape)
print(preds[0]) #so a prediction is a probability for each digit...
print(preds[0].sum()) #...and they sum to 1

#convert to a digit. argmax gives the position of the largest entry in each
#row, and positions start at 0, so this is already the digit (no "-1" needed,
#unlike the R).
preds_class = preds.argmax(axis=1)
print(type(preds_class))
print(preds_class[:6]) #these are the max-probability predicted digits

#accuracy
print((preds_class == y_test).sum() / len(y_test))

#function to facilitate plotting the images that are the model input
def plotter(x):
  x = x.reshape(28, 28)
  plt.imshow(x, cmap="gray"); plt.show()

plotter(x_test[0])

#these are the wrong ones
bad = np.where(preds_class != y_test)[0]

#function for summarizing output to quickly review the wrong ones
def review(ind):
  print("Model says:", preds_class[bad[ind]], "\nReality is:",
        y_test[bad[ind]])
  h = np.column_stack((np.arange(10), np.round(preds[bad[ind]], 3)))
  print("Digit Probability")
  print(h[h[:, 1] > .01, :])
  plotter(x_test[bad[ind]])

#Python counts from 0, so review(0) is the first mistake. Which test images come
#out wrong, and in what order, differs from the R run (and from run to run), so
#the "model mistake" / "ambiguous" verdicts in the R script do not carry over.
#Look at each one and decide for yourself.
review(0)
review(1)
review(2)
review(3)
review(4)
review(5)
review(6)
review(7)
review(8)
review(9)
review(10)
review(11)
review(12)
review(13)
review(14)
review(15)
review(16)
review(17)
review(18)
review(19)

#So there is some room for improvement, but not a whole lot, and some of the
#model "mistakes" are actually bad/ambiguous data where a human would also
#probably have trouble.

# %% **Save the trained models and their histories, since training takes a while

#A .keras file holds the architecture, the trained weights, and the compile
#settings, so a reloaded model can be used for predict() and evaluate()
#directly. The _py suffix keeps these separate from what the R script saves.

#The history objects hold a plain dictionary of lists, history.history, which
#is what we want to keep; json is fine for that.
model1.save("model1_py.keras", overwrite=True)
model2.save("model2_py.keras", overwrite=True)
model3.save("model3_py.keras", overwrite=True)
with open("history1_py.json", "w") as f:
  json.dump(history1.history, f)
with open("history2_py.json", "w") as f:
  json.dump(history2.history, f)
with open("history3_py.json", "w") as f:
  json.dump(history3.history, f)

#To reload in a fresh session without retraining, run the "setup" and "put data
#in a convenient format" sections above (so x_test, y_test etc. exist and are
#rescaled the same way), then:
#model1 = keras.saving.load_model("model1_py.keras")
#model2 = keras.saving.load_model("model2_py.keras")
#model3 = keras.saving.load_model("model3_py.keras")
#with open("history1_py.json") as f:
#  history1_dict = json.load(f)
#(and likewise for 2 and 3). The reloaded history is the dictionary, not the
#History object, so to use plot_history or history_summary on it, wrap it:
#class H: pass
#history1 = H(); history1.history = history1_dict
#and continue from the "Now evaluate the best model" section.

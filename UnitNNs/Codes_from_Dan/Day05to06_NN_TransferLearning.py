#Transfer learning exercise using keras 3 (with the PyTorch backend). Uses a
#dataset of cats, dogs and snakes, and the previously-trained very large
#xception model (previously trained on the imagenet dataset). Python version of
#Day05to06_NN_TransferLearning.R.
#
#The cats, dogs and snakes images are from here
#https://www.kaggle.com/datasets/borhanitrash/animal-image-classification-dataset
#The xception model is large convolutional model for computer vision. See here
#https://viso.ai/deep-learning/xception-model/
#for some description. I download it with weights previously trained on ImageNet
#data. See here
#https://en.wikipedia.org/wiki/ImageNet
#for information on ImageNet.
#
#The main differences from the R, each noted where it comes up: images are read
#with matplotlib instead of the jpeg package; indexing is 0-based; the random
#shuffle uses numpy's generator so the train/test split is not the same images
#as in R; keras in python has no plot() method for a history, so one is written
#here (same as in the earlier scripts); and neural net training is random, so
#the numbers differ from the R run. Saved files get a _py suffix so they do not
#overwrite what the R script saves.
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

# %% **bring in the cats, dogs, and snakes

#Where to load the images from. Obviously you can only run this if you have
#these data. You can download them from the link in the header, and then
#you'll have to check this path to be wherever you store them on your machine.
path = "cats_dogs_snakes/"

#extract all the file names (sorted, as R's list.files gives them)
cfiles = sorted(os.listdir(path + "cats/"))
dfiles = sorted(os.listdir(path + "dogs/"))
sfiles = sorted(os.listdir(path + "snakes/"))

#load images as tensors. plt.imread gives a 256 x 256 x 3 array of integers 0
#to 255 for a jpeg, so divide by 255 to get the 0 to 1 scale readJPEG gives in R
numload = 200 #I am only loading a portion of the data, to see how transfer
#learning does on small datasets
cats = np.empty((numload, 256, 256, 3))
dogs = np.empty((numload, 256, 256, 3))
snakes = np.empty((numload, 256, 256, 3))
for counter in range(numload):
  cats[counter] = plt.imread(path + "cats/" + cfiles[counter]) / 255
  dogs[counter] = plt.imread(path + "dogs/" + dfiles[counter]) / 255
  snakes[counter] = plt.imread(path + "snakes/" + sfiles[counter]) / 255

#function to facilitate looking at these images. imshow wants values from 0
#to 1, so rescale to that (this also handles the -1 to 1 scaling done below).
def plotter(x, ind):
  xs = x[ind]
  xs = (xs - xs.min()) / (xs.max() - xs.min())
  plt.imshow(xs); plt.show()

#display, just to make sure I loaded them right
plotter(cats, 0)
plotter(dogs, 0)
plotter(snakes, 0)

#put them together and generate labels
x = np.concatenate([cats, dogs, snakes])
y = np.concatenate([np.repeat(0, numload), np.repeat(1, numload),
                    np.repeat(2, numload)])
codes = ["cat", "dog", "snake"] #so codes[y] is the labels

#mix them up
rng = np.random.default_rng(101)
inds = rng.permutation(3 * numload)
x = x[inds]
y = y[inds]

#xception trained on imagenet expects inputs scaled from
#-1 to 1, so make ours do that
print(x.min(), x.max())
x = 2 * x - 1

#split into test and train datasets
split = 0.2 #percent for testing
bdd = round(split * len(y))
x_test = x[:bdd]
x_train = x[bdd:]
y_test = y[:bdd]
y_train = y[bdd:]
print(np.unique(y_train, return_counts=True)) #pretty balanced
del x, y

#In R, plot(history) draws the loss and accuracy by epoch, for the training and
#validation data, and typing the history shows the final values. Python keras
#has no such built-ins, so here they are (same as in the day 3-4 script;
#plot_history returns the figure so it can be saved to pdf).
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

# %% **make a baseline CNN of my own, to have a point of comparison on
#performance for the later transfer learning approach

modelCNN = keras.Sequential([
  keras.Input(shape=(256, 256, 3)),
  layers.Conv2D(filters=16, kernel_size=(3,3), padding="same",
    activation="relu"),
  layers.MaxPooling2D(pool_size=(4,4)),
  layers.Dropout(.4),
  layers.Conv2D(filters=32, kernel_size=(3,3), padding="same",
    activation="relu"),
  layers.MaxPooling2D(pool_size=(2,2)),
  layers.Dropout(.3),
  layers.Conv2D(filters=32, kernel_size=(3,3), padding="same",
    activation="relu"),
  layers.MaxPooling2D(pool_size=(2,2)),
  layers.Dropout(.2),
  layers.Flatten(),
  layers.Dense(64, activation="relu"),
  layers.Dense(units=3, activation="softmax") #3 units because 3 categories
])

modelCNN.summary()

modelCNN.compile(
  loss="sparse_categorical_crossentropy",
  optimizer=keras.optimizers.Adam(),
  metrics=["accuracy"]
)

historyCNN = modelCNN.fit(
  x_train, y_train,
  batch_size=32,
  epochs=10,
  validation_split=.2)

history_summary(historyCNN) #In the R run, validation accuracy was about 50%
with open("BaselineCNNHistory_py.json", "w") as f:
  json.dump(historyCNN.history, f)
modelCNN.save("BaselineCNN_py.keras", overwrite=True)

plot_history(historyCNN).savefig("BaslineCNNHistory_py.pdf"); plt.show()

# %% **get and explore a large model fitted earlier on a large dataset

#The xception model is large convolutional model for computer vision.
#See here
#https://viso.ai/deep-learning/xception-model/
#for some description. It has millions of parameters.
#I here download it with weights previously trained on ImageNet
#data. See here
#https://en.wikipedia.org/wiki/ImageNet
#for information on ImageNet. It involves millions of images in thousands
#of types.
base_model = keras.applications.Xception(
  weights="imagenet", #Load weights pre-trained on ImageNet.
  include_top=False, #do NOT include the final output layer
  input_shape=(256, 256, 3)) #make it so it'll take the image size we have

#freeze the params, so subsequent fitting won't affect the layers we borrowed
base_model.trainable = False

#Here you can see it is a huge complex model, and also see we have
#successfully frozen the params (none are trainable now). We can also see
#that the last layer produces 2048 feature maps of size 8 by 8.
base_model.summary()

#make our model, which basically just adds a couple layers to the end of the
#xception model
model = keras.Sequential([
  base_model,
  layers.GlobalAveragePooling2D(), #this just averages each feature map,
                                   #sometimes used in CNNs instead of a
                                   #flatten layer and then a dense layer
  layers.Dropout(0.2),
  layers.Dense(units=3, activation="softmax")
])

model.summary() #As expected, the only trainable parameters are in that last
#dense layer. The number of parameters is 2048*3+3=6147, as expected.

model.compile(
  loss="sparse_categorical_crossentropy",
  optimizer=keras.optimizers.Adam(),
  metrics=["accuracy"]
)

history = model.fit(
  x_train, y_train,
  batch_size=32,
  epochs=6,
  validation_split=.2)
#Even in the first epoch the accuracy is substantially higher than the baseline
#CNN!

history_summary(history) #In the R run, validation accuracy was almost 99%
with open("XceptionModelHistory_py.json", "w") as f:
  json.dump(history.history, f)
model.save("XceptionModel_py.keras", overwrite=True)

plot_history(history).savefig("XceptionModelHistory_py.pdf"); plt.show()

#One could do another process, here, where one unfreezes the parameters and trains
#the whole model with a very low learning rate - a fine-tuning step. I skip that
#because the error rate is already very low. But you might want to do it for a
#final product if you are producing something for actual use.

# %% **Now evaluate performance on the test set

#get the predictions in one-hot format
preds = model.predict(x_test)
print(type(preds))
print(preds.shape)
print(preds[0])

#convert to a digit (argmax is 0-based, so no "-1" is needed here, unlike in R)
preds_digits = preds.argmax(axis=1)

#accuracy on test
print(np.sum(y_test == preds_digits) / len(y_test)) #In the R run, 98.33%

#look at some of the misclassified ones
bad = np.where(preds_digits != y_test)[0]
good = np.setdiff1d(np.arange(len(y_test)), bad)
print(len(bad)) #In the R run, only 2 errors on the test data, out of 120
print(len(good))

#function for summarizing output to quickly review the wrong ones. ind is
#0-based here, so review(0) is the first misclassified image.
def review(ind):
  print("Model says: " + codes[preds_digits[bad[ind]]] + "; " +
        "Reality is: " + codes[y_test[bad[ind]]])
  print("Code Class Probability")
  for k in range(3):
    print(k, codes[k], round(float(preds[bad[ind], k]), 3))
  plotter(x_test, bad[ind])

#Here are ALL the mis-classified cases (there were two in my run), one faulty 
#(a map, not a dog, cat, or snake at all) and an actual mistake - three cats
#eating around a large bowl placed on an orange and white rug with a complex
#pattern. 
for ind in range(len(bad)):
  review(ind)

highestprob = preds.max(axis=1)
print(np.quantile(highestprob[good], [.005, .025, .25, .5, .75, .975, .995]))
print(highestprob[bad]) #The model is pretty uncertain on both errors. So maybe 
#it makes sense to have a probability threshold where images for which the 
#highest probability is greater than that are classified and others are put
#in an "uncertain" category for human review. One could work out a good choice
#for the threshold.

#Another way forward would be for the machine to sort the images by increasing
#certainty. Then the human could just start working from the top of the list
#and stop whenever reaching a point where the model seems to be getting enough
#of them right.

#Overall, this model is pretty good and definitely could be useful if you had to
#quickly classify photos, and would speed the process up a lot. OK, classifying
#photos in these three categories is a bit of a contrived problem, but you
#could certainly imagine real ecological applications classifying photos into
#small numbers of categories. E.g., classifying rodents that go into a
#camera trap in certain area where you know there are only 10 rodents found.

#To reload in a fresh session without retraining, run the setup and data
#sections above, then e.g.:
#model = keras.saving.load_model("XceptionModel_py.keras")
#with open("XceptionModelHistory_py.json") as f:
#  history_dict = json.load(f)
#The reloaded history is the dictionary, not the History object, so to use
#plot_history or history_summary on it, wrap it:
#class H: pass
#history = H(); history.history = history_dict


#CLAUDE>> Lines tagged "#CLAUDE>>" were written by Claude (an AI); lines tagged
#CLAUDE>> "#DAN>>" were written by Dan. These are learning suggestions only.
#this file is to define functions that biuld the NN models but to train
# KERAS_BACKEND line must run before kreas is imported. 

#%%Keras Backend
import os
os.environ["KERAS_BACKEND"] = "torch"   # must come before "import keras"
import keras
from keras import layers

#%%model

#CLAUDE>> GOOD: One build_dense() with `units` and `rates` arguments builds all three of your models,
#CLAUDE>> so the architectures differ only where you mean them to.
def build_dense(units=(256,128), rates= (0.4,0.3), input_dim=4096, n_classes=6):
    '''Dense Network: Dense -> Dropout -> Dense -> Dropout .... -> softmax output.
    
    units: number of outputs of each hidded dense layer
    rates: dropout rate that follos each hidden layer
    '''

    model=keras.Sequential()
    model.add(keras.Input(shape=(input_dim,))) #this is the shape of one input image

    for u, r in zip(units,rates):
        model.add(layers.Dense(units=u, activation="relu"))
        model.add(layers.Dropout(rate=r)) 

    model.add(layers.Dense(units=n_classes, activation='softmax'))

    #CLAUDE>> GOOD: The pieces agree: a softmax output with n_classes units, and
    #CLAUDE>> sparse_categorical_crossentropy, which expects integer labels like your y (0 to 5).
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=keras.optimizers.RMSprop(),
        metrics=['accuracy'],
    )
    return model
# %%

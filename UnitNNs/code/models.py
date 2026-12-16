#this file is to define functions that biuld the NN models but to train
# KERAS_BACKEND line must run before kreas is imported. 

#%%Keras Backend
import os
os.environ["KERAS_BACKEND"] = "torch"   # must come before "import keras"
import keras
from keras import layers

#%%model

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

    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=keras.optimizers.RMSprop(),
        metrics=['accuracy'],
    )
    return model
# %%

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
# %% CNN models

def compile_model(model, optimizer=None):
    '''Compile a model, kept seperate so the SAME architecture can be compiled with different optimizers later.'''
    if optimizer is None:
        optimizer=keras.optimizers.Adam()

    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer=optimizer,
        metrics=['accuracy'],
    )
    return model

#%% 

def build_cnn(filters=(16,32), dense_units=64, rates=(0.4,0.3),
              input_shape=(64,64,1), n_classes=6):
    '''CNN: [Conv -> MaxPool -> Dropout] per entry of 'filters',
    then Flatten -> Dense -> softmax output.
    
    filters: number of filters in each conv layer (one conv block per entry)
    rates: dropout rate after each block (same length as filters)'''

    model=keras.Sequential()
    model.add(keras.Input(shape=input_shape))

    for f, r in zip(filters, rates):
        model.add(layers.Conv2D(filters=f, kernel_size=(3,3), padding='same', activation='relu'))
        model.add(layers.MaxPooling2D(pool_size=(2,2)))
        if r>0:
            model.add(layers.Dropout(rate=r))

    model.add(layers.Flatten())
    model.add(layers.Dense(units=dense_units, activation='relu'))
    model.add(layers.Dense(units=n_classes, activation='softmax'))
    return compile_model(model)

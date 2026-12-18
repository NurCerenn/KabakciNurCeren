# 02_dense_models.py
# Purpose: fit a first dense + dropout network to Medical MNIST and look at
# how well it fits and how training progressed.

#%%
import os
os.environ["KERAS_BACKEND"] = "torch"   # must come before "import keras"
import keras
from keras import layers

#%%packeges

import matplotlib.pyplot as plt
from pathlib import Path
from nn_utils import (find_data_dir, load_images,make_train_test, plot_history, history_summary, review)
from models import build_dense
import numpy as np

# %%load and split

x,y,clas_names=load_images(find_data_dir(), max_per_class=2000)
x_train, y_train, x_test, y_test = make_train_test(x, y)

# %%flatten for the dense network: (N, 64, 64, 1) -> (N, 4096)

x_train=x_train.reshape(len(x_train), -1)
x_test=x_test.reshape(len(x_test), -1)
print (x_train.shape, x_test.shape)

#%% model1 build

model1=build_dense()
model1.summary()

# %% model1 fit

history1=model1.fit(x_train,y_train,
                    epochs=30, batch_size=128,
                    validation_split=0.2,
)
# %% model1 results

history_summary(history1)
fig=plot_history(history1)
results_dir=find_data_dir().parent/"results"
results_dir.mkdir(exist_ok=True)
fig.savefig(results_dir/"dense_model1_history.pdf")
plt.show


# %% model2 and model3 build
# model2 is built without dropouts to see how dopping out parameters change the model's performance
model2=build_dense(units=(256, 128), rates=(0.0, 0.0))

# model3 is built deeper with tapering dropout
model3=build_dense(units=(256,128, 64), rates=(0.4, 0.3, 0.2))

# %% model2 and model3 fitting
history2=model2.fit(x_train, y_train, epochs=30, batch_size=128, validation_split=0.2)
history3=model3.fit(x_train, y_train, epochs=30, batch_size=128, validation_split=0.2)

#%% history
for h in (history1, history2, history3):
    history_summary(h)

plot_history(history2).savefig(results_dir/"dense_model2_history.pdf")
plot_history(history3).savefig(results_dir/"dense_model3_history.pdf")
plt.show()

#%%

import numpy as np
for name, m, h in [("model1", model1, history1),
                   ("model2", model2, history2),
                   ("model3", model3, history3)]:
    print(name, "params:", m.count_params(),
          "| dropout layers:", sum(l.__class__.__name__ == "Dropout" for l in m.layers),
          "| mean val_acc last 5:", round(np.mean(h.history["val_accuracy"][-5:]), 4),
          "| epoch-1 train acc:", round(h.history["accuracy"][0], 3))

# %%best model test

# from the training results model3 performed with best accuracy, which was the deeper model with dropouts. 
# so I will use the test data on model3 to see how it performs with the test data

best=model3
print(best.evaluate(x_test,y_test))   #this is the test loss and accuracy

preds=best.predict(x_test)
preds_class=preds.argmax(axis=1)
bad=np.where(preds_class !=y_test)[0]
print("errors:", len(bad), "of", len(y_test))

for ind in range(min(len(bad), 10)): #first 10 mistakes
    review(ind, bad, preds, y_test, x_test, clas_names)

highest=preds.max(axis=1)
print("wrong:", np.round(highest[bad], 2))
print('right, quantiles:', np.quantile(np.delete(highest, bad), 
                                       [.005, .025, .25, .5]))
# %%


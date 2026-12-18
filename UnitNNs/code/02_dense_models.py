#CLAUDE>> Lines tagged "#CLAUDE>>" were written by Claude (an AI); lines tagged
#CLAUDE>> "#DAN>>" were written by Dan. These are learning suggestions only.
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

#CLAUDE>> GOOD: validation_split=0.2 holds out the same last 20% of x_train for every model, and
#CLAUDE>> x_test is not touched until best.evaluate() near the end. So the models are compared fairly,
#CLAUDE>> and the test set is used once.
history1=model1.fit(x_train,y_train,
                    epochs=30, batch_size=128,
                    validation_split=0.2,
)
# %% model1 results

history_summary(history1)
fig=plot_history(history1)
#CLAUDE>> GOOD: results is located relative to the code and created if it is missing, so this works
#CLAUDE>> from a fresh clone and from any working directory.
results_dir=find_data_dir().parent/"results"
results_dir.mkdir(exist_ok=True)
fig.savefig(results_dir/"dense_model1_history.pdf")
#CLAUDE>> ISSUE: `plt.show` without () only names the function; nothing is displayed. Further down you
#CLAUDE>> have `plt.show()`. The same slip is on the last line of review() in nn_utils.py, which is why
#CLAUDE>> the wrong-case images never appear.
plt.show


# %% model2 and model3 build
# model2 is built without dropouts to see how dopping out parameters change the model's performance
model2=build_dense(units=(256, 128), rates=(0.0, 0.0))

# model3 is built deeper with tapering dropout
model3=build_dense(units=(256,128, 64), rates=(0.4, 0.3, 0.2))

# %% model2 and model3 fitting
history2=model2.fit(x_train, y_train, epochs=30, batch_size=128, validation_split=0.2)
#CLAUDE>> ISSUE: This line fits model2 a second time, not model3. So history3 is model2's epochs
#CLAUDE>> 31 to 60, dense_model3_history.pdf shows model2, and model3 still has its random starting
#CLAUDE>> weights. Changing model2 to model3 here repairs everything below.
history3=model2.fit(x_train, y_train, epochs=30, batch_size=128, validation_split=0.2)

#%% history
for h in (history1, history2, history3):
    history_summary(h)

plot_history(history2).savefig(results_dir/"dense_model2_history.pdf")
plot_history(history3).savefig(results_dir/"dense_model3_history.pdf")
plt.show()

#%%

import numpy as np
#CLAUDE>> THINK: This table holds a clue. A fresh network on six classes starts near 1/6. What does
#CLAUDE>> the "epoch-1 train acc" column print for model3, and why would it start so high?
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

#CLAUDE>> ISSUE: Because of the model2.fit slip above, `best` is an untrained network. Check what
#CLAUDE>> best.evaluate() printed: random weights on six balanced classes give accuracy near 0.17
#CLAUDE>> and roughly 2000 errors out of 2400. After that one-word fix this section does what was asked.
best=model3
print(best.evaluate(x_test,y_test))   #this is the test loss and accuracy

preds=best.predict(x_test)
preds_class=preds.argmax(axis=1)
bad=np.where(preds_class !=y_test)[0]
print("errors:", len(bad), "of", len(y_test))

#CLAUDE>> GOOD: review() gives the three things that matter for a wrong case: the image, the true
#CLAUDE>> class, and the probability for every class. The last lines, comparing the model's confidence
#CLAUDE>> on wrong and right cases, go a step further. Rerun them once model3 is trained.
for ind in range(min(len(bad), 10)): #first 10 mistakes
    review(ind, bad, preds, y_test, x_test, clas_names)

highest=preds.max(axis=1)
print("wrong:", np.round(highest[bad], 2))
print('right, quantiles:', np.quantile(np.delete(highest, bad), 
                                       [.005, .025, .25, .5]))
# %%


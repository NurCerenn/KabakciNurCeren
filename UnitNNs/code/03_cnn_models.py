# the purpose of this script is to fit several CNN architectures,
# then compare optimizers on the best one

#%%Keras Backend
import os
os.environ["KERAS_BACKEND"] = "torch"   # must come before "import keras"
import keras
from keras import layers

#%% packages

import json, time
import numpy as np
import matplotlib.pyplot as plt
from nn_utils import (find_data_dir, load_images, make_train_test, plot_history, history_summary, review)
from models import build_cnn, compile_model

keras.utils.set_random_seed(101)

# %% load and split
#no flattening on this one

x, y, class_names=load_images(find_data_dir(), max_per_class=2000)
x_train, y_train, x_test, y_test = make_train_test(x,y)
print(x_train.shape) # (9600, 64, 64, 1)

results_dir = find_data_dir().parent / 'results'
results_dir.mkdir(exist_ok=True)
# %% tree archetectures

cnn_specs = {
    'cnn1': dict(filters=(16,32), dense_units=64, rates=(0.4,0.3)),
    'cnn2': dict(filters=(32, 64), dense_units=128, rates=(0.4,0.3)),
    'cnn3': dict(filters=(16,32, 64), dense_units=64, rates=(0.3,0.3,0.2)),
}

models, histories = {}, {}
for name, spec in cnn_specs.items():
    print("\n=====", name)
    models[name] = build_cnn(**spec)
    models[name].summary()
    histories[name] = models[name].fit(
        x_train, y_train, epochs=15, batch_size=32, validation_split=0.2)
    plot_history(histories[name]).savefig(results_dir / f'{name}_history.pdf')
    with open(results_dir / f'{name}_history.jason', "w") as f:
        json.dump(histories[name].history, f)
# %% compare
# using the mean of last 5 epochs instead of the last epoch

for name, h in histories.items():
    print(name,'params:', models[name].count_params(),
          '| mean val_acc last 5:',
          round(np.mean(h.history['val_accuracy'][-5:]), 4))
# %% optimizers

#here, same architecture, fresh random weights each time. all cnns performed comparably, cnn3 is the best 
#with the mean val_acc of last 5 being 0.9991, so Ill go with cnn3 

best_name= 'cnn3'
optimizers={
    'rmsprop': lambda: keras.optimizers.RMSprop(),
    'rmsprop_momentum': lambda: keras.optimizers.RMSprop(momentum=0.7),
    'adam': lambda: keras.optimizers.Adam(),
    'nadam': lambda: keras.optimizers.Nadam(),
}

opt_hist, opt_time = {}, {}

for oname, make_opt in optimizers.items():
    m=keras.models.clone_model(models[best_name])
    compile_model(m, make_opt())
    t0=time.perf_counter()
    opt_hist[oname]=m.fit(x_train,y_train, epochs=8, batch_size=64, validation_split=0.2)
    opt_time[oname]=time.perf_counter() - t0
    plot_history(opt_hist[oname]).savefig(results_dir / f'opt_{oname}_history.pdf')
    print(oname, 'mean van_acc last 5:', 
          round(np.mean(opt_hist[oname].history['val_accuracy'][-5:]), 4),
          " | seconds:", round(opt_time[oname]))

    
# %% lets open the vault with cnn3

best = models['cnn3']
best.save(results_dir / "cnn3.keras")

print(best.evaluate(x_test,y_test))
preds = best.predict(x_test)
preds_class = preds.argmax(axis=1)
bad = np.where(preds_class !=y_test)[0]
print('errors:', len(bad), 'of', len(y_test))

for ind in range(len(bad)):
    review(ind, bad, preds, y_test, x_test, class_names)

highest = preds.max(axis=1)
print('wrong:', np.round(highest[bad], 2))
print("right, quantiles:",
      np.quantile(np.delete(highest, bad), [.005, .025, .25, .5]))
# %%

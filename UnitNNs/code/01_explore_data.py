#purpose of this script is to load Meical MNIST images, check they loaded correctly,
#and look at the class balance and some example images

# %% packages
import numpy as np
import matplotlib.pyplot as plt
from nn_utils import find_data_dir, load_images, make_train_test, show_examples

# %% Load
data_dir=find_data_dir()
print("Reading from:", data_dir)
x, y, class_names=load_images(data_dir, max_per_class=2000)

print(x.shape) #(12000, 64, 64, 1)
print(y.shape) #(12000, )
print(class_names)
print(x.dtype, x.min(), x.max()) #uint8, 0 to 255

#%% looking at the images

fig=show_examples(x,y,class_names)
plt.show()

#%% split and check
x_train, y_train, x_test, y_test=make_train_test(x,y)
print(x_train.shape, x_test.shape)
print(x_train.min(), x_train.max())
print(np.unique(y_train, return_counts=True))
print(np.unique(y_test, return_counts=True))

#%%


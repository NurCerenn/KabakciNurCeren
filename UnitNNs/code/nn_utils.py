#CLAUDE>> Lines tagged "#CLAUDE>>" were written by Claude (an AI); lines tagged
#CLAUDE>> "#DAN>>" were written by Dan. These are learning suggestions only.
# this is shared helper functions for the Medical MNIST NN project
# %%
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# %%
def find_data_dir():
    #CLAUDE>> GOOD: Building the path from __file__ means the scripts find data/ whatever the working
    #CLAUDE>> directory is, with a fallback for interactive cells where __file__ does not exist.
    try:
        here = Path(__file__).resolve().parent
    except NameError:
        here = Path.cwd()
    return here.parent / "data"


# %%

def load_images(data_dir, max_per_class=2000, img_size=(64,64), seed=101):
    '''Read images from one-subfolder-per-class layout.
    
    Returns
    x: uint8 array, shape (N, 64,64,1), pixel values 0..255
    y: int array, shape(N, ), the class number of each image
    class_naes: list of folder names; class_names[y[i]] is image i's label'''

    data_dir=Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f'Data folder not found: {data_dir}')

    class_names = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    rng=np.random.default_rng(seed)

    images, labels = [], []
    for label, cname in enumerate(class_names):
        files = sorted((data_dir/cname).glob("*.jpeg"))

        if max_per_class is not None and len(files) >max_per_class:
            keep=rng.choice(len(files), size=max_per_class, replace=False)
            files=[files[i] for i in sorted(keep)]

        for f in files:
            with Image.open(f) as im:
                im=im.convert("L") # force grayscale
                if im.size !=img_size: # to keep images in the same size
                    im=im.resize(img_size)
                images.append(np.asarray(im))
        labels +=[label]*len(files)
        print(f" loaded {len(files):>6} images of {cname}")

    x=np.stack(images)
    x=x[..., np.newaxis]
    y=np.array(labels)
    assert len(x) == len(y), f"images ({len(x)}) and labels ({len(y)}) don't match"
    return x,y,class_names
# %%

# function for test train split
def make_train_test(x, y, test_frac=0.2, seed=101):
    '''Suffle, rescale pixels to 0..1, and split into train and test sets.'''
    #CLAUDE>> GOOD: Shuffling with a fixed seed before splitting makes the train/test split the same on
    #CLAUDE>> every run, so results from different sessions can be compared.
    rng=np.random.default_rng(seed)
    inds=rng.permutation(len(y))
    x, y=x[inds], y[inds]

    x=x.astype("float32")/255

    n_test= round(test_frac*len(y))
    x_test,y_test=x[:n_test],y[:n_test]
    x_train, y_train=x[n_test:],y[n_test:]
    assert len(x_train) + len(x_test) == len(x), "split sizes don't add up"
    assert len(x_train) == len(y_train) and len(x_test) == len(y_test)
    return x_train, y_train, x_test, y_test
# %%

def show_examples(x, y, class_names, per_class=4):
    '''Grid of example images, one row per class.'''
    k=len(class_names)
    fig, ax=plt.subplots(k,per_class, figsize=(2*per_class, 2*k))
    for c in range(k):
        idx = np.where(y==c)[0][:per_class]
        for j, i in enumerate(idx):
            ax[c,j].imshow(x[i,:,:,0], cmap="gray")
            ax[c,j].axis("off")
        ax[c,0].set_title(class_names[c], loc="left", fontsize=9)
    plt.tight_layout()
    return fig

# %%
def plot_history(h):
    ep=range(1, len(h.history["loss"])+1)
    fig, ax=plt.subplots(2,1,sharex=True)
    ax[0].plot(ep, h.history["loss"], "o-", label="training")
    ax[0].plot(ep, h.history["val_loss"], "o-", label="validation")
    ax[0].set_ylabel("loss"); ax[0].legend()
    ax[1].plot(ep, h.history["accuracy"], "o-", label="training")
    ax[1].plot(ep, h.history['val_accuracy'], 'o-', label="validation")
    ax[1].set_ylabel("accuracy"); ax[1].set_xlabel("epoch")
    return fig

# %%

def history_summary(h):
    print("Final epoch ("+str(len(h.history["loss"]))+"):")
    for k,v in h.history.items():
        print(" "+k+":"+str(round(v[-1], 4)))

# %%

def review(ind, bad, preds, y_test, x_test, class_names):
    '''Show the ind-th missclassified test image, the true class 
    and the model's probability for each class. ind is 0-based
    '''
    i=bad[ind]
    pred=preds[i].argmax()
    print("Model says:", class_names[pred], "| Reality is:", class_names[y_test[i]])

    for k, name in enumerate(class_names):
        print(f" {name:<10} {preds[i,k]:.3f}")

    plt.imshow(x_test[i].reshape(64,64),cmap='gray')
    plt.title(f"says {class_names[pred]}, truth {class_names[y_test[i]]}")
    #CLAUDE>> ISSUE: `plt.show` needs () to do anything. In a plain script run it also helps to call
    #CLAUDE>> plt.figure() before imshow, or to savefig each image into results, so all ten are kept.
    plt.show
# %%

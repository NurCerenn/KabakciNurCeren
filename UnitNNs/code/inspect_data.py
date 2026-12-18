#CLAUDE>> Lines tagged "#CLAUDE>>" were written by Claude (an AI); lines tagged
#CLAUDE>> "#DAN>>" were written by Dan. These are learning suggestions only.
#lets look at the data
#purpose: get a better understanding of the dataset I am working with
# %%
import os
os.environ["KERAS_BACKEND"] = "torch"
import keras
import torch
import numpy as np
from keras import layers
print(keras.__version__, torch.__version__, keras.backend.backend()) 

# %%

from pathlib import Path
from collections import Counter
from PIL import Image
import random

#CLAUDE>> ISSUE: This folder exists only on your computer, so on any other machine summarize() stops
#CLAUDE>> with FileNotFoundError. find_data_dir() from nn_utils returns the same folder portably.
data_dir=Path(r"C:\Users\nurce\OneDrive\Masaüstü\MLinBio\KabakciNurCeren\UnitNNs\data")
print("Folder Exists:", data_dir.exists())
print("Current Working directory:", Path.cwd())


# %%
#data folder structure

def summarize(root, max_depth=3):
    for folder in [root] + sorted(p for p in root.rglob("*") if p.is_dir()):
        depth=len(folder.relative_to(root).parts)
        if depth>max_depth:
            continue
        files=[f for f in folder.iterdir() if f.is_file()]
        exts=Counter(f.suffix.lower() for f in files)
        print(" " * depth + folder.name + "/", len(files), 'files', dict(exts))

summarize(data_dir)


# %%
# random image inspectation 

img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
all_imgs = [f for f in data_dir.rglob("*") if f.suffix.lower() in img_exts]
print("\nTotal image files found:", len(all_imgs))

sample=random.sample(all_imgs, min(50, len(all_imgs)))
sizes, modes = Counter(), Counter()
for f in sample:
    with Image.open(f) as im:
        sizes[im.size] +=1 #(width, height)
        modes[im.mode] +=1 #"L"=greyscale, "RGB"=color

print("Sizes (width, height) in sample:", dict(sizes))
print("Color modes in sample:", dict(modes))

# %%
# lets check if there are any other files in the dataset

others= [f for f in data_dir.rglob("*")
         if f.is_file() and f.suffix.lower() not in img_exts]
print("\nNon-image files (first 10):", [f.name for f in others[:10]])
# %%

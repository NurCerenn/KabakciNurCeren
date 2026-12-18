# Feedback on the Neural networks assignment

Any comments inserted directly into your files are marked `#CLAUDE>>` (written by
Claude, an AI) or `#DAN>>` (written by Dan). Find them all by searching for `>>`;
`grep -rn '>>' .` lists every one. They are ordinary code comments, so your code
runs exactly as it did before. Claude's comments carry no grade and Claude does
not grade; any grade for this assignment comes from Dan, at the end of his
section below.

## Claude Feedback

This is a factual record to work from: what the code would do, what is in place, and what I did not find.

### Would it run

This is from reading the code; it was not run (training takes too long to do for the whole class). Line numbers are those of the files on this feedback branch, with the comments in.

**Verdict: there is no single entry point, so the unit cannot be run in one step. Taken one at a time, `code/01_explore_data.py` and `code/02_dense_models.py` would run first time from a fresh clone.** Changes needed:

1. No `main` script exists. One that runs `code/01_explore_data.py` and then `code/02_dense_models.py` would supply it.
2. `code/02_dense_models.py`, line 73: `history3=model2.fit(...)` fits `model2` again. It does not stop the run, but `model3` is never trained. Change `model2` to `model3`.
3. `code/02_dense_models.py`, line 58, and the end of `review()` in `code/nn_utils.py`, line 130: `plt.show` has no parentheses, so nothing is displayed. Change to `plt.show()`.
4. `code/inspect_data.py`, line 23: `data_dir=Path(r"C:\Users\...")` is a folder on your own computer, so `summarize(data_dir)` stops with `FileNotFoundError` anywhere else. Use `find_data_dir()` from `nn_utils`.
5. The packages needed (keras with the torch backend, torch, numpy, matplotlib, pillow) are not listed anywhere. A short README or requirements file would cover it.
6. `plt.show()` at `01_explore_data.py` line 26 and `02_dense_models.py` line 81 waits for the window to be closed when the script is run from a terminal. Not an error.

### In place and working

- `data`, `code` and `results` folders; the images are committed, in one folder per class.
- Paths built from the location of the code (`find_data_dir()`), so the working directory does not matter.
- `results` is created by the code if it is missing.
- A purpose header on `01_explore_data.py`, `02_dense_models.py`, `inspect_data.py`, `models.py` and `nn_utils.py`.
- Data preparation: shapes, type and range printed, an example grid, pixels rescaled to 0..1, a seeded shuffle, an 80/20 train/test split, class counts checked, images flattened to 4096 values.
- A first dense network with dense and dropout layers (256 and 128 units, dropout 0.4 and 0.3), softmax output, a loss that matches the integer labels, 30 epochs with a validation split.
- History summary and history plot for the first model, saved to `results/dense_model1_history.pdf`.
- Two more architectures defined with the same builder function: `model2` without dropout and `model3` with a third layer.
- A comparison table of the models (parameters, dropout layers, validation accuracy).
- A review function that prints the predicted class, the true class and the probability of every class for a wrong case, and draws the image.
- Helper code shared between scripts through `nn_utils.py` and `models.py`.

### Not found, or not working as the assignment describes

- A `main` script that runs the others in turn.
- Scripts named by day (`Day0X_...`). `Day01.py` prints package versions only.
- A second, more complex dataset. Medical MNIST is the only one used.
- `model3` fitted (see below), so there are two trained networks, not three.
- The wrong-case images: they are drawn but never shown or saved (item 3 above).
- Convolutional networks (Days 3 and 4).
- A comparison of optimizers (Days 3 and 4). RMSprop is the only one used.
- Transfer learning with a keras application (Day 5).
- Days 1 and 2 repeated on a more complex dataset.
- A `paper` folder and a latex write-up.
- A note saying where the dataset came from.
- `Codes_from_Dan` and `code/__pycache__` are committed; neither is needed in the repo.

### The main thing to look at

The line `history3=model2.fit(...)` in `02_dense_models.py` trains `model2` twice. Three things follow. `history3`, and so `dense_model3_history.pdf` and the "model3" row of your table, describe `model2` in its epochs 31 to 60. `model3` keeps its random starting weights. And the section that sets `best=model3` then tests an untrained network: with six balanced classes that gives an accuracy near 1/6, and the "errors" reviewed are close to random guesses. Your table offers a way to spot this kind of slip: a newly created network should start near 1/6 in its first epoch, so a first-epoch accuracy that is already high means the network had been trained before. It is a one-word fix, and the rest of that section is set up correctly to do what was asked once it is made.

## Dan Feedback

Some major chunks missing. 

Grade: S-

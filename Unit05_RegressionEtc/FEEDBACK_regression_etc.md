# Feedback on the Regression trees etc. assignment

Any comments inserted directly into your files are marked `#CLAUDE>>` (written by
Claude, an AI) or `#DAN>>` (written by Dan). Find them all by searching for `>>`;
`grep -rn '>>' .` lists every one. They are ordinary code comments, so your code
runs exactly as it did before. Claude's comments carry no grade and Claude does
not grade; any grade for this assignment comes from Dan, at the end of his
section below.

## Claude Feedback

**Running it.** Dan asked me to run every submission from a fresh copy and time it, from inside
`Unit05_RegressionEtc` where the scripts and data live. `MyRegressionTrees.py` stopped at once on
`pd.read_csv('Unit05_RegressionEtc/AbaloneData.csv')`, which assumes the repo root is the working
directory. With that path shortened to `'AbaloneData.csv'` it stopped again at `plt.hist(cols_info)`,
which cannot run (see the comment there). With that line commented out as well it ran to completion
in **9 minutes** and reproduced the numbers in your comments (test rmse 2.12, R2 0.56). Most of that
time is 5-fold cross validation of a 500-bag ensemble and a 1000-tree forest, which is the method;
`n_jobs=-1` on both would use all the cores. `Caret.py` stopped at once for the same path reason,
plus `RegressionETC` is not how the folder is spelled, which matters on Linux and Mac. With the path
fixed it ran for **23 minutes** without finishing, on a loaded machine, and I gave up. Part of that
is the method (10-fold cv of every model), but a good part is avoidable: the three models tuned
before the loop are tuned again inside it, and the final `n_iter=100` search on a random forest with
10 folds is a thousand forest fits. Dropping the duplicate tuning and giving the big search `n_iter=30`
would likely bring it under ten minutes.

**What went well.** The Day 1 pipeline is complete and the written answers follow from your own
numbers, including an honest paragraph on the `lm` baseline. `max_features=1/3` on the forest, with a
check that it took, is exactly the point the spec was after about sklearn's default. In part 2 you
made a stratified split yourself and handed PyCaret the test rows explicitly, shared one `KFold`
object across every model, built the table with its SD inside the loop, and opened the vault once.

**Worth working on.**
- Paths relative to the script's own folder, and no lines that cannot run left in the file. The
  spec's test is "runs first time on Dan's machine", and both scripts failed that on line one.
- Two sentences the spec asked for are missing: whether the test rmse (2.12) agrees with the cv rmse
  (2.15) on Day 1, and whether the bigger grid improved on the small one by more than the SD in
  part 2. The numbers are printed; the words are not.
- `final = tuned_models['rf']` tests the small-grid forest, not `big`. Whichever did better by cv is
  the one to test, and say which.
- Grid sizes that follow the number of parameters: `n_iter=10` for nb (one knob) and rf (about eight)
  explores them very unequally.
- Your "default" tree has `max_depth=2`; that is a pruned tree, as your own labels say.

## Dan Feedback

Note the problems with running - and I believe this is not the first time. It is 
definitely worth a bit of effort (and it does not take much) to try to ensure that
your code runs relatively easily when cloned onto another person's machine. It 
would be worth it for you, for your final project, once all the code is written,
to do a fresh clone of your repo to a new place on your directory tree, and then
try running the code there in a fresh R session. If it does not work, then you know
it is not going to run first time on someone else's machine, and you know what
caused the problem and can fix it. 

The modularity isn't bad - once you get use to it a bit, it is not too hard to 
build most of it in from the beginning. Keep focusing on it and it will keep 
getting better. 

Good effort writing a bit about the new method you chose. 

Grade: S+, but please work on the little things which are the difference between
"runs the first time on my machine" and "needs tweaks before it will run on my
machine".
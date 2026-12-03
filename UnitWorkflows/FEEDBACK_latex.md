# Feedback on the Workflows and latex assignment

Any comments inserted directly into your files are marked `#CLAUDE>>` (written by
Claude, an AI) or `#DAN>>` (written by Dan). Find them all by searching for `>>`;
`grep -rn '>>' .` lists every one. They are ordinary code comments, so your code
runs exactly as it did before. Claude's comments carry no grade and Claude does
not grade; any grade for this assignment comes from Dan, at the end of his
section below.

## Claude Feedback

This assignment is a list of details, so this feedback is a list too: what I ran, what happened, what is in place, and what I did not find. It is meant as a factual record to work from, nothing more.

### Running it

I copied `UnitWorkflows` as you committed it into a scratch folder (your repo was not touched), set the committed `results` folder aside so the code had to make it, and worked there.

1. From the repo root, `python UnitWorkflows/code/main.py` ran unmodified in 3 seconds. It created `results` and wrote `clean_data.csv`, `coefficients.png`, `results.pkl` and `results_macros.tex`. Accuracy printed as 92.3.
2. From inside `code`, `python main.py` (the usage line in your header) stops with `FileNotFoundError: ... UnitWorkflows/code/UnitWorkflows/code/read_and_clean_data.py`. Cause: the two `runpy.run_path` paths start at the repo root.
3. `main.tex` and `SI.tex` both compiled with no errors and no undefined references (`pdflatex` on each, `bibtex` on main, `pdflatex` twice more). The pdf shows 92.3% from the macro, the figure from `results`, "Equation 1", "Section 3", "Figure 1" and "Section S1 of the SI".

### In place and working

- `data`, `code`, `results`, `paper` folders; a csv in `data`.
- `main.py` with a header, containing only the two calls that run the other scripts.
- Two other scripts (import and cleaning; analysis). Both build their paths from `__file__`, so they work from any folder.
- `results` created by the code when missing.
- A figure saved to `results`; numbers saved as `.pkl` and as latex macros, rounded in the code.
- Two `.tex` files, main text and SI.
- Title and author; sections and subsections; ordinary text.
- A numbered equation, with an automated reference to it and one to a section.
- A reference from the main text to the SI through `xr`.
- A figure imported from `results` with a caption and an automated reference.
- A numeric result from the macro file (`\testaccuracy`).
- Two citations, `refs.bib`, and the bibliography.

### Not found, or not working as the assignment describes

- An affiliation. There is a title and an author, but no affiliation line.
- `results` is committed, along with the latex by-products (`.aux`, `.log`, `.bbl`, `.synctex.gz` and so on). The workflow has the code produce `results`, so nothing there is committed; a `.gitignore` with `results/` and those extensions keeps them out.
- `\externaldocument{si}` names the file in lower case, but the file is `SI.tex`. It worked here because TeX Live falls back to a case-insensitive search; `\externaldocument{SI}` is safe everywhere.
- The usage line in the header of `main.py` does not match where it runs from (item 2).
- Two `.rds` files from the modularity unit are in `data` and are not used here.

Your `personal_notes.txt` is addressed to Dan, so I have not commented on it. The `Latex` folder with the class example was not commented.

## Dan Feedback

This is assignment is more detail-y and less conceptual than past ones, so I asked Claude to go through and check all the details and (hopefully helpfully) let you know when some thing was missing or not working. I know latex, for instance, can be fiddly, with opaque error messages, and sometimes it is nice to have someone tell you what is causing that error....

One of the points of the assignment is for you to learn to make a portable, reproducible workflow. That means I am supposed to be able to clone your repo and then: 1) read the readme and install any listed dependencies (which means they should all be listed!); 2) run your main.R in one shot with no debugging; and then 3) compile your latex in one shot with no debugging. So when any of that failed, it was marked down above what blocked the effort to reproduce the work. If you publish a reproduction repo with your paper and someone clones it and tries to run the code and it crashes, they probably don't try to debug it, they just complain and maybe reject your paper - so it is worth spending a bit of time learning how to wrestle with these things so it all works and reproduces. The detailed feedback from Claude above is intended to help you get to that point. 

That said, some of Claude's feedback is unreasonably fiddly, e.g., if it class you out for not having a figure in the main text when you had one in the SI; or blames you for not having a csv when you have a tsv. Just read the feedback and learn from it, ignoring the parts that are so fiddly only an AI would go there. 

Grade: S+
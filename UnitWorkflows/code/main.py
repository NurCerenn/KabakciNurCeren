#CLAUDE>> Lines tagged "#CLAUDE>>" were written by Claude (an AI); lines tagged
#CLAUDE>> "#DAN>>" were written by Dan. These are learning suggestions only.
# main.py
# Author: NUR CEREN KABAKCI
# Purpose: runs the whole analysis. Use:  python main.py 
# Reads:  data/diabetes_data_upload.csv
# Writes: clean data, a figure, a .pkl and a .tex file into "results"


import runpy

#CLAUDE>> NOTE: these two paths start at the repo root, so "python UnitWorkflows/code/main.py" from
#CLAUDE>> there works (3 seconds). "python main.py" from the code folder, as the header says, stops
#CLAUDE>> with FileNotFoundError. Your other two scripts build paths from __file__; the same trick
#CLAUDE>> here would make main.py work from anywhere.
runpy.run_path("UnitWorkflows/code/read_and_clean_data.py")   # step 1: import and clean
runpy.run_path("UnitWorkflows/code/analysis.py")       # step 2: model, figure, numbers

print("All done! Check the results folder.")
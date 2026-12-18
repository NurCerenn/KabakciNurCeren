# in this main.py script I will run everything in order 

#%%
import runpy
from pathlib import Path

here = Path(__file__).resolve().parent
for script in ["01_explore_data.py", "02_dense_models.py",
               "03_cnn_models.py", "04_transfer_learning.py"]:
    print('\n########', script)
    runpy.run_path(str(here / script))
# %%

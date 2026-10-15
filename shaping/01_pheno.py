import pandas as pd
from glob import glob

fnames = glob("results/*/blimp_region_many.csv")
dat = pd.DataFrame()
for f in fnames:
    model_name = f.split("/")[-2]
    dat_model = pd.read_csv(f)
    dat["model"] = model_name
    dat = pd.concat([dat, dat_model])

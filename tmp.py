import pandas as pd
import xarray as xr

ds = xr.open_dataset("results/gpt2/blimp_region.nc")
dat = ds.to_dataframe().reset_index()
dat = dat.loc[(dat.region == 0) & (dat.eval_dataset == "principle_A_case_2"),]


dat.to_csv("tmp.csv", index=False)

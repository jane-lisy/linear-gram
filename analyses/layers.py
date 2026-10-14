import xarray as xr
import pandas as pd
from glob import glob

fnames = glob("results/*/layers.nc")

ds = {f.split("/")[1]: xr.open_dataset(f) for f in fnames}
ds = xr.concat(ds.values(), dim=pd.Index(ds.keys(), name="model_name"))

# convert to dataframe
df = ds.to_dataframe().reset_index()
# drop rows where accuracy is NaN
df = df.dropna(subset=["accuracy"])
df.to_csv("analyses/layers.csv", index=False)

fnames = glob("results/*/layers_random.nc")

ds = {f.split("/")[1]: xr.open_dataset(f) for f in fnames}
ds = xr.concat(ds.values(), dim=pd.Index(ds.keys(), name="model_name"))

# convert to dataframe
df = ds.to_dataframe().reset_index()
# drop rows where accuracy is NaN
df = df.dropna(subset=["accuracy"])
df.to_csv("analyses/layers_random.csv", index=False)

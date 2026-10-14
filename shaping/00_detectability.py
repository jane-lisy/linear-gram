import xarray as xr
import pandas as pd
from glob import glob
from src.utils import correction

fnames = glob("results/*/blimp_region.nc")
ds = {f.split("/")[-2]: xr.open_dataset(f) for f in fnames}
ds = xr.concat(ds.values(), pd.Index(ds.keys(), name="model"))

ds["success"] = (
    ("model", "fit_dataset", "eval_dataset", "region"),
    correction(ds, improvement=0.05),
)

dat = (
    ds["success"].mean(dim=["fit_dataset", "eval_dataset"]).to_dataframe().reset_index()
)
dat["accuracy"] = (
    ds["accuracy"]
    .mean(dim=["fit_dataset", "eval_dataset"])
    .to_dataframe()
    .reset_index()["accuracy"]
)
dat["accuracy_given_success"] = (
    ds["accuracy"]
    .where(ds["success"])
    .mean(dim=["fit_dataset", "eval_dataset"])
    .to_dataframe()
    .reset_index()["accuracy"]
)
print(dat)

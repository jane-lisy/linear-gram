import xarray as xr
import pandas as pd
from glob import glob
from scipy.stats import binomtest, false_discovery_control
from src.utils import correction

fnames = glob("results/*/one_to_one_jwocky.nc")
ds = {f.split("/")[-2]: xr.open_dataset(f) for f in fnames}
ds = xr.concat(ds.values(), pd.Index(ds.keys(), name="model"))

# add new dimensions fit_cond and eval_cond to indicate whether the fit/eval dataset is original or jabberwocky
ds = ds.assign_coords(
    fit_cond=(
        "fit_dataset",
        ["j" if d.startswith("j_") else "o" for d in ds.fit_dataset.values],
    ),
    eval_cond=(
        "eval_dataset",
        ["j" if d.startswith("j_") else "o" for d in ds.eval_dataset.values],
    ),
)

ds["success"] = (
    ("model", "fit_dataset", "eval_dataset"),
    correction(ds, improvement=0.05),
)

# summarize results by grouping by model, fit_cond, eval_cond
dat = ds["success"].to_dataframe().reset_index()
dat_success = (
    dat.groupby(["model", "fit_cond", "eval_cond"])
    .agg(success=("success", "mean"))
    .reset_index()
)
dat = ds[["success", "accuracy"]].to_dataframe().reset_index()
dat_accuracy = (
    dat.groupby(["model", "fit_cond", "eval_cond"])
    .agg(accuracy=("accuracy", "mean"))
    .reset_index()
)
dat_acc_given_success = (
    dat.groupby(["model", "fit_cond", "eval_cond"])
    .agg(acc_given_success=("accuracy", lambda x: x[dat.success].mean()))
    .reset_index()
)
dat = dat_success.merge(dat_accuracy, on=["model", "fit_cond", "eval_cond"])
dat = dat.merge(dat_acc_given_success, on=["model", "fit_cond", "eval_cond"])

dat.to_csv("summary/detectability_jwocky.csv", index=False)

# get dataset-level results for o -> o and j -> o
dat_dataset = (
    ds[["success", "accuracy"]].to_dataframe().reset_index().query("eval_cond == 'o'")
)
dat_dataset["fit_dataset"] = dat_dataset.fit_dataset.str.strip("j_")
dat_dataset.to_csv("summary/dataset_jwocky.csv", index=False)

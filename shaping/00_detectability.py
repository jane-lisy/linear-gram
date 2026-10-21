import xarray as xr
import pandas as pd
from glob import glob
from scipy.stats import binomtest, false_discovery_control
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
dat["detect_p"] = dat["success"].apply(
    lambda x: binomtest(int(x * 1600), 1600, p=0.05, alternative="greater").pvalue
)
# within each region, adjust p-values for multiple comparisons across models
for region in dat["region"].unique():
    region_mask = dat["region"] == region
    dat.loc[region_mask, "detect_p_adj"] = false_discovery_control(
        dat.loc[region_mask, "detect_p"].values, method="bh"
    )
dat["detect_sig"] = dat["detect_p_adj"] < 0.05
dat["probe"] = "One-to-one"

# get many-to-one
fnames = glob("results/*/blimp_region_many.csv")
dat_many = pd.DataFrame()
for f in fnames:
    model_name = f.split("/")[-2]
    dat_model = pd.read_csv(f)
    dat_model["model"] = model_name
    dat_many = pd.concat([dat_many, dat_model])
dat_many["success"] = correction(dat_many, improvement=0.05)
dat_many = (
    dat_many.groupby(["model", "region"])
    .agg(accuracy=("accuracy", "mean"), success=("success", "mean"))
    .reset_index()
)
dat_many["probe"] = "All-but-one"

dat = pd.concat([dat, dat_many], axis=0, ignore_index=True)
dat.to_csv("summary/detectability.csv", index=False)

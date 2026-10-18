import pandas as pd
import numpy as np
from src.utils import blimp

dataset_names = blimp(subset="all")

dat = pd.concat(
    [pd.read_csv(f"token_info/Llama-3.1-8B/{d}.csv") for d in dataset_names],
    ignore_index=True,
)
# label [bad, good, bad, ...]
dat["gram"] = dat.index % 2 != 0

dat_all = pd.DataFrame()

# print 20% and 80% quantiles of model_p distribution
quantiles = dat["model_p"].quantile([0.2, 0.8])
print("20% quantile of model_p:", quantiles[0.2])
print("80% quantile of model_p:", quantiles[0.8])

# summarize model_p distribution (in bins) depending on gram
max_p = dat["model_p"].max()
min_p = dat["model_p"].min()
bins = np.linspace(min_p, max_p, 50)
dat["model_p_bin"] = pd.cut(dat["model_p"], bins=bins, include_lowest=True)
dat["model_p_bin_start"] = dat["model_p_bin"].apply(lambda x: x.left)
dat_summary = (
    dat.groupby(["gram", "model_p_bin_start"]).size().reset_index(name="count")
)
dat_summary.to_csv("aux/results/example.csv", index=False)

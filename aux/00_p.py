# compute whether each model was performing above chance via probability at discerning grammatical from ungrammatical sentences
import pandas as pd
from itertools import product
from src.utils import blimp, scamp, model_names

dataset_names = blimp(subset="all") + scamp()
models = model_names(lang="en")

dat = {"dataset_name": [], "model": [], "score": [], "mean_diff": []}

for dataset_name, model_name in product(dataset_names, models):
    ds = pd.read_csv(f"token_info/{model_name}/{dataset_name}.csv")
    ds["pairId"] = ds.index // 2
    ds["gram"] = pd.read_csv(f"stim/{dataset_name}.csv")["gram"]
    ds = ds[["pairId", "gram", "model_p"]]
    # pivot wide
    ds_wide = ds.pivot(index="pairId", columns="gram", values="model_p").reset_index()
    # compute stats
    dat["dataset_name"].append(dataset_name)
    dat["model"].append(model_name)
    dat["score"].append((ds_wide.good > ds_wide.bad).mean())
    dat["mean_diff"].append((ds_wide.good - ds_wide.bad).mean())

dat = pd.DataFrame(dat)
dat.to_csv("aux/results/p.csv", index=False)

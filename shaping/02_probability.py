import pandas as pd
from glob import glob
from src.utils import correction

fnames = glob("results/*/probability.csv")

dat = pd.DataFrame()

for f in fnames:
    # load data (counter/favour)
    model_name = f.split("/")[-2]
    dat_model = pd.read_csv(f)
    # load data for original condition
    dat_0 = pd.read_csv(f.replace("probability", "all_but_one"))
    dat_0["region"] = 0
    dat_0["condition"] = "original"
    dat_1 = pd.read_csv(f.replace("probability", "blimp_region_many"))
    dat_1 = dat_1.loc[dat_1.region == 1]
    dat_1["condition"] = "original"
    # concat
    dat_model = pd.concat([dat_model, dat_0, dat_1], axis=0, ignore_index=True)
    dat_model["model"] = model_name
    dat = pd.concat([dat, dat_model], axis=0, ignore_index=True)

dat["success"] = correction(dat, improvement=0.05)
dat.sort_values(by=["model", "region", "eval_dataset", "condition"], inplace=True)

dat.to_csv("summary/probability.csv", index=False)

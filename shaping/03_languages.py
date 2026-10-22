import pandas as pd
from glob import glob
from src.utils import correction, get_x_benchmarks

fnames = glob("results/*/languages.csv")

dat = pd.DataFrame()

for f in fnames:
    # load data (counter/favour)
    model_name = f.split("/")[-2]
    dat_model = pd.read_csv(f)
    dat_model["model"] = model_name
    dat = pd.concat([dat, dat_model], axis=0, ignore_index=True)

dat["success"] = correction(dat, improvement=0.05)

# load benchmark info and merge
benchmark_names = get_x_benchmarks()
b_info = pd.DataFrame()
for benchmark in benchmark_names:
    b_info_b = pd.read_csv(f"stimx/meta/{benchmark}.csv")
    b_info_b["benchmark"] = benchmark
    if "clams" in benchmark:
        b_info_b["language"] = benchmark.split("_")[1].split(".")[0]
    elif benchmark == "rublimp":
        b_info_b["language"] = "ru"
    elif benchmark == "zhoblimp":
        b_info_b["language"] = "zh"
    b_info = pd.concat([b_info, b_info_b], axis=0, ignore_index=True)


dat = dat.merge(b_info, left_on="eval_dataset", right_on="dataset_name", how="left")
dat.drop(columns=["dataset_name"], inplace=True)

dat.to_csv("summary/languages.csv", index=False)

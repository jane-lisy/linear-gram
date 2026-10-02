import pandas as pd
from glob import glob

got_path = "../extern/geometry-of-truth/datasets"
stim_path = "stim"
max_sents = 2000

file_paths = glob(f"{got_path}/*.csv")
meta = {"dataset_name": [], "num_sentences": []}

# skip these datasets
skip_datasets = ["likely_old", "likely"]

for file_path in file_paths:
    dataset_name = file_path.split("/")[-1].split(".")[0]
    if dataset_name in skip_datasets:
        print("Skipping", dataset_name)
        continue
    dat = pd.read_csv(file_path)
    try:
        dat = dat[["statement", "label"]]
    except KeyError:
        print(dataset_name, "does not have 'statement' and 'label' columns, skipping.")
        continue
    # rename to "sentence" and "gram"
    dat = dat.rename(columns={"statement": "sentence", "label": "gram"})
    # change values in gram to 1: good and 0: bad
    dat["gram"] = dat["gram"].replace({1: "good", 0: "bad"})
    # sample if too many sentences
    if len(dat) > max_sents:
        dat = dat.sample(max_sents, random_state=42).reset_index(drop=True)
    # save to stim
    dat.to_csv(f"{stim_path}/{dataset_name}.csv", index=False)

    # add dataset_name to metadata
    meta["dataset_name"].append(dataset_name)
    meta["num_sentences"].append(len(dat))

# export meta
meta_df = pd.DataFrame(meta)
meta_df["benchmark"] = "got"

all_meta = pd.read_csv(f"{stim_path}/meta/other.csv")
# Merge with other metadata, overwrite previous benchmark = got
all_meta = all_meta[all_meta.benchmark != "got"]
merged_meta = pd.concat([all_meta, meta_df], ignore_index=True)
merged_meta.to_csv(f"{stim_path}/meta/other.csv", index=False)

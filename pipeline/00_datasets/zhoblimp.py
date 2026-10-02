import pandas as pd
from glob import glob

zhoblimp_path = "../extern/ZhoBLiMP"
stim_path = "stimx"

dat_paths = glob(f"{zhoblimp_path}/*.jsonl")
UIDs = []
phenomena = []

for dat_path in dat_paths:
    dat = pd.read_json(dat_path, lines=True)
    # add zh_ prefix to UID
    dat["UID"] = "zh_" + dat.UID
    phenomena.append(dat.loc[0, "phenomenon"])
    UIDs.append(dat.loc[0, "UID"])
    # pivot longer
    dat = dat.melt(
        id_vars=["phenomenon", "UID", "pairID"],
        value_vars=["sentence_good", "sentence_bad"],
        var_name="gram",
        value_name="sentence",
    )
    dat.rename(columns={"UID": "dataset_name"}, inplace=True)
    dat["gram"] = dat["gram"].str.replace("sentence_", "")
    dat = dat.sort_values(by=["pairID", "gram"]).reset_index(drop=True)

    out_path = f"{stim_path}/{dat.loc[0, 'dataset_name']}.csv"
    dat.to_csv(out_path, index=False)

# save phenomena list
phen_df = pd.DataFrame({"dataset_name": UIDs, "phenomenon": phenomena})
phen_df.to_csv(f"{stim_path}/meta/zhoblimp.csv", index=False)

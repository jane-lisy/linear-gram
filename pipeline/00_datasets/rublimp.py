import pandas as pd
from glob import glob

# source = grammatical, target = ungrammatical
rublimp_path = "../extern/RuBLiMP"
stim_path = "stimx"

# grab dataset names
dat_paths = glob(f"{rublimp_path}/datasets/*.csv")
UIDs = []
phenomena = []

for dat_path in dat_paths:
    dat = pd.read_csv(dat_path)
    # add ru_ prefix to UID
    dat["dataset_name"] = "ru_" + dat_path.split("/")[-1].split(".")[0]
    phenomena.append(dat.loc[0, "PID"])
    UIDs.append(dat.loc[0, "dataset_name"])
    # only keep relevant columns
    dat = dat[
        [
            "PID",
            "dataset_name",
            "source_sentence",
            "target_sentence",
            "source_word",
            "target_word",
        ]
    ]
    # pivot longer
    dat = dat.melt(
        id_vars=["PID", "dataset_name", "source_word", "target_word"],
        value_vars=["source_sentence", "target_sentence"],
        var_name="gram",
        value_name="sentence",
    )
    dat["pairID"] = list(range(len(dat) // 2)) * 2
    dat["gram"] = dat.gram.apply(lambda x: "good" if x == "source_sentence" else "bad")
    dat["word"] = dat.apply(
        lambda x: x.source_word if x.gram == "good" else x.target_word, axis=1
    )
    dat = dat[["PID", "dataset_name", "pairID", "sentence", "gram", "word"]]
    dat.sort_values(by=["pairID", "gram"], inplace=True)

    out_path = f"{stim_path}/{dat.loc[0, 'dataset_name']}.csv"

    dat.to_csv(out_path, index=False)

# save phenomena list
phen_df = pd.DataFrame({"dataset_name": UIDs, "phenomenon": phenomena})
phen_df.to_csv(f"{stim_path}/meta/rublimp.csv", index=False)

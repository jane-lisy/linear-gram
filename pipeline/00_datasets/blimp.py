import pandas as pd
from glob import glob

blimp_path = "../extern/blimp"
stim_path = "stim"

dat_paths = glob(f"{blimp_path}/data/*.jsonl")
pfx_type = {"none": [], "1pfx": [], "2pfx": []}
pfxs = []
ling_cat = []
UIDs = []
fields = []

# get probabilities for each dataset
prob_paths = glob(f"{blimp_path}/raw_results/all_outputs/*.jsonl")
prob_dat = None
for prob_path in prob_paths:
    model_name = prob_path.split("/")[-1].split("_")[0]
    dat_ = pd.read_json(prob_path, lines=True)
    dat_ = dat_[["UID", "pairID", "prob_good", "prob_bad"]]
    dat_ = dat_.melt(
        id_vars=["UID", "pairID"],
        value_vars=["prob_good", "prob_bad"],
        var_name="gram",
        value_name=f"prob_{model_name}",
    )
    dat_["gram"] = dat_["gram"].str.replace("prob_", "")

    if prob_dat is None:
        prob_dat = dat_
    else:
        prob_dat = pd.merge(prob_dat, dat_, on=["UID", "pairID", "gram"], how="left")

for dat_path in dat_paths:
    dat = pd.read_json(dat_path, lines=True)

    ling_cat.append(dat.loc[0, "linguistics_term"])
    UIDs.append(dat.loc[0, "UID"])
    fields.append(dat.loc[0, "field"])

    if dat.one_prefix_method.tolist()[0]:
        pfx_type["1pfx"].append(dat.loc[0, "UID"])
        id_vars = ["one_prefix_prefix"]
        value_vars = ["one_prefix_word_good", "one_prefix_word_bad"]
        pfxs.append("one")
    elif dat.two_prefix_method.tolist()[0]:
        pfx_type["2pfx"].append(dat.loc[0, "UID"])
        id_vars = ["two_prefix_word"]
        value_vars = ["two_prefix_prefix_good", "two_prefix_prefix_bad"]
        pfxs.append("two")
    else:
        pfx_type["none"].append(dat.loc[0, "UID"])
        id_vars = []
        value_vars = []
        pfxs.append("none")

    # pivot longer
    dat = dat.melt(
        id_vars=["field", "linguistics_term", "UID", "lexically_identical", "pairID"]
        + id_vars,
        value_vars=["sentence_good", "sentence_bad"] + value_vars,
        var_name="tmp",
        value_name="tmp_value",
        ignore_index=False,
    )

    dat[["measure", "gram"]] = dat["tmp"].str.extract(r"(\w+)_(\w+)$", expand=True)
    dat.drop(columns=["tmp"], inplace=True)

    # pivot wider
    dat = dat.pivot_table(
        index=[col for col in dat.columns if col not in ["measure", "tmp_value"]],
        columns="measure",
        values="tmp_value",
        aggfunc="first",
    ).reset_index()

    # rename columns
    dat.rename(
        columns={
            "one_prefix_prefix": "prefix",
            "one_prefix_word": "word",
            "two_prefix_prefix": "prefix",
            "two_prefix_word": "word",
        },
        inplace=True,
    )
    # merge with probabilities
    dat = pd.merge(dat, prob_dat, on=["UID", "pairID", "gram"], how="left")

    # rename: linguistics_term -> phenomenon, UID -> dataset_name
    dat.rename(
        columns={"linguistics_term": "phenomenon", "UID": "dataset_name"}, inplace=True
    )

    # save to CSV
    dat.to_csv(
        dat_path.replace(f"{blimp_path}/data", stim_path).replace(".jsonl", ".csv"),
        index=False,
    )

# save prefix type information
for pfx, uids in pfx_type.items():
    with open(f"{stim_path}/meta/{pfx}.txt", "w") as f:
        for uid in uids:
            f.write(f"{uid}\n")

# save linguistic categories and UIDs
ling_cat_df = pd.DataFrame(
    {"field": fields, "phenomenon": ling_cat, "dataset_name": UIDs, "pfx": pfxs}
)
# rename field = "syntax/semantics" to "syntax_semantics"
ling_cat_df["field"] = ling_cat_df["field"].replace(
    {"syntax/semantics": "syntax_semantics"}
)
# sort by phenomenon and then dataset
ling_cat_df.sort_values(by=["field", "phenomenon", "dataset_name"], inplace=True)
ling_cat_df.to_csv(f"{stim_path}/meta/blimp_info.csv", index=False)

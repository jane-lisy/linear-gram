import pandas as pd

drive_path = "../extern/tuckute-drive/stim.csv"
max_sents = 2000
meta = {"dataset_name": [], "num_sentences": []}

dat = pd.read_csv(drive_path)
dat = dat.loc[dat.rating_gram_mean > 4.0]
# keep unique sentences
dat = dat.drop_duplicates(subset=["sentence"])
print(len(dat), "sentences after dropping duplicates")
factors = [
    "arousal",
    "conversational",
    "sense",
    "frequency",
    "imageability",
    "others_thoughts",
    "physical",
    "places",
    "valence",
]

for f in factors:
    col = f"rating_{f}_mean"
    # take lowest 1000 and highest 1000
    # low = dat.nsmallest(max_sents // 2, col)
    # high = dat.nlargest(max_sents // 2, col)
    # set low: below mean, high: above mean
    mean = dat[col].mean()
    low = dat.loc[dat[col] < mean]
    high = dat.loc[dat[col] > mean]
    # print number of sentences in each
    print(f"{f}: {len(low)} low, {len(high)} high")

    d = pd.DataFrame(
        {
            "sentence": low.sentence.tolist() + high.sentence.tolist(),
            "gram": ["bad"] * len(low) + ["good"] * len(high),
            "rating": low[col].tolist() + high[col].tolist(),
        }
    )

    # d.to_csv(f"stim/drive_{f}.csv", index=False)

    # add dataset_name to metadata
    meta["dataset_name"].append(f"drive_{f}")
    meta["num_sentences"].append(len(d))

# export meta
meta_df = pd.DataFrame(meta)
meta_df["benchmark"] = "drive"
all_meta = pd.read_csv(f"stim/meta/other.csv")
# Merge with other metadata, overwrite previous benchmark = drive
all_meta = all_meta[all_meta.benchmark != "drive"]
merged_meta = pd.concat([all_meta, meta_df], ignore_index=True)
# merged_meta.to_csv(f"stim/meta/other.csv", index=False)

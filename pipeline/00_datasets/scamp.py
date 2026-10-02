import pandas as pd
from glob import glob

scamp_dir = "../extern/inductive-bias-distillation/scamp"
plausible_dir = "scamp_plausible"
implausible_dir = "scamp_implausible"
filenames = glob(f"{scamp_dir}/{plausible_dir}/*.tsv") + glob(
    f"{scamp_dir}/{implausible_dir}/*.tsv"
)
scamp_man = pd.read_csv("manual/scamp.csv")

metadata = {"dataset_name": [], "phenomenon": [], "subset": [], "n_sentences": []}

for f in filenames:
    d = pd.read_csv(f, sep="\t", header=None, names=["good", "bad"])
    # interleave good and bad sentences
    sents = [val for pair in zip(d.good, d.bad) for val in pair]

    # edit sentences
    # capitalize first letter
    sents = [s.capitalize() for s in sents]
    # remove spaces before punctuation
    sents = [
        s.replace(" .", ".")
        .replace(" ,", ",")
        .replace(" !", "!")
        .replace(" ?", "?")
        .replace(" '", "'")
        .replace(" n't", "n't")
        for s in sents
    ]
    # sometimes can't is cann't
    sents = [s.replace("cann't", "can't") for s in sents]

    dat = pd.DataFrame({"sentence": sents, "gram": ["good", "bad"] * len(d)})

    # add metadata
    dataset_name = f.split("/")[-1].replace(".tsv", "")
    if dataset_name.endswith("implausible"):
        metadata["subset"].append("implausible")
    else:
        dataset_name = f"{dataset_name}_plausible"
        metadata["subset"].append("plausible")
    metadata["dataset_name"].append(dataset_name)
    metadata["phenomenon"].append(
        scamp_man[scamp_man["dataset_name"] == dataset_name]["phenomenon"].values[0]
    )
    metadata["n_sentences"].append(len(sents))

    # save
    dat.to_csv(f"stim/{dataset_name}.csv", index=False)

meta_dat = pd.DataFrame(metadata)
meta_dat.to_csv("stim/meta/scamp_info.csv", index=False)

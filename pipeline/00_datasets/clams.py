import pandas as pd
from glob import glob

clams_path = "../extern/clams"
langs = ["de", "fr", "he", "ru"]

lang_info = []
dataset_names = []

for lang in langs:
    dat_paths = glob(f"{clams_path}/{lang}_evalset/*.txt")
    for dat_path in dat_paths:
        dataset_name = dat_path.split("/")[-1].split(".")[0]
        dat = pd.read_csv(dat_path, sep="\t", header=None, names=["gram", "sentence"])
        dat["gram"] = dat["gram"].apply(lambda x: "good" if x == 1 else "bad")
        dat["pairId"] = dat.index // 2
        dat["dataset_name"] = dataset_name
        # fix up space between punctuations
        dat["sentence"] = dat["sentence"].str.replace(" , ", ", ")
        dat["sentence"] = dat["sentence"].str.replace("l' ", "l'", regex=False)
        dat["sentence"] = dat["sentence"].str.replace("d' ", "d'", regex=False)
        dat["sentence"] = dat["sentence"].str.replace("n' ", "n'", regex=False)
        # add period at end of sentence
        dat["sentence"] = dat["sentence"] + "."
        dat = dat[["dataset_name", "pairId", "sentence", "gram"]]
        dat.sort_values(by=["pairId", "gram"], inplace=True)
        # take 1k pairs for now
        dat = dat.loc[dat.pairId < 1000].reset_index(drop=True)
        # save out
        out_path = f"stimx/clams_{lang}_{dataset_name}.csv"
        dat.to_csv(out_path, index=False)
        # save dataset name and language info
        dataset_names.append(f"clams_{lang}_{dataset_name}")
        lang_info.append(lang)

# save dataset name and language info
lang_df = pd.DataFrame({"dataset_name": dataset_names, "language": lang_info})
## save one df per language
for lang in langs:
    lang_df.loc[lang_df.language == lang, ["dataset_name"]].to_csv(
        f"stimx/meta/clams_{lang}.csv", index=False
    )

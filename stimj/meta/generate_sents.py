import pandas as pd
from tqdm import tqdm
from src.utils import blimp
from src.jwocky import generate_jabberwocky

dataset_names = blimp(subset="all")

lemma_bank = dict()  # to ensure consistent lemma replacement across sentences

for dataset_name in tqdm(dataset_names):
    dat = pd.read_csv(f"stim/{dataset_name}.csv")
    dat = dat[["sentence", "pairID", "gram", "dataset_name"]]
    # generate jabberwocky sentences
    dat["j_sentence"] = dat.sentence.apply(
        lambda x: generate_jabberwocky(x, lemma_bank=lemma_bank)[0]
    )
    # rename columns
    dat = dat.rename(columns={"sentence": "o_sentence", "j_sentence": "sentence"})
    # save
    dat.to_csv(f"stimj/j_{dataset_name}.csv", index=False)

# save lemma bank for future reference
pd.DataFrame.from_dict(lemma_bank, orient="index").to_csv(
    "stimj/meta/lemma_bank.csv", header=False
)

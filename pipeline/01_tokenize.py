import os
import argparse
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer
from src.utils import Config, get_datasets
from src.tokenization import crit_ids

# parse arguments, config
parser = argparse.ArgumentParser()
parser.add_argument("-l", "--lang", type=str, default="en", choices=["en", "x"])
parser.add_argument("-s", "--scc_id", type=int, default=None)
parser.add_argument("-local", type=bool, default=False)

args = parser.parse_args()
c = Config(scc_id=args.scc_id, lang="en", local=args.local)

# model and dataset names
model_name = c.model_name
dataset_names = get_datasets(args.lang)

# load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    c.model_data["full_name"],
    use_fast=True,
    cache_dir=c.cache_dir,
    device_map="auto",
    token=c.token,
)

# get short model name for folder naming

if not os.path.exists(f"token_info/{model_name}"):
    os.makedirs(f"token_info/{model_name}")

print(f"*** Model: {model_name} ***")

for dataset_name in tqdm(dataset_names):
    fname = f"token_info/{model_name}/{dataset_name}.csv"
    if os.path.exists(fname):
        print(f"Skipping dataset {dataset_name}, it already exists.")
        continue
    if args.lang == "x":
        sents = pd.read_csv(f"stimx/{dataset_name}.csv")
    else:
        sents = pd.read_csv(f"stim/{dataset_name}.csv")

    # tokenize sentences, get tokens
    enc = tokenizer(sents.sentence.tolist(), padding_side="right")
    tokens = [
        tokenizer.convert_ids_to_tokens(enc["input_ids"][i])
        for i in range(len(enc["input_ids"]))
    ]

    # extract relevant info
    sents["tokens"] = [", ".join(toks) for toks in tokens]
    sents["n_tokens"] = [len(toks) for toks in tokens]
    keep_cols = ["tokens", "n_tokens"]
    if "prefix" in sents.columns and "word" in sents.columns:
        sents[["prefix_end", "crit_end"]] = sents.apply(
            lambda row: crit_ids(enc, row.name, row["prefix"], row["word"]),
            axis=1,
            result_type="expand",
        )
        keep_cols += ["prefix_end", "crit_end"]

    # only keep relevant columns
    sents[keep_cols].to_csv(fname, index=False)

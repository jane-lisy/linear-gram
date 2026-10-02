import argparse
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.utils import Config, get_datasets
from src.models import add_pad_token
from src.stringprob import seq_score

batch_size = 10

# parse arguments
parser = argparse.ArgumentParser()
parser.add_argument("-b", "--batch_size", type=int, default=25)
parser.add_argument("-s", "--scc_id", type=int, default=None)

args = parser.parse_args()

# get configs
c = Config(scc_id=args.scc_id)

# model and dataset names
model_name = c.model_name
dataset_names = get_datasets("en")

# load model and tokenizer
model = AutoModelForCausalLM.from_pretrained(
    c.model_data["full_name"],
    cache_dir=c.cache_dir,
    device_map="auto",
    token=c.token,
)
tokenizer = AutoTokenizer.from_pretrained(
    c.model_data["full_name"],
    use_fast=True,
    cache_dir=c.cache_dir,
    device_map="auto",
    token=c.token,
)
tokenizer, model = add_pad_token(tokenizer, model)

for dataset_name in tqdm(dataset_names):
    filename = f"token_info/{model_name}/{dataset_name}.csv"
    dat = pd.read_csv(filename)
    # skip if already has model_p column
    if "model_p" in dat.columns:
        print(f"Skipping dataset {dataset_name}, already has model_p column.")
        continue
    sents = pd.read_csv(f"stim/{dataset_name}.csv")["sentence"].tolist()
    scores = []
    for i in range(0, len(sents), batch_size):
        batch = sents[i : i + batch_size]
        batch_scores = seq_score(batch, tokenizer, model)
        scores.extend(batch_scores)
    dat["model_p"] = scores
    # remove prob_ columns if they exist
    prob_cols = [col for col in dat.columns if col.startswith("prob_")]
    dat = dat.drop(columns=prob_cols)
    dat.to_csv(filename, index=False)

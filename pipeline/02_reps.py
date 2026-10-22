import os
import argparse
import numpy as np
from tqdm import tqdm
from src.utils import Config, get_datasets, blimp
from src.models import load_model
from src.tokenization import sent_info
from src.reps import final_on_final, regional_on_final

# parse arguments, config
parser = argparse.ArgumentParser()
parser.add_argument("-l", "--lang", type=str, default="en", choices=["en", "x", "j"])
parser.add_argument("-b", "--batch_size", type=int, default=25)
parser.add_argument("-s", "--scc_id", type=int, default=None)

args = parser.parse_args()
c = Config(scc_id=args.scc_id, local=(args.scc_id is not None), lang="en")

# model and dataset names
model_name = c.model_name
dataset_names = get_datasets(args.lang)

# load model and tokenizer
tokenizer, model = load_model(c.model_data["full_name"], c, fast=True)

# set up folder
if not os.path.exists(f"sent_reps/{model_name}"):
    os.makedirs(f"sent_reps/{model_name}")

print(f"*** Model: {model_name} ***")

for dataset_name in tqdm(dataset_names):
    # set output path, skip if exists
    o_path = f"sent_reps/{model_name}/{dataset_name}.npy"
    if os.path.exists(o_path):
        print(f"{o_path} exists, skipping...")
        continue

    # load sent info
    sents, lengths, prefix_ids, target_ids = sent_info(
        model_name, dataset_name, lang=args.lang
    )
    if prefix_ids is None or target_ids is None:
        # final region only: final_on_final
        reps = final_on_final(sents, lengths, tokenizer, model, args.batch_size)
    else:
        # regional on final
        reps = regional_on_final(
            sents, lengths, prefix_ids, target_ids, tokenizer, model, args.batch_size
        )

    # save reps
    np.save(o_path, reps)

    # remove reps from memory
    del reps

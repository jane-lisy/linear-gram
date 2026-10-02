import os
import argparse
import numpy as np
from tqdm import tqdm
from src.utils import Config, blimp
from src.models import load_model
from src.tokenization import sent_info
from src.reps import final_on_layers

# parse arguments, config
parser = argparse.ArgumentParser()
parser.add_argument("-b", "--batch_size", type=int, default=25)
parser.add_argument("-s", "--scc_id", type=int, default=None)

args = parser.parse_args()
c = Config(scc_id=args.scc_id, lang="en")

# model and dataset names
model_name = c.model_name
dataset_names = blimp()

# load model and tokenizer
tokenizer, model = load_model(c.model_data["full_name"], c, fast=False)

# set up folder
if not os.path.exists(f"sent_reps/{model_name}"):
    os.makedirs(f"sent_reps/{model_name}")

print(f"*** Model: {model_name} ***")

for dataset_name in tqdm(dataset_names):
    # set output path, skip if exists
    o_path = f"sent_reps_layer/{model_name}/0/{dataset_name}.npy"
    if os.path.exists(o_path):
        print(f"{o_path} exists, skipping...")
        # continue

    # load sent info
    sents, lengths, prefix_ids, target_ids = sent_info(
        model_name, dataset_name, lang="en"
    )
    reps = final_on_layers(sents, lengths, tokenizer, model, args.batch_size)

    # save reps
    for l in range(len(reps)):
        o_path = f"sent_reps_layer/{model_name}/{l}/{dataset_name}.npy"
        if not os.path.exists(f"sent_reps_layer/{model_name}/{l}"):
            os.makedirs(f"sent_reps_layer/{model_name}/{l}", exist_ok=True)
        np.save(o_path, reps[l])

    # remove reps from memory
    del reps

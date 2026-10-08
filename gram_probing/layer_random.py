import os
import argparse
import torch
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm
from scipy.stats import ttest_ind
from src.tokenization import sent_info
from src.reps import final_on_layers
from src.sampling import generic_sample
from src.utils import Config, blimp
from src.models import load_model
from src.mm import MMProbe, score_probes_batch

# parse arguments, config
parser = argparse.ArgumentParser()
parser.add_argument(
    "-r", "--runs", type=int, default=5, help="number of runs, per test/null cond"
)
parser.add_argument(
    "-b",
    "--batch_size",
    type=int,
    default=10,
    help="batch size for obtaining representations",
)
parser.add_argument("-s", "--scc_id", type=int, default=None)
args = parser.parse_args()
c = Config(scc_id=args.scc_id)

# model and dataset names
model_name = c.model_name
dataset_names = blimp()

# load model and tokenizer
tokenizer, model = load_model(c.model_data["full_name"], c, fast=False)

# container
n_layers = c.model_data["layers"]
results = {
    "accuracy": np.zeros((len(dataset_names), n_layers)),
    "sd": np.zeros((len(dataset_names), n_layers)),
    "pval": np.zeros((len(dataset_names), n_layers)),
    "null_diff": np.zeros((len(dataset_names), n_layers)),
}

# fit probes over LI-Adger
probes = {
    "test": {l: [] for l in range(n_layers)},
    "null": {l: [] for l in range(n_layers)},
}
sents, lengths, _, _ = sent_info(model_name, "li_adger")
reps = final_on_layers(sents, lengths, tokenizer, model, args.batch_size)
reps = np.moveaxis(np.array(reps), 0, 1)  # shape: (n_sents, n_layers, hidden_size)
reps = torch.Tensor(reps).to(c.device)
gram = pd.read_csv(f"stim/li_adger.csv").gram.tolist()
gram = [1 if g == "good" else 0 for g in gram]
gram = torch.Tensor(gram).to(c.device)
for r in range(args.runs):
    X_fit, _, Y_fit, _ = generic_sample(reps, gram)
    Y_fit_null = Y_fit[torch.randperm(len(Y_fit))]  # shuffle labels for null
    for l in range(n_layers):
        # fit test/null probes per layer
        mm_test = MMProbe(device=c.device)
        mm_test.fit(X_fit[:, l, :], Y_fit)
        mm_null = MMProbe(device=c.device)
        mm_null.fit(X_fit[:, l, :], Y_fit_null)
        # eval
        probes["test"][l].append(mm_test)
        probes["null"][l].append(mm_null)

for d, dataset_name in tqdm(enumerate(dataset_names)):
    # process sentences to get reps
    sents, lengths, _, _ = sent_info(model_name, dataset_name)
    reps = final_on_layers(sents, lengths, tokenizer, model, args.batch_size)
    reps = np.moveaxis(np.array(reps), 0, 1)  # shape: (n_sents, n_layers, hidden_size)
    reps = torch.Tensor(reps).to(c.device)
    # get gram
    gram = pd.read_csv(f"stim/{dataset_name}.csv").gram.tolist()
    gram = [1 if g == "good" else 0 for g in gram]
    gram = torch.Tensor(gram).to(c.device)
    # container for local results
    results_local = {
        "test": np.zeros((n_layers, args.runs)),
        "null": np.zeros((n_layers, args.runs)),
    }
    for l in range(n_layers):
        # score test/null probes per layer
        results_local["test"][l, :] = score_probes_batch(
            probes["test"][l], reps[:, l, :], gram
        )
        results_local["null"][l, :] = score_probes_batch(
            probes["null"][l], reps[:, l, :], gram
        )

    # summarize results
    results["accuracy"][d, :] = results_local["test"].mean(axis=1)
    results["sd"][d, :] = results_local["test"].std(axis=1)
    results["pval"][d, :] = ttest_ind(
        results_local["test"].T,
        results_local["null"].T,
        axis=0,
        equal_var=False,
        alternative="greater",
    ).pvalue
    results["null_diff"][d, :] = results_local["test"].mean(axis=1) - results_local[
        "null"
    ].mean(axis=1)

# save results
ds = xr.Dataset(
    data_vars={
        "accuracy": (["dataset_name", "layer"], results["accuracy"]),
        "sd": (["dataset_name", "layer"], results["sd"]),
        "pval": (["dataset_name", "layer"], results["pval"]),
        "null_diff": (["dataset_name", "layer"], results["null_diff"]),
    },
    coords={
        "dataset_name": dataset_names,
        "layer": np.arange(n_layers),
    },
)
os.makedirs(f"results/{c.model_name}/", exist_ok=True)
ds.to_netcdf(f"results/{c.model_name}/layers_random.nc")

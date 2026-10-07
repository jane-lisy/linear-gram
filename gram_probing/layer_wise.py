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
from src.mm import MMProbe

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

# iterate over datasets, fit on 80% and test on held-out 20%
## container
n_layers = c.model_data["layers"]
results = {
    "accuracy": np.zeros((len(dataset_names), n_layers)),
    "sd": np.zeros((len(dataset_names), n_layers)),
    "pval": np.zeros((len(dataset_names), n_layers)),
    "null_diff": np.zeros((len(dataset_names), n_layers)),
}
for d, dataset_name in tqdm(enumerate(dataset_names)):
    # process sentences to get reps
    sents, lengths, prefix_ids, target_ids = sent_info(
        model_name, dataset_name, lang="en"
    )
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
    # iterate over runs, batch layers
    for r in range(args.runs):
        X_fit, X_eval, Y_fit, Y_eval = generic_sample(reps, gram)
        Y_fit_null = Y_fit[torch.randperm(len(Y_fit))]  # shuffle labels for null
        for l in range(n_layers):
            # fit test/null probes per layer
            mm_test = MMProbe(device=c.device)
            mm_test.fit(X_fit[:, l, :], Y_fit)
            mm_null = MMProbe(device=c.device)
            mm_null.fit(X_fit[:, l, :], Y_fit_null)
            # eval
            results_local["test"][l, r] = mm_test.score(X_eval[:, l, :], Y_eval)
            results_local["null"][l, r] = mm_null.score(X_eval[:, l, :], Y_eval)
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
ds.to_netcdf(f"results/{c.model_name}/layers.nc")

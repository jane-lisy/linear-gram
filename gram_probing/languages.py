import os
import argparse
import torch
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm
from functools import partial
from itertools import product
from scipy.stats import ttest_ind
from src.utils import Config, get_datasets, get_x_benchmarks
from src.mm import MMProbe, score_probes_batch
from src.sampling import leave_out_simple

# parse arguments, config
parser = argparse.ArgumentParser()
parser.add_argument(
    "-r", "--runs", type=int, default=5, help="number of runs, per test/null cond"
)
parser.add_argument("-s", "--scc_id", type=int, default=None)
args = parser.parse_args()

# get model_name #TODO: not handcode mapping to manual/models.csv
model_names = {
    1: ("OLMo-7B-hf", 6),
    2: ("OLMo-2-1124-7B", 8),
    3: ("Llama-3.2-3B", 11),
    4: ("Llama-3.1-8B", 12),
    5: ("Qwen3-4B", 23),
}
model_name = model_names[args.scc_id][0]
c = Config(scc_id=model_names[args.scc_id][1])

# cross language: fit probes on BLAMP, test on each non-English dataset
dataset_names = get_datasets("blamp")
reps = dict()
for d in dataset_names:
    reps[d] = dict()
    X_reps = np.load(f"sent_reps/{c.model_name}/{d}.npy")[:, 0, :]
    X_reps = torch.Tensor(X_reps).to(c.device)
    reps[d]["X"] = X_reps - torch.mean(X_reps, dim=0, keepdim=True)  # center reps
    del X_reps
    reps[d]["Y"] = pd.read_csv(f"stim/{d}.csv").gram.tolist()
    reps[d]["Y"] = torch.Tensor([1 if t == "good" else 0 for t in reps[d]["Y"]]).to(
        c.device
    )

# fit English probes
probes = {"test": [], "null": []}
for run in range(args.runs):
    X_fit, Y_fit = leave_out_simple(
        reps, banned_datasets=[], dataset_pool=dataset_names
    )
    # fit test and null probes, append
    mm_test = MMProbe(device=c.device)
    mm_test.fit(X_fit, Y_fit)
    probes["test"].append(mm_test)
    mm_null = MMProbe(device=c.device)
    Y_fit = Y_fit[torch.randperm(len(Y_fit))]  # shuffle labels for null
    mm_null.fit(X_fit, Y_fit)
    probes["null"].append(mm_null)

# load non-English datasets and test each
## containers
reps = dict()
dataset_names = get_datasets("x")

## global results (dim 2 for within vs. english -> non-english)
global_results = {
    "accuracy": np.zeros((len(dataset_names), 2)),
    "sd": np.zeros((len(dataset_names), 2)),
    "pval": np.zeros((len(dataset_names), 2)),
    "null_diff": np.zeros((len(dataset_names), 2)),
}

for d_id, d in enumerate(dataset_names):
    # load reps and labels
    reps[d] = dict()
    X_reps = np.load(f"sent_reps/{c.model_name}/{d}.npy")[:, 0, :]
    X_reps = torch.Tensor(X_reps).to(c.device)
    reps[d]["X"] = X_reps - torch.mean(X_reps, dim=0, keepdim=True)  # center reps
    del X_reps
    reps[d]["Y"] = pd.read_csv(f"stimx/{d}.csv").gram.tolist()
    reps[d]["Y"] = torch.Tensor([1 if t == "good" else 0 for t in reps[d]["Y"]]).to(
        c.device
    )
    # score probes on this dataset
    test_acc = score_probes_batch(probes["test"], reps[d]["X"], reps[d]["Y"])
    null_acc = score_probes_batch(probes["null"], reps[d]["X"], reps[d]["Y"])
    global_results["accuracy"][d_id, 0] = np.mean(test_acc)
    global_results["sd"][d_id, 0] = np.std(test_acc)
    global_results["null_diff"][d_id, 0] = np.mean(test_acc) - np.mean(null_acc)
    global_results["pval"][d_id, 0] = ttest_ind(
        test_acc, null_acc, equal_var=False, alternative="greater"
    ).pvalue

# set up mappings lang/benchmark -> phenomenon -> dataset
benchmark_names = get_x_benchmarks()
for benchmark in benchmark_names:
    b_info = pd.read_csv(f"stimx/meta/{benchmark}.csv")
    dataset_names_b = b_info.dataset_name.tolist()
    if "phenomenon" in b_info.columns:
        map_pheno = {
            p: b_info[b_info.phenomenon == p].dataset_name.tolist()
            for p in b_info.phenomenon.unique()
        }
    else:
        map_pheno = {d: [d] for d in dataset_names_b}

    for pheno, pheno_datasets in tqdm(map_pheno.items()):
        # containers
        probes = {"test": [], "null": []}
        local_results = {
            "test": np.zeros((len(pheno_datasets), args.runs)),
            "null": np.zeros((len(pheno_datasets), args.runs)),
        }
        for run in range(args.runs):
            # sampling all non-pheno datasets, test on pheno datasets
            X_fit, Y_fit = leave_out_simple(
                reps,
                banned_datasets=pheno_datasets,
                dataset_pool=dataset_names_b,
                no_mp=True,
            )
            # fit test and null probes, append
            mm_test = MMProbe(device=c.device)
            mm_test.fit(X_fit, Y_fit)
            probes["test"].append(mm_test)
            mm_null = MMProbe(device=c.device)
            Y_fit = Y_fit[torch.randperm(len(Y_fit))]  # shuffle labels for null
            mm_null.fit(X_fit, Y_fit)
            probes["null"].append(mm_null)
        # score probes on pheno datasets
        for d_id, d in enumerate(pheno_datasets):
            X_test, Y_test = reps[d]["X"], reps[d]["Y"]
            local_results["test"][d_id, :] = score_probes_batch(
                probes["test"], X_test, Y_test
            )
            local_results["null"][d_id, :] = score_probes_batch(
                probes["null"], X_test, Y_test
            )
        # summarize results
        g_ids = [dataset_names.index(d) for d in pheno_datasets]
        global_results["accuracy"][g_ids, 1] = local_results["test"].mean(axis=1)
        global_results["sd"][g_ids, 1] = local_results["test"].std(axis=1)
        global_results["null_diff"][g_ids, 1] = (
            local_results["test"] - local_results["null"]
        ).mean(axis=1)
        global_results["pval"][g_ids, 1] = ttest_ind(
            local_results["test"],
            local_results["null"],
            axis=1,
            equal_var=False,
            alternative="greater",
        ).pvalue

# save results
global_results = xr.Dataset(
    data_vars={
        "accuracy": (
            ["eval_dataset", "condition"],
            global_results["accuracy"],
        ),
        "sd": (
            ["eval_dataset", "condition"],
            global_results["sd"],
        ),
        "null_diff": (
            ["eval_dataset", "condition"],
            global_results["null_diff"],
        ),
        "pval": (
            ["eval_dataset", "condition"],
            global_results["pval"],
        ),
    },
    coords={
        "eval_dataset": dataset_names,
        "condition": ["eng-cross", "within"]
    },
)
os.makedirs(f"results/{c.model_name}/", exist_ok=True)
global_results.to_dataframe().reset_index().to_csv(
    f"results/{c.model_name}/languages.csv", index=False
)

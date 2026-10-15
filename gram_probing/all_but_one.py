import os
import argparse
import torch
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm
from scipy.stats import ttest_ind
from src.sampling import leave_out_simple
from src.utils import Config, get_datasets
from src.mm import MMProbe, score_probes_batch

# parse arguments, config
parser = argparse.ArgumentParser()
parser.add_argument(
    "-r", "--runs", type=int, default=5, help="number of runs, per test/null cond"
)
parser.add_argument("-s", "--scc_id", type=int, default=None)
args = parser.parse_args()
c = Config(scc_id=args.scc_id)

# get all datasets
dataset_names = get_datasets(subset="blamp")
blimp_info = pd.read_csv("stim/meta/blimp_info.csv")
scamp_info = pd.read_csv("stim/meta/scamp_info.csv")
blamp_info = pd.concat([blimp_info, scamp_info], axis=0)
map_pheno = {
    p: blamp_info[blamp_info.phenomenon == p].dataset_name.tolist()
    for p in blamp_info.phenomenon.unique()
}
map_pheno = {k: [d for d in v if d in dataset_names] for k, v in map_pheno.items()}

# container for probing results
global_results = {
    "accuracy": np.zeros((len(dataset_names), 3)),
    "sd": np.zeros((len(dataset_names), 3)),
    "pval": np.zeros((len(dataset_names), 3)),
    "null_diff": np.zeros((len(dataset_names), 3)),
}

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
# fit probe depending on phenomenon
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
            dataset_pool=dataset_names,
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
    global_results["accuracy"][g_ids] = local_results["test"].mean()
    global_results["sd"][g_ids] = local_results["test"].std()
    global_results["null_diff"][g_ids] = (
        local_results["test"] - local_results["null"]
    ).mean()
    global_results["pval"][g_ids] = ttest_ind(
        local_results["test"].flatten(),
        local_results["null"].flatten(),
        equal_var=False,
        alternative="greater",
    ).pvalue

# save results
global_results = xr.Dataset(
    data_vars={
        "accuracy": (
            ["eval_dataset"],
            global_results["accuracy"],
        ),
        "sd": (
            ["eval_dataset"],
            global_results["sd"],
        ),
        "null_diff": (
            ["eval_dataset"],
            global_results["null_diff"],
        ),
        "pval": (
            ["eval_dataset"],
            global_results["pval"],
        ),
    },
    coords={
        "eval_dataset": dataset_names,
    },
)
os.makedirs(f"results/{c.model_name}/", exist_ok=True)
global_results.to_dataframe().reset_index().to_csv(
    f"results/{c.model_name}/all_but_one.csv", index=False
)

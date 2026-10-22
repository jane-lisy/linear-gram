import os
import argparse
import torch
import numpy as np
import xarray as xr
import pandas as pd
from glob import glob
from tqdm import tqdm
from scipy.stats import ttest_ind
from src.sampling import generic_sample
from src.utils import Config, blimp
from src.mm import MMProbe, score_probes_batch

# parse arguments, config
parser = argparse.ArgumentParser()
parser.add_argument(
    "-r", "--runs", type=int, default=5, help="number of runs, per test/null cond"
)
parser.add_argument("-s", "--scc_id", type=int, default=None)
args = parser.parse_args()

model_names = {
    1: ("OLMo-7B-hf", 6),
    2: ("OLMo-2-1124-7B", 8),
    3: ("Llama-3.2-3B", 11),
    4: ("Llama-3.1-8B", 12),
    5: ("Qwen3-4B", 23),
}
model_name = model_names[args.scc_id][0]
c = Config(scc_id=model_names[args.scc_id][1])

# get all datasets
dataset_names = glob("stimj/*.csv")
dataset_names = [d.split("/")[-1].split(".")[0] for d in dataset_names] + blimp(subset="all")


# load datasets
def load_XY(dataset_name):
    X = np.load(f"sent_reps/{c.model_name}/{dataset_name}.npy")[:, 0, :]
    X = torch.Tensor(X).to(c.device)
    # zero-center reps
    X = X - X.mean(dim=0, keepdim=True)
    if dataset_name.startswith("j_"):
        Y = pd.read_csv(f"stimj/{dataset_name}.csv").gram.tolist()
    else:
        Y = pd.read_csv(f"stim/{dataset_name}.csv").gram.tolist()
    Y = torch.Tensor([1 if t == "good" else 0 for t in Y]).to(c.device)
    return X, Y


reps = dict()
for dataset_name in dataset_names:
    X, Y = load_XY(dataset_name)
    reps[dataset_name] = dict(X=X, Y=Y)
n_dims = reps[dataset_names[0]]["X"].shape[1]

# container for probing results (summary)
global_results = {
    "accuracy": np.zeros((len(dataset_names), len(dataset_names))),
    "sd": np.zeros((len(dataset_names), len(dataset_names))),
    "pval": np.zeros((len(dataset_names), len(dataset_names))),
    "null_diff": np.zeros((len(dataset_names), len(dataset_names))),
}

for f, fit_dataset_name in enumerate(tqdm(dataset_names)):
    # containers
    local_results = {
        "test": np.zeros((len(dataset_names), args.runs)),
        "null": np.zeros((len(dataset_names), args.runs)),
    }
    probes = {
        "test": [],
        "null": [],
    }
    id_results = {
        "test": np.zeros(args.runs),
        "null": np.zeros(args.runs),
    }
    # get n_sample for fitting
    n_samples = min(1600, int(len(reps[fit_dataset_name]["Y"]) * 0.8))
    for r in range(args.runs):
        # fit/eval split
        X_fit, X_eval, Y_fit, Y_eval = generic_sample(
            reps[fit_dataset_name]["X"],
            reps[fit_dataset_name]["Y"],
            num_samples=n_samples,
        )
        # fit probe
        mm_test = MMProbe(device=c.device)
        mm_test.fit(X_fit, Y_fit)
        mm_null = MMProbe(device=c.device)
        Y_fit = Y_fit[torch.randperm(len(Y_fit))]  # shuffle labels for null
        mm_null.fit(X_fit, Y_fit)
        # log probe
        probes["test"].append(mm_test)
        probes["null"].append(mm_null)
        # eval on held-out eval
        id_results["test"][r] = mm_test.score(X_eval, Y_eval)
    # evaluate on all datasets
    for e, eval_dataset_name in enumerate(dataset_names):
        X_eval = reps[eval_dataset_name]["X"]
        Y_eval = reps[eval_dataset_name]["Y"]
        local_results["test"][e, :] = score_probes_batch(probes["test"], X_eval, Y_eval)
        local_results["null"][e, :] = score_probes_batch(probes["null"], X_eval, Y_eval)
    # summarize results
    global_results["accuracy"][f, :] = local_results["test"].mean(axis=1)
    global_results["sd"][f, :] = local_results["test"].std(axis=1)
    global_results["pval"][f, :] = ttest_ind(
        local_results["test"],
        local_results["null"],
        axis=1,
        equal_var=False,
        alternative="greater",
    ).pvalue
    global_results["null_diff"][f, :] = local_results["test"].mean(
        axis=1
    ) - local_results["null"].mean(axis=1)

# save results as xarray dataset
ds = xr.Dataset(
    data_vars={
        "accuracy": (["fit_dataset", "eval_dataset"], global_results["accuracy"]),
        "sd": (["fit_dataset", "eval_dataset"], global_results["sd"]),
        "pval": (["fit_dataset", "eval_dataset"], global_results["pval"]),
        "null_diff": (["fit_dataset", "eval_dataset"], global_results["null_diff"]),
    },
    coords={
        "fit_dataset": dataset_names,
        "eval_dataset": dataset_names,
    },
)
os.makedirs(f"results/{c.model_name}/", exist_ok=True)
ds.to_netcdf(f"results/{c.model_name}/one_to_one_jwocky.nc")

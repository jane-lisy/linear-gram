import os
import argparse
import torch
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm
from itertools import product
from scipy.stats import ttest_ind
from src.sampling import generic_sample
from src.utils import Config, blimp
from src.centering import center_reps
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
dataset_names = blimp()


# load datasets
def load_XY(dataset_name):
    X = dict()
    sent_dat = pd.read_csv(f"token_info/{c.model_name}/{dataset_name}.csv")
    X_reps = np.load(f"sent_reps/{c.model_name}/{dataset_name}.npy")
    for region in range(3):
        X[region] = torch.Tensor(X_reps[:, region, :]).to(c.device)
        # zero-center reps
        X[region] = center_reps(X[region], sent_dat, position=region)
    Y = pd.read_csv(f"stim/{dataset_name}.csv").gram.tolist()
    Y = torch.Tensor([1 if t == "good" else 0 for t in Y]).to(c.device)
    return X, Y


reps = dict()
for dataset_name in dataset_names:
    X, Y = load_XY(dataset_name)
    reps[dataset_name] = dict(X=X, Y=Y)
n_dims = reps[dataset_names[0]]["X"][0].shape[1]

# container for probing results (summary)
global_results = {
    "accuracy": np.zeros((len(dataset_names), len(dataset_names), 3)),
    "sd": np.zeros((len(dataset_names), len(dataset_names), 3)),
    "pval": np.zeros((len(dataset_names), len(dataset_names), 3)),
    "null_diff": np.zeros((len(dataset_names), len(dataset_names), 3)),
}

for (f, fit_dataset_name), region in tqdm(product(enumerate(dataset_names), range(3))):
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
            reps[fit_dataset_name]["X"][region],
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
        X_eval = reps[eval_dataset_name]["X"][region]
        Y_eval = reps[eval_dataset_name]["Y"]
        local_results["test"][e, :] = score_probes_batch(probes["test"], X_eval, Y_eval)
        local_results["null"][e, :] = score_probes_batch(probes["null"], X_eval, Y_eval)
    # summarize results
    global_results["accuracy"][f, :, region] = local_results["test"].mean(axis=1)
    global_results["sd"][f, :, region] = local_results["test"].std(axis=1)
    global_results["pval"][f, :, region] = ttest_ind(
        local_results["test"],
        local_results["null"],
        axis=1,
        equal_var=False,
        alternative="greater",
    ).pvalue
    global_results["null_diff"][f, :, region] = local_results["test"].mean(
        axis=1
    ) - local_results["null"].mean(axis=1)

# save results as xarray dataset
ds = xr.Dataset(
    data_vars={
        "accuracy": (
            ["fit_dataset", "eval_dataset", "region"],
            global_results["accuracy"],
        ),
        "sd": (["fit_dataset", "eval_dataset", "region"], global_results["sd"]),
        "pval": (["fit_dataset", "eval_dataset", "region"], global_results["pval"]),
        "null_diff": (
            ["fit_dataset", "eval_dataset", "region"],
            global_results["null_diff"],
        ),
    },
    coords={
        "fit_dataset": dataset_names,
        "eval_dataset": dataset_names,
        "region": [0, 1, 2],
    },
)
os.makedirs(f"results/{c.model_name}/", exist_ok=True)
ds.to_netcdf(f"results/{c.model_name}/blimp_region.nc")

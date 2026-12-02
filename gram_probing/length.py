import os
import argparse
import torch
import xarray as xr
import pandas as pd
import numpy as np
from tqdm import tqdm
from itertools import product
from scipy.stats import ttest_ind
from src.utils import Config, region_datasets
from src.centering import center_reps
from src.sampling import leave_out_simple_filter, get_threshold
from src.mm import MMProbe, score_probes_batch

# parse arguments, config
parser = argparse.ArgumentParser()
parser.add_argument("-s", "--scc_id", type=int, default=None)
parser.add_argument(
    "-r", "--runs", type=int, default=5, help="number of runs, per test/null cond"
)
args = parser.parse_args()
c = Config(scc_id=args.scc_id)


# set up conditions
conds = ["counter", "favour"]

# set up pheno map
blimp_info = pd.read_csv("stim/meta/blimp_info.csv")
scamp_info = pd.read_csv("stim/meta/scamp_info.csv")
blamp_info = pd.concat([blimp_info, scamp_info], axis=0)
map_pheno_all = {
    p: blamp_info[blamp_info.phenomenon == p].dataset_name.tolist()
    for p in blamp_info.phenomenon.unique()
}

# general result dataframe
dat_all = pd.DataFrame()

for region in [0, 1]:
    # define datasets for region (0 has blamp, 1 has blimp only)
    dataset_names = region_datasets(region)
    map_pheno = {
        k: [d for d in v if d in dataset_names] for k, v in map_pheno_all.items()
    }
    # container for probing results
    global_results = {
        "accuracy": np.zeros((len(dataset_names), 2)),
        "sd": np.zeros((len(dataset_names), 2)),
        "pval": np.zeros((len(dataset_names), 2)),
        "null_diff": np.zeros((len(dataset_names), 2)),
    }
    # load reps and labels
    reps = dict()
    for d in dataset_names:
        sent_dat = pd.read_csv(f"token_info/{c.model_name}/{d}.csv")
        reps[d] = dict()
        X_reps = np.load(f"sent_reps/{c.model_name}/{d}.npy")[:, region, :]
        X_reps = torch.Tensor(X_reps).to(c.device)
        reps[d]["X"] = center_reps(X_reps, sent_dat, position=region)
        reps[d]["Y"] = pd.read_csv(f"stim/{d}.csv").gram.tolist()
        reps[d]["Y"] = torch.Tensor([1 if t == "good" else 0 for t in reps[d]["Y"]]).to(
            c.device
        )
        # compute length of sentence and add to reps
        reps[d]["P"] = torch.Tensor(pd.read_csv(f"stim/{d}.csv").sentence.str.len()).to(
            c.device
        )
    # get relevant quantiles for filtering reps
    q20, q80 = get_threshold(reps, "P", min_q=0.2, max_q=0.8)
    q0, q100 = get_threshold(reps, "P", min_q=0.0, max_q=1.0)
    # fit probe depending on phenomenon
    for (pheno, pheno_datasets), (c_id, condition) in tqdm(
        product(map_pheno.items(), enumerate(conds)), total=len(map_pheno) * len(conds)
    ):
        # containers
        probes = {"test": [], "null": []}
        local_results = {
            "test": np.zeros((len(pheno_datasets), args.runs)),
            "null": np.zeros((len(pheno_datasets), args.runs)),
        }
        # set grama and ungram range depending on condition
        if condition == "counter":
            gram_range = (q0, q20)
            ungram_range = (q80, q100)
        else:
            gram_range = (q80, q100)
            ungram_range = (q0, q20)
        # for each pheno, sample from all other datasets and fit probe
        for run in range(args.runs):
            X_fit, Y_fit = leave_out_simple_filter(
                reps,
                banned_datasets=pheno_datasets,
                dataset_pool=dataset_names,
                gram_range=gram_range,
                ungram_range=ungram_range,
                num_samples=1600,
            )
            # fit test and null probes, append
            mm_test = MMProbe(device=c.device)
            mm_test.fit(X_fit, Y_fit)
            probes["test"].append(mm_test)
            mm_null = MMProbe(device=c.device)
            Y_fit = Y_fit[torch.randperm(len(Y_fit))]  # shuffle labels for null
            mm_null.fit(X_fit, Y_fit)
            probes["null"].append(mm_null)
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
        global_results["accuracy"][g_ids, c_id] = local_results["test"].mean(axis=1)
        global_results["sd"][g_ids, c_id] = local_results["test"].std(axis=1)
        global_results["null_diff"][g_ids, c_id] = (
            local_results["test"] - local_results["null"]
        ).mean(axis=1)
        global_results["pval"][g_ids, c_id] = ttest_ind(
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
            "condition": conds,
        },
    )
    dat_region = global_results.to_dataframe().reset_index()
    dat_region["region"] = region
    dat_all = pd.concat([dat_all, dat_region], axis=0)


os.makedirs(f"results/{c.model_name}/", exist_ok=True)
dat_all.to_csv(f"results/{c.model_name}/length.csv", index=False)

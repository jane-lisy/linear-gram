import numpy as np
import pandas as pd
from glob import glob
from functools import partial
from scipy.stats import ttest_ind, false_discovery_control
from src.utils import blimp

ttest_ind = partial(ttest_ind, equal_var=False, alternative="greater")

p_fnames = glob("exp1/.tmp/*/preds.npy")

dat = []

for p_fname in p_fnames:
    p = np.load(p_fname)[:, :, 0, :]
    # threshold accuracy
    item_mean_ps = p.mean(axis=-1)  # (n_items, n_datasets)
    # compute whether items on even rows have < 0.5 mean p, and items on odd rows have > 0.5 mean p
    item_mean_ps[::2, :] = item_mean_ps[::2, :] < 0.5
    item_mean_ps[1::2, :] = item_mean_ps[1::2, :] > 0.5
    # compress
    item_mean_ps = item_mean_ps.mean(axis=0)  # (n_datasets,)

    # blimp datasets are always in bad, good, bad, good
    p_bad = p[::2, :, :]
    p_good = p[1::2, :, :]
    # container
    item_mp_scores = p_good.mean(axis=-1) > p_bad.mean(axis=-1)  # (n_items, n_datasets)
    item_mp_scores = item_mp_scores.mean(axis=0)  # (n_datasets,)

    # reload to compute dataset success
    p = np.load(p_fname)
    p[::2, :, :, :] = p[::2, :, :, :] < 0.5
    p[1::2, :, :, :] = p[1::2, :, :, :] > 0.5
    p_datatset = p.mean(axis=0)  # (n_datasets, 2, n_runs)
    p_test, p_null = p_datatset[:, 0, :], p_datatset[:, 1, :]
    sig = [ttest_ind(p_test[i], p_null[i]).pvalue for i in range(p_test.shape[0])]
    # adjust pvalues for multiple comparisons
    sig = false_discovery_control(sig, method="bh") < 0.05
    success = [
        sig[i] and p_test[i].mean() > p_null[i].mean() + 0.05
        for i in range(p_test.shape[0])
    ]

    # summarize results
    model_dat = pd.DataFrame(
        {
            "model": p_fname.split("/")[2],
            "dataset_name": blimp(subset="all"),
            "acc_score": item_mean_ps,
            "mp_score": item_mp_scores,
            "success": success,
        }
    )
    dat.append(model_dat)

dat = pd.concat(dat, axis=0)

# merge with probability
prob_dat = pd.read_csv("aux/results/p.csv")
dat = dat.merge(prob_dat, on=["model", "dataset_name"], how="left")
# rename columns
dat = dat.rename(columns={"score": "p_score", "mean_diff": "p_diff_null"})

dat.to_csv("exp1/results/summary.csv", index=False)

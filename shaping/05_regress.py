import pandas as pd
from glob import glob
from scipy.stats import ttest_ind

fnames = glob("results/*/regress.csv")

dat = pd.DataFrame()
for fname in fnames:
    df = pd.read_csv(fname)
    df["model"] = fname.split("/")[1]
    dat = pd.concat([dat, df], axis=0)

dat_summary = pd.DataFrame()
dat_null = dat.loc[dat.condition.isna()]
dat = dat.loc[dat.condition != "null"]

for (model, condition, dataset_name), group in dat.groupby(
    ["model", "condition", "dataset_name"]
):
    print(f"Processing {model} {condition} {dataset_name}")
    mean_accuracy = group["score"].mean()
    # get success (ttest against null, with 0.05 threshold)
    null_group = dat_null.loc[
        (dat_null.model == model) & (dat_null.dataset_name == dataset_name)
    ]
    pval = ttest_ind(
        group.score.tolist(),
        null_group.score.tolist(),
        alternative="greater",
        equal_var=False,
    ).pvalue
    success = (pval < 0.05) & (mean_accuracy > null_group["score"].mean() + 0.05)
    # append to summary
    dat_summary = pd.concat(
        [
            dat_summary,
            pd.DataFrame(
                {
                    "model": [model],
                    "condition": [condition],
                    "dataset_name": [dataset_name],
                    "accuracy": [mean_accuracy],
                    "success": [success],
                }
            ),
        ],
        axis=0,
    )

dat_summary.to_csv("summary/regress.csv", index=False)

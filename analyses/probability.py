import pandas as pd

dat = pd.read_csv("summary/probability.csv")

dat = dat.loc[dat.region == 0]

dat = dat[["model", "eval_dataset", "condition", "accuracy"]]
dat = dat.pivot_table(
    index=["model", "eval_dataset"], columns="condition", values="accuracy"
)
# print correlation per model
print(dat.groupby("model").apply(lambda x: x.corr().iloc[0, 1]))

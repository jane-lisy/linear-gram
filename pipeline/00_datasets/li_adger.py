import pandas as pd

lia_folder = "../extern/LI-adger"
dat = pd.read_csv(f"{lia_folder}/li_adger.csv")

# only keep gram = bad/good
dat = dat[dat.gram.isin(["bad", "good"])]
print(f"Loaded {len(dat)} rows from LI-Adger dataset")

# export
dat.to_csv(f"stim/li_adger.csv", index=False)

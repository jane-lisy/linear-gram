import os
import argparse
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.utils import Config, blimp
from src.centering import center_reps
from src.sampling import generic_sample

# parse arguments, config
parser = argparse.ArgumentParser()
parser.add_argument("-s", "--scc_id", type=int, default=None)
parser.add_argument(
    "-r", "--runs", type=int, default=5, help="number of runs, per test/null cond"
)
args = parser.parse_args()
c = Config()

# fit on all of li_adger
## container
thetas = torch.zeros((args.runs, 2, c.model_data["hidden_size"])).to(c.device)

## load data and representations
fit_reps = np.load(f"sent_reps/{c.model_name}/li_adger.npy")[:, 0, :]
fit_dat = pd.read_csv(f"token_info/{c.model_name}/li_adger.csv")
fit_sents = pd.read_csv(f"stim/li_adger.csv")
fit_dat = pd.concat([fit_dat, fit_sents], axis=1)
fit_reps = torch.Tensor(center_reps(fit_reps, fit_dat, 0)).to(c.device)
fit_gram = torch.Tensor([1 if t == "good" else 0 for t in fit_dat.gram]).to(c.device)


## fit
# compute inverse
def get_cov(X, Y):
    X_pos = X[Y == 1] - X[Y == 1].mean(dim=0)
    X_neg = X[Y == 0] - X[Y == 0].mean(dim=0)
    X_neut = torch.cat([X_pos, X_neg], dim=0)
    return (X_neut.T @ X_neut) / X_neut.shape[0]


cov_inv = torch.linalg.pinv(get_cov(fit_reps, fit_gram), hermitian=True, rcond=1e-3).to(
    c.device
)

for i in range(args.runs):
    X, Y = generic_sample(fit_reps, fit_gram, num_samples=4000, return_test=False)
    # test theta
    thetas[i, 0, :] = X[Y == 1].mean(dim=0) - X[Y == 0].mean(dim=0)
    # null theta
    Y_null = Y[torch.randperm(Y.shape[0])]
    thetas[i, 1, :] = X[Y_null == 1].mean(dim=0) - X[Y_null == 0].mean(dim=0)


# normalize thetas
thetas = torch.einsum("rcd, dD -> rcD", thetas, cov_inv)

# load blimp data and representations
blimp_names = blimp(subset="all")
eval_X = torch.zeros((2000, len(blimp_names), c.model_data["hidden_size"])).to(c.device)

for b_i, dataset_name in enumerate(tqdm(blimp_names)):
    dat = pd.read_csv(f"token_info/{c.model_name}/{dataset_name}.csv")
    sents = pd.read_csv(f"stim/{dataset_name}.csv")
    dat = pd.concat([dat, sents], axis=1)
    reps = np.load(f"sent_reps/{c.model_name}/{dataset_name}.npy")[:, 0, :]
    reps = torch.Tensor(center_reps(reps, dat, 0)).to(c.device)
    eval_X[:, b_i] = reps

# evaluate
# dot product between each theta and each eval_X
preds = torch.einsum("rcd, nbd -> rcnb", thetas, eval_X).permute(2, 3, 1, 0)
# elementwise sigmoid
preds = torch.sigmoid(preds)

# output
os.makedirs(f"exp1/.tmp/{c.model_name}", exist_ok=True)
np.save(f"exp1/.tmp/{c.model_name}/preds.npy", preds.detach().cpu().numpy())

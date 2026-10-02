import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils import blimp, model_names
from src.centering import center_reps

models = model_names()

# iterate through regions
for region in [0, 1, 2]:
    # load representations, center, only keep grammatical sentences
    dataset_names = blimp()
    # container
    sim = np.zeros((len(dataset_names), len(dataset_names), len(models)))
    for m_i, model_name in enumerate(models):
        reps = {}
        for dataset_name in tqdm(dataset_names):
            dat = pd.read_csv(f"token_info/{model_name}/{dataset_name}.csv")
            sents = pd.read_csv(f"stim/{dataset_name}.csv")
            dat = pd.concat([dat, sents], axis=1)
            r = np.load(f"sent_reps/{model_name}/{dataset_name}.npy")[:, region, :]
            r = center_reps(r, dat, region)
            reps[dataset_name] = r[
                dat.gram == "good"
            ]  # filter to grammatical sentences

        # compute pairwise cosine similarity between datasets
        for i, dataset_name1 in enumerate(dataset_names):
            for j, dataset_name2 in enumerate(dataset_names):
                if i <= j:
                    # randomly sample 10 sentences from each dataset, compute cosine similarity, and average
                    idx1 = np.random.choice(reps[dataset_name1].shape[0], size=10, replace=False)
                    idx2 = np.random.choice(reps[dataset_name2].shape[0], size=10, replace=False)
                    r1 = reps[dataset_name1][idx1] # shape (10, d)
                    r2 = reps[dataset_name2][idx2] # shape (10, d)
                    # compute cosine similarity between each item of r1 and r2
                    cos_sim = np.dot(r1, r2.T) / (np.linalg.norm(r1, axis=1, keepdims=True) * np.linalg.norm(r2, axis=1, keepdims=True).T)
                    # fix NaNs (if any vector is zero, cosine similarity will be NaN)
                    cos_sim = np.nan_to_num(cos_sim)
                    sim[i, j, m_i] = np.mean(cos_sim)
                    sim[j, i, m_i] = sim[i, j, m_i]  # symmetric
    # save similarity matrix as npy
    np.save(f"aux/results/{region}_sim.npy", sim)

import torch
import numpy as np
import pandas as pd
from typing import Dict, Tuple
from sklearn.model_selection import train_test_split

blimp_info = pd.read_csv("stim/meta/blimp_info.csv")
scamp_info = pd.read_csv("stim/meta/scamp_info.csv")
dataset_info = pd.concat([blimp_info, scamp_info], axis=0).reset_index(drop=True)


def generic_sample(X, Y, num_samples=1600, baseline=False, return_test=True):
    train_id, test_id = train_test_split(np.arange(len(Y)), train_size=num_samples)
    # doing this bc torch tensors on cuda are not supported by train_test_split
    X_train, X_test = X[train_id], X[test_id]
    Y_train, Y_test = Y[train_id], Y[test_id]
    if baseline:
        Y_train = torch.randperm(Y_train.size(0))
    if return_test:
        return X_train, X_test, Y_train, Y_test
    else:
        return X_train, Y_train


def same_phenomenon(dataset_name: str) -> list:
    if dataset_name not in dataset_info.dataset_name.tolist():
        return [dataset_name]
    phenomenon = dataset_info[
        dataset_info.dataset_name == dataset_name
    ].phenomenon.values[0]
    return dataset_info[(dataset_info.phenomenon == phenomenon)].dataset_name.tolist()


def leave_out_simple(
    reps: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    banned_datasets: list[str] | str,
    dataset_pool: list[str],
    no_mp=False,
    baseline=False,
    num_samples=1600,
    extra_dim="",
) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(banned_datasets, str):
        banned_datasets = [banned_datasets]
    sample_dataset_names = [d for d in dataset_pool if d not in banned_datasets]
    # sample num_samples from sample_dataset_names and tally counts per dataset
    sample_pool = torch.cat(
        [
            torch.tensor([i] * len(reps[d]["Y"]))
            for i, d in enumerate(sample_dataset_names)
        ]
    )
    dataset_id_sampled = np.random.choice(sample_pool, size=num_samples, replace=False)
    dataset_names_sampled = {
        d: list(dataset_id_sampled).count(i) for i, d in enumerate(sample_dataset_names)
    }
    # for each dataset, sample the required number of examples
    X_list = []
    Y_list = []
    D_list = []
    for d in dataset_names_sampled.keys():
        n_samples_d = dataset_names_sampled[d]
        sample_idx = np.random.choice(
            reps[d]["Y"].shape[0], size=n_samples_d, replace=False
        )
        if no_mp:
            sample_pair_idx = np.random.choice(
                reps[d]["Y"].shape[0] // 2, size=n_samples_d, replace=False
            )
            sample_idx = [np.random.choice([2 * i, 2 * i + 1]) for i in sample_pair_idx]
        X_list.append(reps[d]["X"][sample_idx])
        Y_list.append(reps[d]["Y"][sample_idx])
        if extra_dim:
            D_list.append(reps[d][extra_dim][sample_idx])
    X = torch.cat(X_list, dim=0)
    Y = torch.cat(Y_list, dim=0)
    if extra_dim:
        D = torch.cat(D_list, dim=0)
    if baseline:
        Y = torch.randperm(Y.size(0))
    if extra_dim:
        return X, Y, D
    return X, Y


def get_threshold(reps, dim, min_q=0.0, max_q=1.0):
    V = torch.cat([reps[d][dim] for d in reps.keys()], dim=0)
    sorted_V, _ = torch.sort(V)
    q_low = int(len(sorted_V) * min_q)
    q_high = int(len(sorted_V) * max_q)
    if q_high == len(sorted_V):
        q_high = len(sorted_V) - 1
    return sorted_V[q_low].item(), sorted_V[q_high].item()


def id_filter(Y, dim, gram_range, ungram_range):
    gram_indices = torch.where(
        (Y == 1) & (dim >= gram_range[0]) & (dim <= gram_range[1])
    )[0]
    ungram_indices = torch.where(
        (Y == 0) & (dim >= ungram_range[0]) & (dim <= ungram_range[1])
    )[0]
    # print(torch.cat([gram_indices, ungram_indices]).shape)
    return torch.cat([gram_indices, ungram_indices])


def rep_filter(reps, dim, gram_range, ungram_range):
    filtered_reps = {}
    for d in reps.keys():
        indices = id_filter(reps[d]["Y"], reps[d][dim], gram_range, ungram_range)
        if len(indices) == 0:
            continue
        filtered_reps[d] = {
            "X": reps[d]["X"][indices],
            "Y": reps[d]["Y"][indices],
            dim: reps[d][dim][indices],
        }
    return filtered_reps


def stack_reps(reps, banned_datasets, incl_V=False):
    if isinstance(banned_datasets, str):
        banned_datasets = [banned_datasets]
    sample_dataset_names = [d for d in reps.keys() if d not in banned_datasets]
    X = torch.cat([reps[d]["X"] for d in sample_dataset_names], dim=0)
    Y = torch.cat([reps[d]["Y"] for d in sample_dataset_names], dim=0)
    if incl_V:
        V = torch.cat([reps[d]["V"] for d in sample_dataset_names], dim=0)
        return X, Y, V
    return X, Y


def subset_by_quantile(X, Y, V, label=None, min_q=0.0, max_q=1.0, return_V=False):
    selected_indices = quantile_id(Y, V, label=label, min_q=min_q, max_q=max_q)
    if return_V:
        return X[selected_indices], Y[selected_indices], V[selected_indices]
    return X[selected_indices], Y[selected_indices]


def quantile_id(Y, V, label=None, min_q=0.0, max_q=1.0):
    if label is not None:
        indices = torch.where(Y == label)[0]
    else:
        indices = torch.arange(len(Y))
    indices = indices[torch.argsort(V[indices])]
    q_low = int(len(indices) * min_q)
    q_high = int(len(indices) * max_q)
    return indices[q_low:q_high]

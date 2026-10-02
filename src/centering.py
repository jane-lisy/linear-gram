import pandas as pd
import numpy as np
from typing import List


def get_center_groups(dat: pd.DataFrame, position: int, extended=False) -> List[str]:
    tokens = dat["tokens"].tolist()
    tokens = [t.strip("").split() for t in tokens]
    if position == 0:
        # sentence final token
        return [t[-1] for t in tokens]
    elif position == 1:
        # critical region, index start[i]-end[i]
        start_id = dat["prefix_end"].astype(int).tolist()
        end_id = dat["crit_end"].astype(int).tolist()
        return [
            "".join(t[start:end]) for t, start, end in zip(tokens, start_id, end_id)
        ]
    if extended and position >= 2:
        return [t[-1 * position] for t in tokens]
    elif position == 2:
        # token immediately before critical region
        start_id = dat["prefix_end"].astype(int).tolist()
        return [t[start - 1] for t, start in zip(tokens, start_id)]
    else:
        raise ValueError(f"Invalid position: {position}")
    # elif position == 3:
    # token immediately after critical region
    # end_id = dat["crit_end"].astype(int).tolist()
    # return [t[end] for t, end in zip(tokens, end_id)]
    # elif position == 4:
    # token immediately before sentence final token
    # end_id = dat["crit_end"].astype(int).tolist()
    # return [t[end - 1] for t, end in zip(tokens, end_id)]


def center_reps(
    reps: np.ndarray, dat: pd.DataFrame, position: int, extended=False
) -> np.ndarray:
    center_groups = get_center_groups(dat, position, extended=extended)
    center_cats = set(center_groups)
    for cat in center_cats:
        ids = [i for i, group in enumerate(center_groups) if group == cat]
        if len(ids) > 0:
            mean_rep = reps[ids].mean(axis=0)
            reps[ids] -= mean_rep
    return reps

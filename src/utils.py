import os
import torch
import pandas as pd
import numpy as np
from glob import glob


def read_token(fname="manual/hf.token"):
    try:
        with open(fname, "r") as f:
            token = f.read().strip()
    except FileNotFoundError:
        print(
            f"Token file {fname} not found. Please create it and add your Hugging Face token."
        )
        token = None
    return token


class Config:
    def __init__(
        self,
        token=read_token(),
        local=None,
        scc_id=None,
        lang="en",
        cache_dir="../linear-gram/hf_cache",
    ):
        assert (
            token is not None
        ), "HF token must be provided, please set it in manual/hf.token or pass it as an argument"
        self.local = local
        if scc_id is not None:
            self.scc_id = scc_id - 1
        self.lang = lang
        self.cache_dir = cache_dir
        if self.local:
            self.device = "cpu"
        else:
            self.device = "cuda"
        # HF token
        self.token = token
        # model name and info
        self.model_name, self.model_data = model_info(lang="en", id=self.scc_id)


def get_datasets(subset="en"):
    if subset == "en":
        return all_datasets(lang="en")
    elif subset == "x":
        return all_datasets(lang="x")
    elif subset == "j":
        return all_datasets(lang="j")
    elif subset == "blimp":
        return blimp()
    elif subset == "scamp":
        return scamp()
    elif subset == "blamp":
        return blimp("all") + scamp()
    elif subset == "gram":
        return blimp("all") + scamp() + ["li_adger", "dentella"]
    elif subset == "nongram":
        return nongram()
    elif subset == "jabberwocky":
        return ["jabberwocky"]
    elif os.path.exists(f"stim/meta/{subset}.csv"):
        return pd.read_csv(f"stim/meta/{subset}.csv").dataset_name.tolist()
    elif os.path.exists(f"stimx/meta/{subset}.csv"):
        return pd.read_csv(f"stimx/meta/{subset}.csv").dataset_name.tolist()
    else:
        raise ValueError(f"Unknown subset: {subset}")


def mapper(x, name_to_num=True):
    if name_to_num:
        return {x[i]: i for i in range(len(x))}
    else:
        return {i: x[i] for i in range(len(x))}


def region_datasets(region: int = 0):
    if region == 0:
        return get_datasets("blamp")
    if region in [1, 2]:
        return get_datasets("blimp")


def blimp(subset=None):
    with open("stim/meta/1pfx.txt", "r") as f:
        dataset_names = [line.strip() for line in f.readlines()]

    with open("stim/meta/2pfx.txt", "r") as f:
        dataset_names += [line.strip() for line in f.readlines()]

    if subset == "all":
        with open("stim/meta/none.txt", "r") as f:
            dataset_names += [line.strip() for line in f.readlines()]
    return dataset_names


def scamp(plausibility=None):
    dat = pd.read_csv("stim/meta/scamp_info.csv")
    if plausibility is not None:
        plaus = "plausible" if plausibility else "implausible"
        dat = dat[dat.subset == plaus]
    return dat.dataset_name.tolist()


def nongram():
    dataset_names = pd.read_csv("stim/meta/other.csv").dataset_name.tolist()
    return dataset_names


def all_datasets(lang="en"):
    filenames = glob("stim/*.csv")
    if lang == "x":
        filenames = glob("stimx/*.csv")
    if lang == "j":
        filenames = glob("stimj/*.csv")
    dataset_names = [os.path.basename(f).replace(".csv", "") for f in filenames]
    return dataset_names


def get_x_benchmarks():
    bnames = glob("stimx/meta/*.csv")
    bnames = [os.path.basename(f).replace(".csv", "") for f in bnames]
    return bnames


def model_dictionary(lang="en"):
    # return dictionary of models and related info
    if lang == "en":
        models = pd.read_csv("manual/models.csv")
    elif lang == "zh":
        models = pd.read_csv("manual/models_zh.csv")
    model_dict = dict()
    for _, row in models.iterrows():
        model_dict[row["model"]] = {
            "full_name": row["model_full"],
            "family": row["family"],
            "params": row["params"],
            "log10params": row["log10params"],
            "layers": row["layers"],
            "hidden_size": row["hidden_size"],
        }
    return model_dict


def model_names(lang="en"):
    return list(model_dictionary(lang).keys())


def model_info(lang="en", name=None, id=None):
    assert (name is None) != (id is None), "Provide either name or id"
    model_dict = model_dictionary(lang)
    if name is not None:
        return model_dict[name]
    else:
        model_name = list(model_dict.keys())[id]
        return model_name, model_dict[model_name]


def correction(ds, alpha: float = 0.05, improvement: float = None):
    p_values = ds["pval"].values.flatten()
    sorted_indices = p_values.argsort()
    m = len(p_values)
    significant = np.zeros(m, dtype=bool)  # container for significance
    for rank, index in enumerate(sorted_indices):
        threshold = alpha / (m - rank)
        if p_values[index] < threshold:
            significant[index] = True
    # reshape back to original
    significant = significant.reshape(ds["pval"].shape)
    if improvement != None:
        null_diff = ds["null_diff"].values > improvement
        return significant & null_diff  # measure of success
    return significant  # significance only

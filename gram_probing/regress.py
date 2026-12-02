import os
import argparse
import torch
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm
from scipy.stats import ttest_ind
from src.sampling import leave_out_simple
from src.utils import Config, get_datasets
from src.mm import MMProbe, score_probes_batch

# parse arguments, config
parser = argparse.ArgumentParser()
parser.add_argument("-r", "--runs", type=int, default=5)
parser.add_argument("-s", "--scc_id", type=int, default=None)
args = parser.parse_args()
c = Config(scc_id=args.scc_id)

# set up pheno map
blimp_info = pd.read_csv("stim/meta/blimp_info.csv")
scamp_info = pd.read_csv("stim/meta/scamp_info.csv")
blamp_info = pd.concat([blimp_info, scamp_info], axis=0)
map_pheno = {
    p: blamp_info[blamp_info.phenomenon == p].dataset_name.tolist()
    for p in blamp_info.phenomenon.unique()
}

# general result dataframe
dat_all = pd.DataFrame()

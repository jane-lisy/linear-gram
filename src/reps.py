import torch
import numpy as np
from transformers import AutoModel, AutoTokenizer
from typing import List, Tuple


# Utility/collapsing functions
def model_hidden_size(model) -> int:
    try:
        hidden_size = model.config.hidden_size
    except:
        hidden_size = model.config.text_config.hidden_size
    return hidden_size


def model_final_layer(model) -> int:
    try:
        num_layers = model.config.num_hidden_layers
    except:
        num_layers = model.config.text_config.num_hidden_layers
    return num_layers - 1


def model_all_layers(model) -> List[int]:
    try:
        num_layers = model.config.num_hidden_layers
    except:
        num_layers = model.config.text_config.num_hidden_layers
    return list(range(num_layers))


# Representation extraction functions
def final_on_final(
    sents: List[str],
    lengths: List[int],
    tokenizer: AutoTokenizer,
    model: AutoModel,
    batch_size: int = 25,
) -> np.ndarray:
    # set up container
    device = next(model.parameters()).device
    reps = np.zeros((len(sents), model_hidden_size(model)), dtype=np.float32)
    for i in range(0, len(sents), batch_size):
        batch_sents = sents[i : i + batch_size]
        # create a 1-D numpy array of final token positions for each example in the batch
        batch_indices = np.array(
            [l - 1 for l in lengths[i : i + batch_size]], dtype=np.int64
        )
        # tokenize, pad on the right
        enc = tokenizer(batch_sents, padding=True, truncation=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        # get model outputs
        outputs = (
            model(**enc).last_hidden_state.detach().cpu().float().numpy()
        )  # (B, max(T), H)
        # select the per-example final token embeddings using numpy advanced indexing
        batch_range = np.arange(len(batch_sents), dtype=np.int64)
        reps[i : i + batch_size] = outputs[batch_range, batch_indices, :]
    # return as (N, 1, H) array for consistency
    return np.expand_dims(reps, axis=1)


def regional_on_final(
    sents: List[str],
    lengths: List[int],
    prefix_ids: List[int],
    target_ids: List[int],
    tokenizer: AutoTokenizer,
    model: AutoModel,
    batch_size: int = 25,
) -> np.ndarray:
    # set up container
    device = next(model.parameters()).device
    reps = np.zeros((len(sents), 3, model_hidden_size(model)))
    # process in batches
    for i in range(0, len(sents), batch_size):
        batch_sents = sents[i : i + batch_size]
        # create a 1-D numpy array of critical positions for each example in the batch
        batch_final = np.array(
            [l - 1 for l in lengths[i : i + batch_size]], dtype=np.int64
        )  # -1 for final token
        batch_precrit = np.array(
            [prefix_ids[j] - 1 for j in range(i, min(i + batch_size, len(sents)))],
            dtype=np.int64,
        )  # -1 for final token
        batch_crit_start = np.array(
            [prefix_ids[j] for j in range(i, min(i + batch_size, len(sents)))],
            dtype=np.int64,
        )
        batch_crit_end = np.array(
            [target_ids[j] for j in range(i, min(i + batch_size, len(sents)))],
            dtype=np.int64,
        )
        # tokenize, pad on the right
        enc = tokenizer(batch_sents, padding=True, truncation=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        # get model outputs
        outputs = (
            model(**enc).last_hidden_state.detach().cpu().float().numpy()
        )  # (B, max(T), H)
        batch_range = np.arange(len(batch_sents), dtype=np.int64)
        # final token embeddings
        reps[i : i + batch_size, 0, :] = outputs[batch_range, batch_final, :]
        # pre-critical token embeddings
        reps[i : i + batch_size, 2, :] = outputs[batch_range, batch_precrit, :]
        # critical region embeddings (mean-pooled)
        for j in range(len(batch_sents)):
            crit_start = batch_crit_start[j]
            crit_end = batch_crit_end[j]
            crit_region = outputs[j, crit_start:crit_end, :]  # (region_length, H)
            reps[i + j, 1, :] = crit_region.mean(axis=0)
    return reps


def final_on_layers(
    sents: List[str],
    lengths: List[int],
    tokenizer: AutoTokenizer,
    model: AutoModel,
    batch_size: int = 25,
) -> np.ndarray:
    # set up container
    device = next(model.parameters()).device
    reps = [np.zeros(
        (len(sents), model_hidden_size(model)),
        dtype=np.float32) for _ in range(model_final_layer(model) + 1)
    ]
    for i in range(0, len(sents), batch_size):
        batch_sents = sents[i : i + batch_size]
        # create a 1-D numpy array of final token positions for each example in the batch
        batch_indices = np.array(
            [l - 1 for l in lengths[i : i + batch_size]], dtype=np.int64
        )
        # tokenize, pad on the right
        enc = tokenizer(batch_sents, padding=True, truncation=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        # get model outputs
        outputs = [s.detach().cpu().float().numpy() for s in model(**enc).hidden_states]  # list of (B, max(T), H)
        # select the per-example final token embeddings using numpy advanced indexing
        batch_range = np.arange(len(batch_sents), dtype=np.int64)
        for l in range(len(model_all_layers(model))):
            reps[l][i : i + batch_size] = outputs[l][batch_range, batch_indices, :]
    return reps

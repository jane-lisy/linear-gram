# huggingface model entry points/IO
# and idiosyncrasies with certain models
import os
from transformers import AutoTokenizer, AutoModel


def load_model(model_name, config, fast=True):
    cache_dir = config.cache_dir
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
        cache_dir=cache_dir,
        device_map="auto",
        token=config.token,
    )

    model = AutoModel.from_pretrained(
        model_name,
        output_hidden_states=(not fast),
        output_attentions=False,
        cache_dir=cache_dir,
        device_map="auto",
        token=config.token,
    )

    tokenizer, model = add_pad_token(tokenizer, model)

    return tokenizer, model


def add_pad_token(tokenizer, model=None):
    # add pad token if does not exist
    if tokenizer.pad_token is None:
        print("Adding pad token...")
        tokenizer.add_special_tokens({"additional_special_tokens": ["<|pad|>"]})
        tokenizer.pad_token = "<|pad|>"
        if model is not None:
            model.resize_token_embeddings(len(tokenizer))
    return tokenizer, model


def scc_select(model_dict):
    scc_id = int(os.getenv("SGE_TASK_ID")) - 1
    model_name = list(model_dict.keys())[scc_id]
    return model_name, model_dict[model_name]


def models_filter_size(model_dict, min_log10params=7.0, max_log10params=8.0):
    filtered_models = dict()
    for model_name, info in model_dict.items():
        if (
            info["log10params"] <= max_log10params
            and info["log10params"] >= min_log10params
        ):
            filtered_models[model_name] = info
    return filtered_models


def models_filter_family(model_dict, family):
    filtered_models = dict()
    for model_name, info in model_dict.items():
        if info["family"] == family:
            filtered_models[model_name] = info
    return filtered_models

import pandas as pd


def crit_ids(enc, sent_id, prefix, word):
    char_id_start = len(prefix) - 1
    char_id_end = len(prefix) + len(word)
    return (
        enc.char_to_token(sent_id, char_id_start) + 1,
        enc.char_to_token(sent_id, char_id_end) + 1,
    )


def sent_info(model_name, dataset_name, lang="en"):
    if lang.startswith("j"):
        base_dataset_name = dataset_name.strip("j_")
        dat = pd.read_csv(f"token_info/{model_name}/{base_dataset_name}.csv")
    else:
        dat = pd.read_csv(f"token_info/{model_name}/{dataset_name}.csv")
    if lang == "x":
        sents = pd.read_csv(f"stimx/{dataset_name}.csv")
    elif lang == "j":
        sents = pd.read_csv(f"stimj/{dataset_name}.csv")
    else:
        sents = pd.read_csv(f"stim/{dataset_name}.csv")
    if "sentence" in sents.columns:
        sents = sents.sentence.tolist()
    elif "sent" in sents.columns:
        sents = sents.sent.tolist()
    elif "statement" in sents.columns:
        sents = sents.statement.tolist()
    else:
        raise ValueError("No sentence column found in stim file.")
    lengths = dat.n_tokens.tolist()
    if "prefix_end" in dat.columns and "crit_end" in dat.columns:
        prefix_ids = dat.prefix_end.tolist()
        target_ids = dat.crit_end.tolist()
    else:
        prefix_ids = None
        target_ids = None
    return sents, lengths, prefix_ids, target_ids

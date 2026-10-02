import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def prepare_text(
    batch: list[str], tokenizer: AutoTokenizer
) -> tuple[list[str], list[int]]:
    encoded = tokenizer(batch, padding=True, return_tensors="pt")
    ids = [
        [i for i, am in zip(instance, attention_mask) if am != 0]
        for instance, attention_mask in zip(
            encoded["input_ids"].tolist(), encoded["attention_mask"].tolist()
        )
    ]
    ids = [id[1:] for id in ids]  # first token doesn't count for prob
    return encoded, ids


def get_logits(
    batch: list[str] | tuple, tokenizer: AutoTokenizer, model: AutoModelForCausalLM
):
    if type(batch) is tuple:
        encoded, ids = batch
    else:
        encoded, ids = prepare_text(batch, tokenizer)
    # put on device
    encoded = {k: v.to(model.device) for k, v in encoded.items()}
    with torch.no_grad():
        logits = model(**encoded).logits.detach()
    return logits.split([1] * len(batch)), ids


def seq_score(batch: list[str], tokenizer: AutoTokenizer, model: AutoModelForCausalLM):
    if type(batch) is tuple:
        logits, ids = batch
    else:
        logits, ids = get_logits(batch, tokenizer, model)
    scores = []
    for logit, id in zip(logits, ids):
        length = len(id)
        logit = logit.squeeze(0)
        logprob_dist = logit - logit.logsumexp(1).unsqueeze(1)
        logprob_dist = logprob_dist[torch.arange(0, length),]
        scores.append(logprob_dist[torch.arange(length), id])
    # make scores into log2 (from log10), get item
    denom = torch.log(torch.tensor(2.0))
    scores = [(score / denom).sum().item() for score in scores]
    return scores

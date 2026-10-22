import re
import random
import spacy
from lemminflect import getInflection

_nlp = None
C_list = list("bcdfgklmnprstwz")
V_list = list("aeiou")
C_clusters = {
    1: C_list,
    2: [
        "bl",
        "br",
        "cl",
        "cr",
        "dr",
        "fl",
        "fr",
        "gl",
        "gr",
        "pl",
        "pr",
        "sl",
        "sm",
        "sn",
        "sp",
        "st",
        "sw",
    ],
    3: ["str", "spl", "spr", "scr", "shr", "squ", "thr"],
}
V_clusters = {
    1: V_list,
    2: [
        # "ai",
        #        "au",
        #        "ea",
        "ee",
        #        "ei",
        #        "eu",
        #        "ia",
        #        "ie",
        "io",
        "oa",
        "oe",
        "oi",
        "oo",
        "ou",
    ],
    3: ["eau", "iou"],
}
final_C = {
    1: ["b", "d", "g", "p", "t", "k"],
    2: ["ck", "nd", "ng", "nt", "rd", "rk", "rm"],
    3: ["nch", "rth", "rsh", "rsk", "rsm", "rmp"],
}

POS_content = {"NOUN", "VERB"}  # , "PROPN"}  # , "ADJ", "ADV"}


def get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def map_cv(word):
    # map a word to its C/V pattern
    pattern = []
    for char in word:
        if char.lower() in C_list:
            pattern.append("C")
        elif char.lower() in V_list:
            pattern.append("V")
        else:
            pattern.append(char)
    return "".join(pattern)


def segment(word):
    # segment a CV string into list of consecutive Cs and Vs
    # if cluster size is greater than 3, split clusters into half, e.g. "CCCCC" -> "CC" + "CCC"
    pattern = map_cv(word)
    segments = []
    current_segment = pattern[0]
    for char in pattern[1:]:
        if char == current_segment[-1] and len(current_segment) < 3:
            current_segment += char
        else:
            segments.append(current_segment)
            current_segment = char
    segments.append(current_segment)
    return segments


def map_cluster(cluster, final=False):
    if "C" in cluster:
        if final:
            return random.choice(final_C[len(cluster)])
        return random.choice(C_clusters[len(cluster)])
    else:
        return random.choice(V_clusters[len(cluster)])

    # def generate_lemma(old_lemma, lemma_bank=dict()):
    # generate a new lemma with:
    # 1. the same length as the old one
    # 2. matches the C/V pattern
    if old_lemma in lemma_bank:
        return lemma_bank[old_lemma], lemma_bank
    segments = segment(old_lemma)
    new_segments = [map_cluster(cluster) for cluster in segments]
    new_segments[-1] = map_cluster(segments[-1], final=True)
    new_lemma = "".join(new_segments)
    lemma_bank[old_lemma] = new_lemma
    return new_lemma, lemma_bank


def generate_lemma(old_lemma, lemma_bank=dict()):
    if old_lemma in lemma_bank:
        return lemma_bank[old_lemma], lemma_bank
    # make C(CC)VCVC(C) pattern
    C1 = random.choice(C_clusters[1] + C_clusters[2] + C_clusters[3])
    V1 = random.choice(V_list)
    C2 = random.choice(C_clusters[1])
    V2 = random.choice(V_list)
    C3 = random.choice(final_C[1] + final_C[2] + final_C[3])
    new_lemma = C1 + V1 + C2 + V2 + C3
    lemma_bank[old_lemma] = new_lemma
    return new_lemma, lemma_bank


def match_shape(word, template):
    if len(word) > len(template):
        template = template + "".join(["x"] * (len(word) - len(template)))
    if len(word) < len(template):
        template = template[: len(word)]
    w = []
    for w_char, t_char in zip(word, template):
        if t_char == "X":
            w.append(w_char.upper())
        elif t_char == "x":
            w.append(w_char.lower())
        else:
            w.append(t_char)
    return "".join(w)


def retrieve_sent(sentence, func=get_nlp()):
    doc = func(sentence)
    tokens = []
    for token in doc:
        tokens.append((token.text, token.lemma_, token.pos_, token.tag_, token.shape_))
    return tokens


def replace_word(lemma, tag, lemma_bank=dict()):
    new_lemma, lemma_bank = generate_lemma(lemma, lemma_bank)
    infl = getInflection(new_lemma, tag)
    if len(infl) > 0:
        return infl[0], lemma_bank
    else:
        return None, lemma_bank


def replace_content_words(tokens, lemma_bank=dict()):
    new_tokens = []
    for text, lemma, pos, tag, shape in tokens:
        if pos in POS_content:
            new_word, lemma_bank = replace_word(lemma, tag, lemma_bank)
            if new_word is None:
                new_tokens.append(text)
                continue
            new_word = match_shape(new_word, shape)
            new_tokens.append(new_word)
        else:
            new_tokens.append(text)
    return " ".join(new_tokens), lemma_bank


def clean_punct(sentence):
    # collapse space around punctuation
    sentence = re.sub(r"\s*([.,!?;:])\s*", r"\1", sentence)
    # collapse word n't into {word}n't
    sentence = re.sub(r"\s*n't\b", "n't", sentence)
    # collapse 's into {word}'s
    sentence = re.sub(r"\s*'s\b", "'s", sentence)
    return sentence


def generate_jabberwocky(sentence, lemma_bank=dict()):
    tokens = retrieve_sent(sentence, get_nlp())
    new_sentence, lemma_bank = replace_content_words(tokens, lemma_bank)
    if new_sentence is None or new_sentence == "":
        print(sentence)
    return new_sentence, lemma_bank

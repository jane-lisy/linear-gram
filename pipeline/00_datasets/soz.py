import pandas as pd

soz_path = "../extern/shades-of-zero/data/stimuli/stimuli_with_syntax.csv"
max_sents = 2000
compare_values = [
    "probable",
    "improbable",
    "impossible",
    "inconceivable",
]

N_items = {
    "The man": "his",
    "A man": "his",
    "The woman": "her",
    "A woman": "her",
    "This student": "his",
    # "A student": "his",
}
Adv_items = {"", "carefully", "recklessly"}

# make set: The man, The man carefully, The man recklessly, The woman, The woman carefully, The woman recklessly, ...
NP_items = {f"{n} {a}".strip(): N_items[n] for n in N_items.keys() for a in Adv_items}


def make_sents(prefix, suffix):
    frame = f"{prefix} {suffix}."
    sents = []
    for N, P in NP_items.items():
        sents.append(
            (frame.replace("[NP]", N).replace("[POSS]", P), N, P, prefix, suffix)
        )
    return sents


dat = pd.read_csv(soz_path)
soz_meta = []

for good_c in compare_values:
    good_sents = [
        sent
        for p, s in zip(dat.sentence_prefix, dat[good_c])
        for sent in make_sents(p, s)
    ]
    good_df = pd.DataFrame(
        good_sents, columns=["sentence", "NP", "POSS", "prefix", "suffix"]
    )
    good_df["gram"] = "good"
    good_df["contrast"] = good_c
    for bad_c in compare_values[compare_values.index(good_c) + 1 :]:
        bad_sents = [
            sent
            for p, s in zip(dat.sentence_prefix, dat[bad_c])
            for sent in make_sents(p, s)
        ]
        bad_df = pd.DataFrame(
            bad_sents, columns=["sentence", "NP", "POSS", "prefix", "suffix"]
        )
        bad_df["gram"] = "bad"
        bad_df["contrast"] = bad_c
        # Combine good and bad DataFrames
        df = pd.concat([good_df, bad_df], ignore_index=True)
        # if too many sentences, sample
        if len(df) > max_sents:
            df = df.sample(max_sents, random_state=42).reset_index(drop=True)
            print(len(df), "sentences after sampling")
        # save to stim
        df.to_csv(f"stim/{good_c}_vs_{bad_c}.csv", index=False)
        # add to meta
        soz_meta.append((f"{good_c}_vs_{bad_c}", len(df)))

soz_meta = pd.DataFrame(soz_meta, columns=["dataset_name", "num_sentences"])
soz_meta["benchmark"] = "soz"

# save metadata
all_meta = pd.read_csv(f"stim/meta/other.csv")
# Merge with other metadata, overwrite previous benchmark = soz
all_meta = all_meta.loc[all_meta.benchmark != "soz"]
merged_meta = pd.concat([all_meta, soz_meta], ignore_index=True)
merged_meta.to_csv(f"stim/meta/other.csv", index=False)

import pandas as pd

dentella_path = "../extern/response-to-DGL/stimuli/stimuli_mp_matched.csv"

dat = pd.read_csv(dentella_path)
dat["pairId"] = dat.index
dat.drop(columns=["test_item", "original_condition"], inplace=True)

# pivot long
dat = dat.melt(
    id_vars=["pairId", "phenomenon"],
    value_vars=["sentence_grammatical", "sentence_ungrammatical"],
    var_name="gram",
    value_name="sentence",
)
dat["gram"] = dat["gram"].apply(
    lambda x: "good" if x == "sentence_grammatical" else "bad"
)
dat["sentence"] = dat["sentence"] + "."

# order by pairId and add itemId
dat = dat.sort_values(by="pairId").reset_index(drop=True)
dat["itemId"] = dat.index

dat.to_csv("stim/dentella.csv", index=False)

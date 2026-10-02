# measuring surface similarity between datasets: KL divergence in length distribution, % of shared words
import pandas as pd
from tqdm import tqdm
from scipy.stats import entropy
from src.utils import get_datasets

dataset_names = get_datasets("gram")

# note: these analyses are only done on the grammatical sentences
# compute length distribution for each dataset
length_dists = {}
for dataset_name in tqdm(dataset_names):
    dat = pd.read_csv(f"stim/{dataset_name}.csv")
    dat = dat.loc[dat.gram == "good"]  # filter to grammatical sentences
    lengths = dat.sentence.apply(lambda x: len(x.split()))
    length_dists[dataset_name] = lengths.value_counts().sort_index()
print(length_dists[dataset_names[0]])
# align length distributions by filling in missing lengths with 0
max_length = max(dist.index.max() for dist in length_dists.values())
for dataset_name, dist in length_dists.items():
    dist = dist.reindex(
        range(max_length + 1), fill_value=0.1
    )  # add 1 to avoid zero counts for KL divergence
    # normalize to get probability distribution
    dist = dist / dist.sum()
    length_dists[dataset_name] = dist.values

# compute KL divergence between each pair of datasets
kl_divs = pd.DataFrame(index=dataset_names, columns=dataset_names)
for i, dataset_name1 in enumerate(dataset_names):
    for j, dataset_name2 in enumerate(dataset_names):
        if i < j:
            kl_div = entropy(length_dists[dataset_name1], length_dists[dataset_name2])
            kl_divs.loc[dataset_name1, dataset_name2] = kl_div
            kl_divs.loc[dataset_name2, dataset_name1] = kl_div
        elif i == j:
            kl_divs.loc[dataset_name1, dataset_name2] = 0.0
print("KL divergence between length distributions:")
print(kl_divs)

# save KL divergences as csv
kl_divs.to_csv("aux/results/length_KL.csv")

# compute % of shared words between each pair of datasets
shared_words = pd.DataFrame(index=dataset_names, columns=dataset_names)
for i, dataset_name1 in enumerate(tqdm(dataset_names)):
    dat1 = pd.read_csv(f"stim/{dataset_name1}.csv")
    dat1 = dat1.loc[dat1.gram == "good"]  # filter to grammatical sentences
    words1 = set(" ".join(dat1.sentence).split())
    for j, dataset_name2 in enumerate(dataset_names):
        if i < j:
            dat2 = pd.read_csv(f"stim/{dataset_name2}.csv")
            dat2 = dat2.loc[dat2.gram == "good"]  # filter to grammatical sentences
            words2 = set(" ".join(dat2.sentence).split())
            shared = len(words1.intersection(words2)) / len(words1.union(words2))
            shared_words.loc[dataset_name1, dataset_name2] = shared
            shared_words.loc[dataset_name2, dataset_name1] = shared
        elif i == j:
            shared_words.loc[dataset_name1, dataset_name2] = 1.0
print("Shared word percentages:")
print(shared_words)
# save shared word percentages as csv
shared_words.to_csv("aux/results/p_shared.csv")

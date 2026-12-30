import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("data/ecommerce_data.csv")

# True population proportions
print("Population device split:")
print(df["device"].value_counts(normalize=True).round(3))

# Simple Random Sample (100 rows picked completely at random)
srs = df.sample(n=100, random_state=1)
print("\nSimple Random Sample (n=100):")
print(srs["device"].value_counts(normalize=True).round(3))

# Stratified Sample (100 rows keeping EXACT group ratios!)
strat = df.groupby("device", group_keys=False).sample(frac=0.05, random_state=1)
print("\nStratified Sample (5% from each device):")
print(strat["device"].value_counts(normalize=True).round(3))

# Systematic Sample: pick every 20th visitor (2000 / 20 = 100 rows)
sys_sample = df.iloc[::20]
print("\nSystematic Sample (every 20th row, n =", len(sys_sample), "):")
print(sys_sample["device"].value_counts(normalize=True).round(3))

# Cluster Sample: treat 'region' as clusters, pick 1 whole region randomly
chosen_cluster = df["region"].drop_duplicates().sample(n=1, random_state=1).iloc[0]
cluster_sample = df[df["region"] == chosen_cluster]
print("\nCluster Sample (entire", chosen_cluster, "region, n =", len(cluster_sample), "):")
print(cluster_sample["device"].value_counts(normalize=True).round(3))

# Raw population: heavily RIGHT-skewed time spent on site
population = df["time_spent_min"]

# Take 1,000 random samples of size n=40 and store each sample's MEAN
np.random.seed(42)
sample_means = [population.sample(n=40, replace=True).mean() for _ in range(1000)]

print("\nCLT Check:")
print("Population mean:", round(population.mean(), 2))
print("Mean of sample means:", round(np.mean(sample_means), 2))
print("SD (individual spread):", round(population.std(ddof=1), 2))
print("SE (spread of means):  ", round(np.std(sample_means, ddof=1), 2))

# Side-by-side plot: Skewed Population -> Normal Sample Means!
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(population, bins=30, color="salmon")
axes[0].set_title("Raw Data (Heavily Right-Skewed)")
axes[1].hist(sample_means, bins=30, color="steelblue")
axes[1].set_title("1,000 Sample Means (n=40) -> Bell Curve!")

plt.tight_layout()
plt.savefig("charts/03_clt.png", dpi=150)
print("Chart saved to charts/03_clt.png")
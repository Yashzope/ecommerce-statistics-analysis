import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/ecommerce_data.csv")
buyers = df[df["converted"] == 1]["order_value"]

print("Mean order value:  ", round(buyers.mean(), 2))
print("Median order value:", round(buyers.median(), 2))
print("Mode device:       ", df["device"].mode()[0])

data_range = buyers.max() - buyers.min()
variance = buyers.var(ddof=1)
std_dev = buyers.std(ddof=1)

print("\nRange:             ", round(data_range, 2))
print("Variance:          ", round(variance, 2))
print("Standard Deviation:", round(std_dev, 2))

Q1 = buyers.quantile(0.25)
Q3 = buyers.quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers = buyers[(buyers < lower_bound) | (buyers > upper_bound)]

print("\nQ1:", round(Q1, 2), "| Q3:", round(Q3, 2), "| IQR:", round(IQR, 2))
print("Lower bound:", round(lower_bound, 2), "| Upper bound:", round(upper_bound, 2))
print("Outliers found:", len(outliers))

print("\nSkewness:", round(buyers.skew(), 2))
print("Kurtosis:", round(buyers.kurt(), 2))

z_scores = (buyers - buyers.mean()) / buyers.std(ddof=1)
z_outliers = buyers[z_scores.abs() > 3]
print("Z-score outliers (|z| > 3):", len(z_outliers))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.histplot(buyers, bins=30, kde=True, ax=axes[0])
axes[0].set_title("Order Value Distribution (Histogram)")

sns.boxplot(x=buyers, ax=axes[1])
axes[1].set_title("Order Value Spread & Outliers (Boxplot)")

plt.tight_layout()
plt.savefig("charts/01_descriptive_stats.png", dpi=150)
print("\nChart saved to charts/01_descriptive_stats.png")
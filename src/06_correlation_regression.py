import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

df = pd.read_csv("data/ecommerce_data.csv")
buyers = df[df["converted"] == 1][["time_spent_min", "pages_viewed", "order_value"]]

# Covariance (unscaled - hard to judge strength!)
print("Covariance matrix:")
print(buyers.cov().round(2))

# Pearson Correlation (linear, sensitive to outliers)
print("\nPearson Correlation:")
print(buyers.corr(method="pearson").round(3))

# Spearman Correlation (rank-based, robust to outliers!)
print("\nSpearman Correlation:")
print(buyers.corr(method="spearman").round(3))

# Save Correlation Heatmap for GitHub README
plt.figure(figsize=(6, 4))
sns.heatmap(buyers.corr(method="pearson"), annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation Heatmap (Buyers)")
plt.tight_layout()
plt.savefig("charts/05_correlation_heatmap.png", dpi=150)
print("\nChart saved to charts/05_correlation_heatmap.png")

# Multiple Linear Regression: predict order_value from time_spent_min & pages_viewed
X = sm.add_constant(buyers[["time_spent_min", "pages_viewed"]])
y = buyers["order_value"]
model = sm.OLS(y, X).fit()

print("\n--- Linear Regression Summary ---")
print("Intercept (b0):", round(model.params["const"], 2))
print("Slope time_spent_min (b1):", round(model.params["time_spent_min"], 2))
print("Slope pages_viewed (b2):  ", round(model.params["pages_viewed"], 2))
print("R-squared:         ", round(model.rsquared, 4))
print("Adjusted R-squared:", round(model.rsquared_adj, 4))

# Multicollinearity check using VIF
print("\n--- VIF (Multicollinearity Check) ---")
for i in range(1, X.shape[1]):
    vif = variance_inflation_factor(X.values, i)
    print(f"{X.columns[i]}: VIF = {vif:.2f}")

# Save Regression & Residual Plot (check Linearity & Homoscedasticity!)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.regplot(x="time_spent_min", y="order_value", data=buyers, ax=axes[0], scatter_kws={"alpha": 0.4})
axes[0].set_title("Regression Fit: Time Spent vs Order Value")

axes[1].scatter(model.fittedvalues, model.resid, alpha=0.4)
axes[1].axhline(0, color="red", linestyle="--")
axes[1].set_xlabel("Predicted Values")
axes[1].set_ylabel("Residuals (Errors)")
axes[1].set_title("Residuals vs Fitted (Check Homoscedasticity)")

plt.tight_layout()
plt.savefig("charts/06_regression.png", dpi=150)
print("\nChart saved to charts/06_regression.png")
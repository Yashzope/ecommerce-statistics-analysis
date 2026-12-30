import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.multicomp import pairwise_tukeyhsd

df = pd.read_csv("data/ecommerce_data.csv")
buyers = df[df["converted"] == 1]

# 1. Chi-Square Goodness of Fit: Are visitors equally split across 4 regions?
obs_regions = df["region"].value_counts()
exp_regions = [len(df) / 4] * 4
chi_gof, p_gof = stats.chisquare(f_obs=obs_regions, f_exp=exp_regions)
print("1. Chi-Square GoF (Regions equal?) -> p =", round(p_gof, 4))

# 2. One-Proportion Z-Test: Is overall conversion rate different from 10%?
z1, p1 = proportions_ztest(count=df["converted"].sum(), nobs=len(df), value=0.10)
print("2. One-Proportion Z-Test (vs 10%)  -> z =", round(z1, 3), "| p =", round(p1, 4))

# 3. Two-Proportion Z-Test: Does Group B conversion differ from Group A?
conv_a = df[df["group"] == "A"]["converted"]
conv_b = df[df["group"] == "B"]["converted"]
z2, p2 = proportions_ztest([conv_b.sum(), conv_a.sum()], [len(conv_b), len(conv_a)])
print("3. Two-Proportion Z-Test (B vs A)  -> z =", round(z2, 3), "| p =", round(p2, 4))

# 4. Two-Way ANOVA: order_value ~ device + group + interaction (device * group)
model = ols("order_value ~ C(device) * C(group)", data=buyers).fit()
print("\n4. Two-Way ANOVA (device, group, and interaction):")
print(sm.stats.anova_lm(model, typ=2).round(4))

# 5. Tukey HSD Post-Hoc: WHICH device pairs actually differ?
print("\n5. Tukey HSD Post-Hoc (Device pairs):")
print(pairwise_tukeyhsd(endog=buyers["order_value"], groups=buyers["device"], alpha=0.05))
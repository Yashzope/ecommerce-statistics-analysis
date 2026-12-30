import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

df = pd.read_csv("data/ecommerce_data.csv")

# Split buyers' order values into Group A (old site) and Group B (new site)
buyers_a = df[(df["group"] == "A") & (df["converted"] == 1)]["order_value"]
buyers_b = df[(df["group"] == "B") & (df["converted"] == 1)]["order_value"]

# Two-sample independent T-test (Welch's t-test: doesn't assume equal variances)
t_stat, p_val = stats.ttest_ind(buyers_b, buyers_a, equal_var=False)

print("Group A mean:", round(buyers_a.mean(), 2), "| Group B mean:", round(buyers_b.mean(), 2))
print("T-stat:", round(t_stat, 4), "| p-value:", round(p_val, 4))
print("Significant (p < 0.05)?", p_val < 0.05)

# 95% Confidence Interval for Group B's mean order value
ci_low, ci_high = stats.t.interval(
    0.95, df=len(buyers_b) - 1, loc=buyers_b.mean(), scale=stats.sem(buyers_b)
)
print("95% CI for Group B mean:", (round(ci_low, 2), round(ci_high, 2)))

# Sample Size Calculation for an A/B test:
# Want to detect conversion rising from 12% -> 18%
# with alpha = 0.05 (5% Type I error) and power = 0.80 (80% power)
effect_size = proportion_effectsize(0.18, 0.12)
power_calc = NormalIndPower()
needed_per_group = power_calc.solve_power(
    effect_size=effect_size, alpha=0.05, power=0.80, alternative="two-sided"
)
print("\nRequired sample size PER group:", round(needed_per_group))
print("Total users needed (A + B):     ", round(needed_per_group) * 2)
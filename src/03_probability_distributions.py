import pandas as pd
from scipy import stats

df = pd.read_csv("data/ecommerce_data.csv")

# P(A): Prior probability of event A (Desktop user)
p_desktop = (df["device"] == "Desktop").mean()

# P(B): Overall probability of event B (Converted / Bought)
p_converted = df["converted"].mean()

# P(B | A): Likelihood - probability of buying GIVEN Desktop
desktop_users = df[df["device"] == "Desktop"]
p_conv_given_desktop = desktop_users["converted"].mean()

# Bayes' Theorem: P(A | B) = P(B | A) * P(A) / P(B)
p_desktop_given_conv_bayes = (p_conv_given_desktop * p_desktop) / p_converted

# Direct check from data (should match exactly!)
buyers = df[df["converted"] == 1]
p_desktop_given_conv_direct = (buyers["device"] == "Desktop").mean()

print("P(Desktop):                 ", round(p_desktop, 4))
print("P(Converted | Desktop):     ", round(p_conv_given_desktop, 4))
print("P(Desktop | Converted) Bayes:", round(p_desktop_given_conv_bayes, 4))
print("P(Desktop | Converted) Check:", round(p_desktop_given_conv_direct, 4))

# Bernoulli: chance 1 single visitor buys (p = conversion rate)
p_buy = df["converted"].mean()
print("\nBernoulli -> P(1 visitor buys):", round(p_buy, 4))

# Binomial: out of 10 random visitors, probability EXACTLY 2 buy
p_2_of_10 = stats.binom.pmf(k=2, n=10, p=p_buy)
print("Binomial  -> P(2 out of 10 buy):", round(p_2_of_10, 4))

# Poisson: average visits per hour across the 24 hours of a day
visits_per_hour = df.groupby("visit_hour").size().mean()
p_80_visits = stats.poisson.pmf(k=80, mu=visits_per_hour)
print("Poisson   -> Avg visits/hr:", round(visits_per_hour, 2))
print("Poisson   -> P(exactly 80 visits in an hr):", round(p_80_visits, 4))

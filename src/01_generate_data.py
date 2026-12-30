import numpy as np 
import pandas as pd

np.random.seed(42)
n_users = 2000

user_id = [f"U{i:04d}" for i in range(1, n_users + 1)]
group = np.random.choice(["A", "B"], size=n_users, p=[0.5, 0.5])
device = np.random.choice(
    ["Mobile", "Desktop", "Tablet"],
    size=n_users,
    p=[0.60, 0.30, 0.10]
)
region = np.random.choice(["North", "South", "East", "West"], size=n_users)

visit_hour = np.random.randint(0, 24, size=n_users)
time_spent_min = np.round(np.random.exponential(scale=5.0, size=n_users) + 0.5, 2)
pages_viewed = np.clip(
    np.round(time_spent_min * 0.8 + np.random.normal(1.5, 1.0, size=n_users)).astype(int),
    1,
    30
)

base_prob = np.where(device == "Desktop", 0.18, np.where(device == "Tablet", 0.13, 0.11))
conv_prob = np.where(group == "B", base_prob + 0.06, base_prob)
converted = np.random.binomial(n=1, p=conv_prob)

device_bonus = np.where(device == "Desktop", 500, np.where(device == "Tablet", 200, 0))
group_bonus = np.where(group == "B", 180, 0)
raw_order_value = (
    500 + device_bonus + group_bonus
    + 110 * time_spent_min + 65 * pages_viewed
    + np.random.normal(0, 220, size=n_users)
)
order_value = np.where(converted == 1, np.clip(np.round(raw_order_value, 2), 199, None), 0.0)

buyer_indices = np.where(converted == 1)[0]
outlier_indices = np.random.choice(buyer_indices, size=5, replace=False)
order_value[outlier_indices] += np.random.uniform(7000, 12000, size=5).round(2)

df = pd.DataFrame({
    "user_id": user_id,
    "group": group,
    "device": device,
    "region": region,
    "visit_hour": visit_hour,
    "time_spent_min": time_spent_min,
    "pages_viewed": pages_viewed,
    "converted": converted,
    "order_value": order_value,
})

df.to_csv("data/ecommerce_data.csv", index=False)
print("Done! Shape:", df.shape)
print(df.head())
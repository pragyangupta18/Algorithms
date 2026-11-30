# title: Pandas Essentials
# family: Python for data
# level: Beginner
# summary: Load, clean, filter, group, merge and reshape tables: 80% of real data work.
# idea: A DataFrame is a labelled table. The core verbs are select (columns), filter (rows by condition), groupby-aggregate (split, apply, combine), merge (SQL-style join) and pivot (reshape). Cleaning means handling missing values, duplicates and wrong types before any model sees the data.
# pros: Expressive table operations | Handles missing data | Great plotting integration
# cons: Memory hungry on large data | Chained operations can be slow
# complexity: O(n) for most ops, O(n log n) for sort/merge
# tags: DataFrame, groupby, merge, missing values, pivot
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
n = 300
df = pd.DataFrame(
    {
        "city": rng.choice(["Delhi", "Mumbai", "Pune", "Chennai"], n),
        "product": rng.choice(["A", "B", "C"], n),
        "units": rng.integers(1, 20, n),
        "price": rng.normal(50, 12, n).round(2),
        "month": rng.integers(1, 13, n),
    }
)
# make the data dirty on purpose
df.loc[rng.choice(n, 25, replace=False), "price"] = np.nan
df = pd.concat([df, df.iloc[:5]], ignore_index=True)
print("shape:", df.shape, "| missing prices:", df.price.isna().sum(), "| duplicates:", df.duplicated().sum())

# clean
df = df.drop_duplicates()
df["price"] = df.groupby("product")["price"].transform(lambda s: s.fillna(s.median()))
df["revenue"] = df.units * df.price
print("after cleaning:", df.shape, "| missing:", int(df.price.isna().sum()))

# filter + groupby
big = df[(df.units > 10) & (df.city != "Pune")]
print("big orders outside Pune:", len(big))
by_city = df.groupby("city").agg(orders=("units", "size"), revenue=("revenue", "sum")).sort_values("revenue")
print(by_city.round(0))

# merge (join) with a lookup table
region = pd.DataFrame({"city": ["Delhi", "Mumbai", "Pune", "Chennai"], "region": ["North", "West", "West", "South"]})
df = df.merge(region, on="city", how="left")
print(df.groupby("region").revenue.sum().round(0).to_dict())

# pivot: product x month revenue table
pv = df.pivot_table(index="product", columns="month", values="revenue", aggfunc="sum").fillna(0)

fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
by_city.revenue.plot.barh(ax=ax[0], color="C0")
ax[0].set_title("groupby: revenue by city")
im = ax[1].imshow(pv.values, aspect="auto", cmap="YlGnBu")
ax[1].set(xticks=range(12), xticklabels=range(1, 13), yticks=range(3), yticklabels=pv.index, title="pivot_table: product x month")
plt.colorbar(im, ax=ax[1])
df.boxplot(column="price", by="product", ax=ax[2])
ax[2].set_title("price by product")
plt.suptitle("")
plt.show()

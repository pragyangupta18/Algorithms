# title: SQL Basics (SQLite)
# family: Data access
# level: Beginner
# summary: SELECT, WHERE, JOIN, GROUP BY and window functions on a real in-memory database.
# idea: SQL describes what rows you want, not how to loop over them. WHERE filters rows, GROUP BY collapses them into aggregates, JOIN combines tables on a key, and window functions (OVER) compute running or ranked values without collapsing rows. Every data role needs SQL because most data lives in databases.
# pros: Universal data language | Declarative: the engine optimises | Scales to huge tables
# cons: Awkward for complex logic | Dialects differ slightly
# complexity: Depends on indexes: O(log n) lookup with index, O(n) scan without
# tags: SQL, JOIN, GROUP BY, window function, SQLite
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(2)
con = sqlite3.connect(":memory:")
cur = con.cursor()
cur.executescript(
    """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, month INTEGER);
"""
)
countries = ["India", "USA", "Germany", "Japan"]
cur.executemany(
    "INSERT INTO customers VALUES (?,?,?)",
    [(i, f"cust{i}", countries[i % 4]) for i in range(1, 41)],
)
cur.executemany(
    "INSERT INTO orders VALUES (?,?,?,?)",
    [(i, int(rng.integers(1, 41)), float(rng.gamma(3, 40)), int(rng.integers(1, 13))) for i in range(1, 401)],
)


def q(sql):
    return pd.read_sql_query(sql, con)


print("-- WHERE + ORDER BY + LIMIT")
print(q("SELECT id, amount FROM orders WHERE amount > 200 ORDER BY amount DESC LIMIT 3").round(1))

print("-- JOIN + GROUP BY: revenue per country")
by_country = q(
    """SELECT c.country, COUNT(*) AS orders, ROUND(SUM(o.amount),0) AS revenue
       FROM orders o JOIN customers c ON c.id = o.customer_id
       GROUP BY c.country ORDER BY revenue DESC"""
)
print(by_country)

print("-- HAVING: customers with more than 12 orders")
print(q("SELECT customer_id, COUNT(*) n FROM orders GROUP BY customer_id HAVING n > 12 ORDER BY n DESC"))

print("-- window function: running total by month")
monthly = q(
    """SELECT month, SUM(amount) AS total,
              SUM(SUM(amount)) OVER (ORDER BY month) AS running_total
       FROM orders GROUP BY month"""
)
print(monthly.round(0).head(4))

print("-- top order per country using RANK()")
top = q(
    """SELECT country, amount FROM (
         SELECT c.country, o.amount,
                RANK() OVER (PARTITION BY c.country ORDER BY o.amount DESC) AS r
         FROM orders o JOIN customers c ON c.id = o.customer_id) WHERE r = 1"""
)
print(top.round(1))

fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
ax[0].bar(by_country.country, by_country.revenue, color="C0")
ax[0].set_title("GROUP BY country: revenue")
ax[1].bar(monthly.month, monthly.total, alpha=0.5, label="monthly total")
ax[1].plot(monthly.month, monthly.running_total, "C3o-", label="running total (window fn)")
ax[1].set_title("Window function: running total")
ax[1].legend()
plt.show()

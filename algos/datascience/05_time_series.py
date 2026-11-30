# title: Time Series: Decomposition, Holt-Winters & Autoregression
# family: Time series
# level: Intermediate
# summary: Split a series into trend + seasonality + noise, then forecast it.
# idea: Many series are trend + repeating seasonal pattern + residual. Moving averages estimate the trend; averaging by season gives the seasonal shape. Exponential smoothing weights recent data more (Holt-Winters adds trend and season). Autoregression predicts from lagged values; autocorrelation plots reveal the lags that matter.
# pros: Interpretable | Strong baselines | Cheap
# cons: Assumes patterns persist | Struggles with structural breaks
# tags: seasonality, trend, autocorrelation, forecasting
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
n = 144
t = np.arange(n)
season = 12
y = 50 + 0.35 * t + 8 * np.sin(2 * np.pi * t / season) + rng.normal(0, 2, n)
train, test = y[:120], y[120:]
trend = np.convolve(y, np.ones(season) / season, "same")
trend[:6] = trend[-6:] = np.nan
detr = y - trend
seas = np.array([np.nanmean(detr[i::season]) for i in range(season)])
resid = detr - np.tile(seas, n // season)

# Holt-Winters additive (hand-written): level, trend and one seasonal value per month
a, b, g = 0.3, 0.05, 0.3
lvl = train[:season].mean()
tr = (train[season : 2 * season].mean() - train[:season].mean()) / season
ss = list(train[:season] - lvl)
for i in range(season, len(train)):
    v, s_old = train[i], ss[i % season]
    new = a * (v - s_old) + (1 - a) * (lvl + tr)
    tr = b * (new - lvl) + (1 - b) * tr
    ss[i % season] = g * (v - new) + (1 - g) * s_old
    lvl = new
hw = [lvl + (h + 1) * tr + ss[(len(train) + h) % season] for h in range(len(test))]
# AR(3) fitted by least squares on lagged values
p = 3
Xs = np.array([[1] + list(y[i - p : i][::-1]) for i in range(p, 120)])
w = np.linalg.lstsq(Xs, y[p:120], rcond=None)[0]
mae = lambda f: np.abs(np.array(f) - test).mean()
naive = np.tile(train[-season:], 2)[: len(test)]
print(f"MAE  seasonal-naive {mae(naive):.2f} | Holt-Winters {mae(hw):.2f}")


def acf(x, k):
    x = x - x.mean()
    return [(x[: len(x) - i] * x[i:]).sum() / (x * x).sum() for i in range(k)]


fig, ax = plt.subplots(2, 3, figsize=(15, 6.4))
ax[0, 0].plot(y)
ax[0, 0].plot(trend, "r", lw=2)
ax[0, 0].set_title("Series and moving-average trend")
ax[0, 1].plot(seas, "o-")
ax[0, 1].set_title("Seasonal pattern (12 months)")
ax[0, 2].plot(resid)
ax[0, 2].set_title("Residual noise")
ax[1, 0].plot(t[:120], train, color="#9aa0a6")
ax[1, 0].plot(t[120:], test, label="actual")
ax[1, 0].plot(t[120:], hw, label="Holt-Winters")
ax[1, 0].plot(t[120:], naive, "--", label="seasonal naive")
ax[1, 0].legend()
ax[1, 0].set_title("Forecast of the last 24 points")
ax[1, 1].bar(range(30), acf(y - np.polyval(np.polyfit(t, y, 1), t), 30))
ax[1, 1].set_title("Autocorrelation (peak at lag 12)")
ax[1, 2].bar(range(1, 4), w[1:])
ax[1, 2].set_title("AR(3) coefficients")
plt.tight_layout()
plt.show()

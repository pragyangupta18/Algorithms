# title: Fuzzy Logic Controller
# family: Soft computing
# level: Intermediate
# summary: Reason with degrees of truth ("fairly hot") instead of true/false to control a system smoothly.
# idea: Fuzzy sets give every value a membership between 0 and 1 (28 °C is 0.4 "warm" and 0.14 "hot" at the same time). Rules like IF temperature is hot AND humidity is high THEN fan is fast fire to the degree their conditions hold (AND = min). The fired output sets are combined and defuzzified (centroid) into one crisp number. The result is a smooth, human-readable controller with no training data, used in washing machines, trains and cameras.
# pros: Encodes expert knowledge as plain rules | Smooth control surface | No model of the system needed
# cons: Rules and membership shapes are hand-tuned | Does not learn by itself
# tags: fuzzy logic, membership function, Mamdani, defuzzification, control
import numpy as np
import matplotlib.pyplot as plt

xs = np.linspace(0, 100, 501)


def tri(x, a, b, c):
    return np.maximum(np.minimum((x - a) / (b - a + 1e-9), (c - x) / (c - b + 1e-9)), 0)


# input memberships: temperature 0-40 C, humidity 0-100 %
temp_sets = {"cold": lambda t: tri(t, -1, 0, 18), "warm": lambda t: tri(t, 12, 22, 32), "hot": lambda t: tri(t, 26, 40, 41)}
hum_sets = {"dry": lambda h: tri(h, -1, 0, 50), "humid": lambda h: tri(h, 30, 100, 101)}
# output: fan speed 0-100
fan_sets = {"slow": lambda f: tri(f, -1, 0, 40), "medium": lambda f: tri(f, 20, 50, 80), "fast": lambda f: tri(f, 60, 100, 101)}
rules = [
    ("cold", "dry", "slow"), ("cold", "humid", "slow"),
    ("warm", "dry", "slow"), ("warm", "humid", "medium"),
    ("hot", "dry", "medium"), ("hot", "humid", "fast"),
]


def fan(t, h, detail=False):
    agg = np.zeros_like(xs)
    fired = []
    for tc, hc, out in rules:
        strength = min(float(temp_sets[tc](t)), float(hum_sets[hc](h)))  # AND = min
        fired.append((tc, hc, out, strength))
        agg = np.maximum(agg, np.minimum(strength, fan_sets[out](xs)))  # clip and combine (max)
    crisp = (agg * xs).sum() / agg.sum() if agg.sum() > 0 else 0.0  # centroid defuzzification
    return (crisp, agg, fired) if detail else crisp


crisp, agg, fired = fan(28, 80, True)
print("T=28C, humidity=80%:")
print("  memberships  temp:", {k: round(float(f(28)), 2) for k, f in temp_sets.items()}, " humidity:", {k: round(float(f(80)), 2) for k, f in hum_sets.items()})
for tc, hc, out, s in fired:
    if s > 0:
        print(f"  rule IF {tc} AND {hc} THEN {out}: fires at {s:.2f}")
print(f"  -> fan speed = {crisp:.1f}%")
for t, h in [(5, 20), (22, 50), (35, 90)]:
    print(f"T={t}C, H={h}% -> fan {fan(t, h):.1f}%")

T, Hh = np.meshgrid(np.linspace(0, 40, 41), np.linspace(0, 100, 41))
surface = np.vectorize(fan)(T, Hh)
print(f"control surface range: {surface.min():.1f}% to {surface.max():.1f}% fan speed")

fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
tt = np.linspace(0, 40, 300)
for k, f_ in temp_sets.items():
    ax[0, 0].plot(tt, f_(tt), label=k)
ax[0, 0].axvline(28, color="k", ls="--", lw=1)
ax[0, 0].set(title="Temperature memberships (28 °C marked)", xlabel="°C")
ax[0, 0].legend()
for k, f_ in fan_sets.items():
    ax[0, 1].plot(xs, f_(xs), lw=1, label=k)
ax[0, 1].fill_between(xs, agg, color="C3", alpha=0.4, label="combined output")
ax[0, 1].axvline(crisp, color="k", lw=2)
ax[0, 1].set(title=f"Defuzzified fan speed = {crisp:.0f}%", xlabel="fan %")
ax[0, 1].legend(fontsize=7)
im = ax[1, 0].contourf(T, Hh, surface, 20, cmap="viridis")
ax[1, 0].set(title="Control surface: fan speed", xlabel="temperature °C", ylabel="humidity %")
plt.colorbar(im, ax=ax[1, 0])
ax[1, 1].plot(np.linspace(0, 40, 80), [fan(t, 80) for t in np.linspace(0, 40, 80)], label="humidity 80%")
ax[1, 1].plot(np.linspace(0, 40, 80), [fan(t, 20) for t in np.linspace(0, 40, 80)], label="humidity 20%")
ax[1, 1].set(title="Smooth response (no hard thresholds)", xlabel="temperature °C", ylabel="fan %")
ax[1, 1].legend()
plt.tight_layout()
plt.show()

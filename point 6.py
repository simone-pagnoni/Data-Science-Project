# ======================================================================
# POINT 6 - FROM RISK SCORES TO AN OPERATIONAL PRIORITY RULE
# input : 4_output/predictions.csv   (point 4: one row per order, target and model)
#         model_table.csv            (point 3: price, promise, region, seller history)
# output: 6_output/
#           priority_list_test.csv   one row per test order: daily_rank, tier, action,
#                                    score_late / score_low (used to RANK, not real probabilities)
#           capacity_policies.csv    rules compared at different daily capacities
#           marginal_bands.csv       what each extra slice of capacity finds
#           scenarios.csv            "what if" benefits (NOT causal estimates)
#           model_vs_shortest_promise.csv  extra late orders found, with 95% interval
#           regions.csv              who gets checked: one national ranking vs regional ranking
#           tiers.csv                observed results of tiers A, B, C
#           01_... 03_...png         charts for the report
# ======================================================================
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save charts without opening windows
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "6_output"
OUT_DIR.mkdir(exist_ok=True)
SEED = 42
TEST_START = pd.Timestamp("2018-05-01")         # as in points 4 and 5
MODEL = "logistic regression"                   # operational model
CAPACITIES = [0.05, 0.10, 0.20, 0.30, 0.50]     # share of each day's orders that the team can handle
EFFECTIVENESS = [0.10, 0.25, 0.50]              # ASSUMED share of late deliveries that an action prevents

BLUE, ORANGE, GREY, GREEN = "#257de0", "#f47230", "#9c9c9c", "#2f9e6e"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "axes.axisbelow": True, "font.size": 9,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})

def save_fig(name):
    plt.tight_layout()
    plt.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close()

# ---------- 6.0 LOAD ----------
predictions = pd.read_csv(BASE_DIR / "4_output" / "predictions.csv")
data = pd.read_csv(BASE_DIR / "model_table.csv", parse_dates=["order_approved_at", "low_known_at"])

def test_scores(target, model):
    rows = predictions[(predictions["split"] == "test") & (predictions["target"] == target)
                       & (predictions["model"] == model)]
    return rows.set_index("order_id")["probability"]

# ALL orders approved in the test period, also those without outcome: at approval nobody knows it
orders = data[data["order_id"].isin(test_scores("late", MODEL).index)].sort_values("order_id").reset_index(drop=True)
orders["score_late"] = orders["order_id"].map(test_scores("late", MODEL))
orders["score_low"] = orders["order_id"].map(test_scores("low", MODEL))
orders["score_boosting"] = orders["order_id"].map(test_scores("late", "gradient boosting"))
assert orders[["score_late", "score_low", "score_boosting"]].notna().all().all()
orders["day"] = orders["order_approved_at"].dt.normalize()
labelled = orders["y_late"].notna()             # results can be measured only on these
n_late = orders["y_late"].sum()
print(f"test orders: {len(orders)} | with outcome: {labelled.sum()} | late: {int(n_late)}")

# ---------- 6.1 SELECTION RULE ----------
def select(score, capacity):
    """True for the riskiest orders OF EACH DAY: tomorrow's orders are not known today."""
    position = score.groupby(orders["day"]).rank(ascending=False, method="first")
    checks = (orders.groupby("day")["day"].transform("size") * capacity).round().clip(lower=1)
    return position <= checks

def results(flag):
    found = orders.loc[flag, "y_late"]
    return {"orders_checked": int(flag.sum()), "late_found": int(found.sum()),
            "recall": found.sum() / n_late, "precision": found.mean()}

POLICIES = {
    "shortest promise": -orders["promised_days"],
    "seller history": orders["seller_late_rate"],
    "gradient boosting": orders["score_boosting"],
    "logistic regression": orders["score_late"],
    "logistic x order value": orders["score_late"] * orders["total_price"],
}

# ---------- 6.2 CAPACITY ANALYSIS ----------
rows = []
for capacity in CAPACITIES:
    # random choice: its expected result is computed exactly, without drawing numbers
    share = select(orders["score_late"], capacity).groupby(orders["day"]).mean()
    expected = (orders.groupby("day")["y_late"].sum() * share).sum()
    rows.append({"capacity": capacity, "policy": "random", "late_found": expected, "recall": expected / n_late,
                 "orders_checked": int(select(orders["score_late"], capacity).sum())})
    for name, score in POLICIES.items():
        flag = select(score, capacity)
        rows.append({"capacity": capacity, "policy": name, **results(flag),
                     "late_value_found": (orders["total_price"] * orders["y_late"])[flag].sum()})
policies = pd.DataFrame(rows)
policies.to_csv(OUT_DIR / "capacity_policies.csv", index=False)
print("\n[capacity]\n", policies.round(3).to_string(index=False))

# ---------- 6.3 MARGINAL BANDS: is it worth enlarging the team? ----------
# An action on an order is worth it if  precision * effectiveness * V > C
# (V = cost of one late delivery, C = cost of one action), so C/V must be below precision * effectiveness.
# We use OBSERVED precision, not predicted probabilities, because these are not calibrated (point 5).
bands, previous = [], pd.Series(False, index=orders.index)
for capacity in CAPACITIES:
    flag = select(orders["score_late"], capacity)
    band = flag & ~previous
    precision = orders.loc[band, "y_late"].mean()
    bands.append({"up_to_capacity": capacity, "orders": int(band.sum()), "precision": precision,
                  **{f"max_C_over_V (e={e:.0%})": precision * e for e in EFFECTIVENESS}})
    previous = flag
bands = pd.DataFrame(bands)
bands.to_csv(OUT_DIR / "marginal_bands.csv", index=False)
print("\n[marginal bands]\n", bands.round(4).to_string(index=False))

# ---------- 6.4 SCENARIO ANALYSIS (not causal) ----------
# Difference in bad reviews between late and on-time orders, measured BEFORE the test period.
past = data[(data["order_approved_at"] < TEST_START) & (data["low_known_at"] < TEST_START)
            & data["y_late"].notna() & data["y_low"].notna()]
low_rate = past.groupby("y_late")["y_low"].mean()
gap = low_rate[1.0] - low_rate[0.0]
print(f"\nbad reviews before the test: on time {low_rate[0.0]:.1%} | late {low_rate[1.0]:.1%}")

# 95% interval: draw the test DAYS again (orders of the same day are similar)
rng = np.random.default_rng(SEED)
days = orders["day"].unique()
draws = rng.integers(0, len(days), size=(2000, len(days)))
scenarios = []
for capacity in CAPACITIES:
    flag = select(orders["score_late"], capacity)
    per_day = orders["y_late"].where(flag, 0).groupby(orders["day"]).sum().reindex(days).to_numpy()
    low_95, high_95 = np.percentile(per_day[draws].sum(axis=1), [2.5, 97.5])
    for e in EFFECTIVENESS:
        avoided = per_day.sum() * e
        scenarios.append({"capacity": capacity, "effectiveness": e, "orders_checked": int(flag.sum()),
                          "late_avoided": avoided, "low_95": low_95 * e, "high_95": high_95 * e,
                          "bad_reviews_avoided": avoided * gap, "actions_per_late_avoided": flag.sum() / avoided})
scenarios = pd.DataFrame(scenarios)
scenarios.to_csv(OUT_DIR / "scenarios.csv", index=False)
print("\n[scenarios]\n", scenarios.round(1).to_string(index=False))

# Is the model really better than the simplest rule? Same bootstrap on the days, on the DIFFERENCE.
differences = []
for capacity in CAPACITIES:
    gain = (orders["y_late"].where(select(orders["score_late"], capacity), 0)
            - orders["y_late"].where(select(-orders["promised_days"], capacity), 0))
    per_day = gain.groupby(orders["day"]).sum().reindex(days).to_numpy()
    low_95, high_95 = np.percentile(per_day[draws].sum(axis=1), [2.5, 97.5])
    differences.append({"capacity": capacity, "extra_late_found": per_day.sum(), "low_95": low_95, "high_95": high_95})
differences = pd.DataFrame(differences)
differences.to_csv(OUT_DIR / "model_vs_shortest_promise.csv", index=False)
print("\n[logistic regression - shortest promise]\n", differences.to_string(index=False))

# ---------- 6.5 REGIONS: one national ranking, or a ranking inside each region? ----------
# Regional version: each order gets its position inside (day, region), between 0 and 1,
# then the team takes the highest positions of the day. The total number of checks is the same.
group = orders.groupby(["day", "region"])["score_late"]
regional_score = (group.rank(method="first") - 0.5) / group.transform("size")
region_rows = []
for version, score in [("national ranking", orders["score_late"]), ("regional ranking", regional_score)]:
    flag = select(score, 0.10)
    for region, part in orders.groupby("region"):
        region_rows.append({"version": version, "region": region, "orders": len(part),
                            "share_checked": flag[part.index].mean(),
                            "recall": part.loc[flag[part.index], "y_late"].sum() / part["y_late"].sum()})
    region_rows.append({"version": version, "region": "ALL", "orders": len(orders),
                        "share_checked": flag.mean(), "recall": results(flag)["recall"]})
regions = pd.DataFrame(region_rows)
regions.to_csv(OUT_DIR / "regions.csv", index=False)
print("\n[regions, 10% capacity]\n", regions.round(3).to_string(index=False))

# ---------- 6.6 THE RULE ----------
# A: top 5% of the day. B: from 5% to 20%. C: standard process.
tier_a, tier_ab = select(orders["score_late"], 0.05), select(orders["score_late"], 0.20)
orders["tier"] = np.select([tier_a, tier_ab], ["A", "B"], default="C")
orders["daily_rank"] = orders.groupby("day")["score_late"].rank(ascending=False, method="first").astype(int)
orders["action"] = orders["tier"].map({"A": "contact the seller today, consider a faster carrier",
                                       "B": "automatic reminder to the seller, watch the handover date",
                                       "C": "standard process"})
(orders.sort_values(["day", "daily_rank"])
 [["order_id", "day", "daily_rank", "tier", "action", "score_late", "score_low", "region", "total_price"]]
 .to_csv(OUT_DIR / "priority_list_test.csv", index=False))
tiers = (orders.groupby("tier").agg(orders=("order_id", "size"), late_rate=("y_late", "mean"),
                                    bad_review_rate=("y_low", "mean"), late_orders=("y_late", "sum")).reset_index())
tiers["share_of_late"] = tiers["late_orders"] / n_late
tiers.to_csv(OUT_DIR / "tiers.csv", index=False)
print("\n[tiers]\n", tiers.round(3).to_string(index=False))

# ---------- 6.7 CHARTS ----------
plt.figure(figsize=(8, 4.8))
styles = {"random": (GREY, "--"), "shortest promise": (GREY, "-"), "seller history": (GREEN, "-"),
          "gradient boosting": (ORANGE, "-"), "logistic regression": (BLUE, "-"), "logistic x order value": (BLUE, ":")}
for name, (color, line) in styles.items():
    part = policies[policies["policy"] == name]
    plt.plot(part["capacity"] * 100, part["recall"] * 100, marker="o", color=color, linestyle=line, label=name)
plt.xlabel("% of each day's orders checked"); plt.ylabel("% of late orders found")
plt.title("Late orders found by each priority rule (test)"); plt.legend(frameon=False)
save_fig("01_policies.png")

plt.figure(figsize=(8, 4.8))
for e, color in zip(EFFECTIVENESS, [GREY, BLUE, ORANGE]):
    part = scenarios[scenarios["effectiveness"] == e]
    plt.plot(part["capacity"] * 100, part["late_avoided"], marker="o", color=color, label=f"effectiveness {e:.0%}")
    plt.fill_between(part["capacity"] * 100, part["low_95"], part["high_95"], color=color, alpha=0.15)
plt.xlabel("% of each day's orders checked"); plt.ylabel("late deliveries avoided (May-Aug 2018)")
plt.title("Scenario analysis, NOT a causal estimate"); plt.legend(frameon=False)
save_fig("02_scenarios.png")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, column, title in [(axes[0], "share_checked", "Orders checked"), (axes[1], "recall", "Late orders found")]:
    table = regions[regions["region"] != "ALL"].pivot(index="region", columns="version", values=column) * 100
    table.plot.barh(ax=ax, color=[BLUE, ORANGE], legend=False)
    ax.set(title=f"{title} (%), 10% capacity", ylabel="")
axes[0].legend(frameon=False)
save_fig("03_regions.png")

print(f"\nresults saved in: {OUT_DIR}")
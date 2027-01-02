# ======================================================================
# POINT 5 - CAN WE TRUST THE MODELS? TIME VALIDATION, LEAKAGE, CALIBRATION, REGIONS
# input : model_table.csv, feature_dictionary.csv, data_dictionary.csv   (created by point 3)
#         4_output/predictions.csv, 4_output/metrics_test.csv            (created by point 4)
#         archive/olist_order_items_dataset.csv                          (only for the leakage experiment)
# output: 5_output/
#           validation_comparison.csv  same exam, two ways of studying: past only / mixed periods
#           leakage_variables.csv      the forbidden variables, with the reason
#           leakage_experiment.csv     how much the score is inflated if we use them
#           calibration_test.csv       predicted risk against real risk, before and after a correction
#           calibration_groups.csv     the same, for 10 groups of orders from low to high risk
#           calibration_months.csv     the same, month by month
#           performance_by_group.csv   results by region, product category and month
#           retraining_test.csv        model trained once against model trained again every month
#           01_... 04_...png           charts for the report
# run time: a few minutes
# ======================================================================
# Course material used here (professor's repository):
#   training / validation / test, split by date  -> slides "Intro Machine Learning" 30-36, notebook timeseries_forecasting
#   logistic regression, gradient boosting       -> slides "Linear Models" 12-15, slides "Trees" 24-29
# New topics (not in the course, explained where they are used):
#   target leakage (5.2), calibration and Brier score (5.3), ROC-AUC with bootstrap interval (5.4)
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save charts without opening windows
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "5_output"
OUT_DIR.mkdir(exist_ok=True)
SEED = 42                       # same random numbers at every run: results can be reproduced
CAPACITY = 0.10                 # as in point 4: every day we can check 10% of the new orders

BLUE, ORANGE, GREY, GREEN = "#257de0", "#f47230", "#9c9c9c", "#2f9e6e"
MODEL_COLORS = {"logistic regression": BLUE, "gradient boosting": ORANGE}
MODELS = list(MODEL_COLORS)     # operational model (point 6) and the boosting model required by the assignment
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "axes.axisbelow": True, "font.size": 9,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})

def save_fig(name):
    plt.tight_layout()
    plt.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close()

# ---------- 5.0 LOAD ----------
data = pd.read_csv(BASE_DIR / "model_table.csv", parse_dates=["order_approved_at", "late_known_at", "low_known_at"])
features = pd.read_csv(BASE_DIR / "feature_dictionary.csv")
data_dictionary = pd.read_csv(BASE_DIR / "data_dictionary.csv")
predictions = pd.read_csv(BASE_DIR / "4_output" / "predictions.csv", parse_dates=["order_approved_at"])
point_4_metrics = pd.read_csv(BASE_DIR / "4_output" / "metrics_test.csv")

NUMERIC = features.loc[features["kind"] == "num", "feature"].tolist()
CATEGORICAL = features.loc[features["kind"] == "cat", "feature"].tolist()
for column in CATEGORICAL:              # same rule as point 4
    data[column] = data[column].fillna("missing")

# The two questions: target name -> (label column, moment in which the label becomes known)
TARGETS = {"late": ("y_late", "late_known_at"),      # delivered after the promised day
           "low": ("y_low", "low_known_at")}         # review score 1 or 2
TARGET_TITLE = {"late": "Late delivery", "low": "Low satisfaction"}

# the settings chosen by point 4 are read from its results, so the models here are the same
CHOSEN_PARAMS = {(row.target, row.model): ast.literal_eval(row.params) for row in point_4_metrics.itertuples()}

def build(name, params, numeric=NUMERIC):
    """Same two models of point 4. `numeric` can be longer: we need it to add the forbidden variables in 5.2."""
    if name == "logistic regression":
        numeric_steps = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
        categorical_steps = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100)
        preparation = ColumnTransformer([("num", numeric_steps, numeric), ("cat", categorical_steps, CATEGORICAL)])
        return make_pipeline(preparation, LogisticRegression(max_iter=3000, **params))
    codes = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    preparation = ColumnTransformer([("cat", codes, CATEGORICAL), ("num", "passthrough", numeric)])
    return make_pipeline(preparation, HistGradientBoostingClassifier(
        categorical_features=list(range(len(CATEGORICAL))), learning_rate=0.05, early_stopping=False,
        random_state=SEED, **params))

def study_and_predict(name, target, study, exam, numeric=NUMERIC):
    """Fit on the study orders, return the predicted risk of the exam orders."""
    label = TARGETS[target][0]
    columns = numeric + CATEGORICAL
    model = build(name, CHOSEN_PARAMS[target, name], numeric).fit(study[columns], study[label])
    return model.predict_proba(exam[columns])[:, 1]

def scores(y, p):
    # PR-AUC / share of problems = "how many times better than chance", as in point 4
    return {"PR-AUC": average_precision_score(y, p), "times better than chance": average_precision_score(y, p) / y.mean(),
            "ROC-AUC": roc_auc_score(y, p), "mean predicted risk": p.mean(), "real share": y.mean()}

# ---------- 5.1 TIME-BASED VALIDATION: is the split correct, and why do we need it? ----------
# Same dates and same rule of point 4: study the past, exam on May-August 2018.
TRAIN_START, TEST_START, TEST_END = pd.Timestamp("2017-01-01"), pd.Timestamp("2018-05-01"), pd.Timestamp("2018-09-01")
DAYS_AFTER_PROMISE = {"late": 1, "low": 7}
data["promised_date"] = data["order_approved_at"] + pd.to_timedelta(data["promised_days"], unit="D")

def study_data(target, end):
    """Orders that could be studied on the day `end`: approved before, with the outcome already known (rule of point 4)."""
    label, known_at = TARGETS[target]
    promise_is_over = data["promised_date"] + pd.Timedelta(days=DAYS_AFTER_PROMISE[target]) <= end
    outcome_is_known = data[label].notna() & (data[known_at] <= end)
    return data[data["order_approved_at"].between(TRAIN_START, end, inclusive="left") & promise_is_over & outcome_is_known]

study_orders, exam_orders = {}, {}
print("[5.1 time-based split]")
for target, (label, known_at) in TARGETS.items():
    study = study_data(target, TEST_START)
    exam = data[data["order_approved_at"].between(TEST_START, TEST_END, inclusive="left") & data[label].notna()]
    # checks: every study order and its outcome come before the exam, and no order is in both groups
    assert study["order_approved_at"].max() < exam["order_approved_at"].min()
    assert study[known_at].max() <= TEST_START
    assert not study["order_id"].isin(exam["order_id"]).any()
    # check: our exam orders are the test orders of point 4
    point_4_test = predictions[(predictions["target"] == target) & (predictions["split"] == "test")
                               & (predictions["model"] == MODELS[0]) & predictions["y_true"].notna()]
    assert set(point_4_test["order_id"]) == set(exam["order_id"])
    study_orders[target], exam_orders[target] = study, exam
    print(f"  {target:<5} study {len(study)} orders ({study[label].mean():.1%} problems) | "
          f"exam {len(exam)} orders ({exam[label].mean():.1%} problems) | checks passed")

# EXPERIMENT: what happens if we mix the periods, as a random split does?
# To be fair, the exam is the same and the number of study orders is the same. Only the study material changes:
#   past only : orders before May 2018
#   mixed     : orders before May 2018 + the OTHER half of May-August 2018 (same period as the exam)
# The half is drawn 5 times and the scores are averaged, so the result does not depend on one lucky draw.
N_DRAWS = 5
comparison_rows = []
for target, (label, _) in TARGETS.items():
    past_risk = {name: pd.Series(study_and_predict(name, target, study_orders[target], exam_orders[target]),
                                 index=exam_orders[target].index) for name in MODELS}
    for draw in range(N_DRAWS):
        exam = exam_orders[target].sample(frac=0.5, random_state=SEED + draw)
        other_half = exam_orders[target].drop(exam.index)
        mixed_study = pd.concat([study_orders[target], other_half]).sample(len(study_orders[target]), random_state=SEED + draw)
        for name in MODELS:
            mixed_risk = study_and_predict(name, target, mixed_study, exam)
            for study_type, risk in [("past only", past_risk[name][exam.index].to_numpy()), ("mixed periods", mixed_risk)]:
                comparison_rows.append({"target": target, "model": name, "study": study_type, "draw": draw,
                                        **scores(exam[label], risk)})
validation_comparison = (pd.DataFrame(comparison_rows).drop(columns="draw")
                         .groupby(["target", "model", "study"], sort=False).mean().reset_index())
print("\n[same exam, two ways of studying]\n", validation_comparison.round(3).to_string(index=False))

# ---------- 5.2 TARGET LEAKAGE: variables that reveal the future ----------
# LEAKAGE = the model uses something that is not known yet when we ask for the prediction (order approval).
# The score looks excellent, but in real life that information does not exist and the model fails.
LEAKAGE_REASON = {
    "is_late": "it is the answer (late delivery)",
    "delay_days": "it is the answer in days: above 0 means late",
    "review_score": "it is the answer (low satisfaction), written after the delivery",
    "order_delivered_customer_date": "real delivery date: compared with the promise it gives the answer",
    "delivery_days": "computed from the real delivery date",
    "transit_days": "computed from the real delivery date",
    "order_delivered_carrier_date": "the parcel is given to the carrier after the approval",
    "handling_days": "computed from the date in which the carrier takes the parcel",
    "order_status": "final status: at approval nobody knows if the order will be delivered or canceled",
    "review_answer_timestamp": "the review is written after the delivery",
    "n_reviews": "the reviews are written after the delivery",
}
forbidden = data_dictionary[data_dictionary["time_status"].isin(["post_delivery", "target"])]
leakage_variables = forbidden[["name", "time_status"]].copy()
leakage_variables["reason"] = leakage_variables["name"].map(LEAKAGE_REASON)
assert leakage_variables["reason"].notna().all(), "a forbidden variable has no explanation"
assert not leakage_variables["name"].isin(NUMERIC + CATEGORICAL).any(), "a forbidden variable is used by the models"
# not a column of our tables, but the easiest mistake to make: a correct variable computed in the wrong way
hidden_leakage = pd.DataFrame([{"name": "seller late rate computed on ALL orders", "time_status": "hidden leakage",
                                "reason": "it also counts future orders and the order that we want to predict"}])
leakage_variables = pd.concat([leakage_variables, hidden_leakage], ignore_index=True)
print("\n[5.2 forbidden variables]\n", leakage_variables.to_string(index=False))

# EXPERIMENT (late delivery): we make the mistakes on purpose, to measure how much they inflate the score.
# mistake 1, hidden : seller late rate computed on all the orders, future included (same formula of point 3)
# mistake 2, evident: the real handling and transit days, known only after the delivery
PRIOR_WEIGHT = 20               # as in point 3
order_sellers = pd.read_csv(BASE_DIR / "archive" / "olist_order_items_dataset.csv",
                            usecols=["order_id", "seller_id"]).drop_duplicates()
order_sellers = order_sellers.merge(data[["order_id", "y_late"]], on="order_id", how="inner", validate="many_to_one")
seller_totals = order_sellers.groupby("seller_id").agg(n_late=("y_late", "sum"), n_known=("y_late", "count")).reset_index()
seller_totals["rate_all_orders"] = ((seller_totals["n_late"] + PRIOR_WEIGHT * data["y_late"].mean())
                                    / (seller_totals["n_known"] + PRIOR_WEIGHT))
rate_per_order = (order_sellers.merge(seller_totals, on="seller_id", how="left", validate="many_to_one")
                  .groupby("order_id")["rate_all_orders"].max())       # riskiest seller of the order, as in point 3

def with_wrong_seller_rate(orders):
    return orders.assign(seller_late_rate=orders["order_id"].map(rate_per_order))

study, exam = study_orders["late"], exam_orders["late"]
experiments = [("correct features", study, exam, NUMERIC),
               ("hidden leakage: seller rate with future orders", with_wrong_seller_rate(study), with_wrong_seller_rate(exam), NUMERIC),
               ("evident leakage: real delivery times", study, exam, NUMERIC + ["handling_days", "transit_days"])]
leakage_rows = []
for text, study_version, exam_version, numeric in experiments:
    for name in MODELS:
        risk = study_and_predict(name, "late", study_version, exam_version, numeric)
        leakage_rows.append({"features": text, "model": name, **scores(exam["y_late"], risk)})
leakage_experiment = pd.DataFrame(leakage_rows)
print("\n[leakage experiment, late delivery]\n", leakage_experiment.round(3).to_string(index=False))

# ---------- 5.3 CALIBRATION: does "30% risk" really mean 30%? ----------
# A model is CALIBRATED if, among the orders with predicted risk 30%, about 30 out of 100 have the problem.
# It is different from ranking: a model can put the orders in the right order and still give wrong percentages.
# From here on we use the predictions saved by point 4.
checks = predictions[predictions["model"].isin(MODELS) & predictions["y_true"].notna()].merge(
    data[["order_id", "promised_date", "late_known_at", "low_known_at", "region", "main_category"]],
    on="order_id", how="left", validate="many_to_one")
checks["month"] = checks["order_approved_at"].dt.to_period("M")

# CORRECTION: if in the recent past the model said 10% on average and the real share was 5%, we halve its risks.
#   correction factor = real share / mean predicted risk, on orders whose outcome is ALREADY known
#   fixed   : computed once, on February-April 2018, and never changed
#   monthly : computed again on the first day of each month, on the orders whose promise ended in the last 30 days
# All the orders of a month are multiplied by the same number, so their ranking inside the month does not change.
def correction_factor(orders, target, day, window_days=None):
    promise_over = orders["promised_date"] + pd.Timedelta(days=DAYS_AFTER_PROMISE[target])
    known = (promise_over <= day) & (orders[TARGETS[target][1]] <= day)
    if window_days is not None:
        known = known & (promise_over > day - pd.Timedelta(days=window_days))
    return orders.loc[known, "y_true"].mean() / orders.loc[known, "probability"].mean()

test_tables, factor_rows = [], []
for target in TARGETS:
    for name in MODELS:
        rows = checks[(checks["target"] == target) & (checks["model"] == name)]
        recent = rows[rows["split"].isin(["validation_3", "test"])]      # February-August 2018
        test = rows[rows["split"] == "test"].copy()
        fixed_factor = correction_factor(recent, target, TEST_START)
        test["fixed correction"] = (test["probability"] * fixed_factor).clip(upper=1)
        test["monthly correction"] = np.nan
        for month in sorted(test["month"].unique()):
            factor = correction_factor(recent, target, month.start_time, window_days=30)
            in_month = test["month"] == month
            test.loc[in_month, "monthly correction"] = (test.loc[in_month, "probability"] * factor).clip(upper=1)
            factor_rows.append({"target": target, "model": name, "month": str(month),
                                "fixed factor": fixed_factor, "monthly factor": factor})
        test_tables.append(test)
test_predictions = pd.concat(test_tables, ignore_index=True).rename(columns={"probability": "no correction"})
VERSIONS = ["no correction", "fixed correction", "monthly correction"]

def ten_groups(y, p):
    """10 groups of equal size, from the lowest to the highest risk: predicted risk against real share."""
    table = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    table["group"] = pd.qcut(table["p"].rank(method="first"), 10, labels=range(1, 11))
    return table.groupby("group", observed=True).agg(n_orders=("y", "size"), predicted=("p", "mean"),
                                                     real=("y", "mean")).reset_index()

# BRIER SCORE = average of (predicted risk - what happened)^2, where what happened is 0 or 1. Lower is better.
# Reference: the score of someone who gives to every order the real share of problems of the test period.
calibration_rows, group_tables = [], []
for (target, name), part in test_predictions.groupby(["target", "model"], sort=False):
    for version in VERSIONS:
        groups = ten_groups(part["y_true"], part[version])
        group_tables.append(groups.assign(target=target, model=name, version=version))
        calibration_rows.append({"target": target, "model": name, "version": version,
                                 "mean predicted risk": part[version].mean(), "real share": part["y_true"].mean(),
                                 "mean gap in the 10 groups": (groups["predicted"] - groups["real"]).abs().mean(),
                                 "Brier score": brier_score_loss(part["y_true"], part[version]),
                                 "Brier reference": part["y_true"].mean() * (1 - part["y_true"].mean())})
calibration_table = pd.DataFrame(calibration_rows)
calibration_groups = pd.concat(group_tables)[["target", "model", "version", "group", "n_orders", "predicted", "real"]]
calibration_months = (test_predictions.groupby(["target", "model", "month"], sort=False)
                      .agg(n_orders=("y_true", "size"), real=("y_true", "mean"), **{v: (v, "mean") for v in VERSIONS})
                      .reset_index())
brier_by_month = (test_predictions.groupby(["target", "model", "month"], sort=False)
                  .apply(lambda rows: pd.Series({f"Brier {v}": brier_score_loss(rows["y_true"], rows[v]) for v in VERSIONS}),
                         include_groups=False).reset_index())
calibration_months = calibration_months.merge(brier_by_month, on=["target", "model", "month"], validate="one_to_one")
calibration_months["month"] = calibration_months["month"].astype(str)
calibration_months = calibration_months.merge(pd.DataFrame(factor_rows), on=["target", "model", "month"], validate="one_to_one")
print("\n[5.3 calibration on the test set]\n", calibration_table.round(4).to_string(index=False))
print("\n[month by month]\n", calibration_months.round(3).to_string(index=False))

# ---------- 5.4 PERFORMANCE BY REGION, PRODUCT CATEGORY AND MONTH ----------
# An average can hide groups where the model works badly.
def alarms(p, day, capacity=CAPACITY):
    """Same rule of point 4: 1 for the riskiest 10% of the orders OF EACH DAY, 0 for the others."""
    table = pd.DataFrame({"p": p, "day": np.asarray(day)}).sample(frac=1, random_state=SEED)
    position = table.groupby("day")["p"].rank(ascending=False, method="first")
    checks_of_the_day = (table.groupby("day")["p"].transform("size") * capacity).round().clip(lower=1)
    return (position <= checks_of_the_day).astype(int).sort_index().to_numpy()

# BOOTSTRAP: draw the orders of the group again 500 times and compute the score each time.
# The interval contains the middle 95% of the results: a wide interval means that the group is small.
random_generator = np.random.default_rng(SEED)
def roc_interval(y, p, n_draws=500):
    results = []
    for _ in range(n_draws):
        rows = random_generator.integers(0, len(y), len(y))
        if 0 < y[rows].sum() < len(rows):           # the score needs at least one problem and one fine order
            results.append(roc_auc_score(y[rows], p[rows]))
    return np.percentile(results, 2.5), np.percentile(results, 97.5)

N_CATEGORIES = 10               # the biggest categories, the others are too small to be judged one by one
MIN_PROBLEMS = 30               # with fewer problems than this the result is only an indication
group_rows = []
for (target, name), part in test_predictions.groupby(["target", "model"], sort=False):
    part = part.reset_index(drop=True)
    part["alarm"] = alarms(part["no correction"].to_numpy(), part["order_approved_at"].dt.date)
    biggest = part["main_category"].value_counts().head(N_CATEGORIES).index
    part["category"] = part["main_category"].where(part["main_category"].isin(biggest), "all the others")
    part["all orders"] = "all"
    for group_type in ["all orders", "region", "category", "month"]:
        for group, rows in part.groupby(group_type):
            y, p = rows["y_true"].to_numpy(), rows["no correction"].to_numpy()
            low_95, high_95 = roc_interval(y, p)
            group_rows.append({"target": target, "model": name, "group type": group_type, "group": str(group),
                               "orders": len(rows), "problems": int(y.sum()), "few problems": y.sum() < MIN_PROBLEMS,
                               "share of all problems": y.sum() / part["y_true"].sum(),
                               "real share": y.mean(), "mean predicted risk": p.mean(),
                               "ROC-AUC": roc_auc_score(y, p), "low 95%": low_95, "high 95%": high_95,
                               "share checked": rows["alarm"].mean(),
                               "problems found (recall)": rows.loc[rows["y_true"] == 1, "alarm"].mean()})
performance_by_group = pd.DataFrame(group_rows)
shown = performance_by_group[(performance_by_group["target"] == "late") & (performance_by_group["model"] == MODELS[0])]
print(f"\n[5.4 late delivery, {MODELS[0]}]\n", shown.drop(columns=["target", "model"]).round(3).to_string(index=False))

# ---------- 5.5 CAN WE FIX IT? TRAIN THE MODEL AGAIN EVERY MONTH (late delivery) ----------
# The habits of customers, sellers and carriers change, so a model becomes old.
#   trained once          : it studies until April 2018 and it never studies again (as in point 4)
#   retrained every month : on the first day of each month it studies again, adding the new orders
#                           whose outcome is known on that day. It still never sees the future.
retraining_rows, retraining_month_rows = [], []
for name in MODELS:
    exam = exam_orders["late"].copy()
    exam["month"] = exam["order_approved_at"].dt.to_period("M")
    exam["trained once"] = study_and_predict(name, "late", study_orders["late"], exam)
    exam["retrained every month"] = np.nan
    for month in sorted(exam["month"].unique()):
        in_month = exam["month"] == month
        exam.loc[in_month, "retrained every month"] = study_and_predict(
            name, "late", study_data("late", month.start_time), exam[in_month])
    for version in ["trained once", "retrained every month"]:
        y, risk = exam["y_late"], exam[version]
        alarm = alarms(risk.to_numpy(), exam["order_approved_at"].dt.date)
        retraining_rows.append({"model": name, "version": version, **scores(y, risk),
                                "Brier score": brier_score_loss(y, risk),
                                "problems found (recall)": alarm[y.to_numpy() == 1].mean()})
        for month, rows in exam.groupby("month"):
            retraining_month_rows.append({"model": name, "version": version, "month": str(month),
                                          "mean predicted risk": rows[version].mean()})
retraining_table = pd.DataFrame(retraining_rows)
retraining_months = pd.DataFrame(retraining_month_rows)
print("\n[5.5 trained once or every month, late delivery]\n", retraining_table.round(3).to_string(index=False))

# ---------- 5.6 SAVE THE TABLES ----------
validation_comparison.to_csv(OUT_DIR / "validation_comparison.csv", index=False)
leakage_variables.to_csv(OUT_DIR / "leakage_variables.csv", index=False)
leakage_experiment.to_csv(OUT_DIR / "leakage_experiment.csv", index=False)
calibration_table.to_csv(OUT_DIR / "calibration_test.csv", index=False)
calibration_groups.to_csv(OUT_DIR / "calibration_groups.csv", index=False)
calibration_months.to_csv(OUT_DIR / "calibration_months.csv", index=False)
performance_by_group.to_csv(OUT_DIR / "performance_by_group.csv", index=False)
retraining_table.to_csv(OUT_DIR / "retraining_test.csv", index=False)

# ---------- 5.7 CHARTS (late delivery) ----------
def grouped_bars(ax, table, column, order, colors, labels):
    """One group of bars for each model, one bar for each row of `order`."""
    width = 0.8 / len(order)
    for i, (key, color, text) in enumerate(zip(order, colors, labels)):
        values = [table[(table["model"] == name) & (table[column] == key)]["times better than chance"].iloc[0] for name in MODELS]
        positions = np.arange(len(MODELS)) + (i - (len(order) - 1) / 2) * width
        ax.bar(positions, values, width=width * 0.92, color=color, label=text)
        for x, v in zip(positions, values):
            ax.text(x, v, f"{v:.1f}", ha="center", va="bottom", color="#191919")
    ax.axhline(1, color="#666666", linestyle="--", linewidth=1)
    ax.set(xticks=range(len(MODELS)), xticklabels=MODELS, ylabel="PR-AUC: times better than chance (dashed = chance)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)         # space for the legend
    ax.legend(frameon=False, loc="upper left")

# 1) same exam, two ways of studying
fig, ax = plt.subplots(figsize=(7, 4.2))
grouped_bars(ax, validation_comparison[validation_comparison["target"] == "late"], "study",
             ["past only", "mixed periods"], [BLUE, GREY], ["study only the past (correct)", "mix the periods (random split)"])
ax.set_title("Late delivery: mixing the periods inflates the score")
save_fig("01_time_vs_random.png")

# 2) leakage
fig, ax = plt.subplots(figsize=(8, 4.2))
grouped_bars(ax, leakage_experiment, "features", [e[0] for e in experiments], [BLUE, "#f5b08a", ORANGE], [e[0] for e in experiments])
ax.set_title("Late delivery: variables from the future inflate the score")
save_fig("02_leakage.png")

# 3) calibration: 10 groups of orders, then month by month
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
late_groups = calibration_groups[(calibration_groups["target"] == "late") & (calibration_groups["version"] == "no correction")]
for name in MODELS:
    curve = late_groups[late_groups["model"] == name]
    axes[0].plot(curve["predicted"] * 100, curve["real"] * 100, marker="o", color=MODEL_COLORS[name], label=name)
limit = late_groups["predicted"].max() * 105
axes[0].plot([0, limit], [0, limit], color=GREY, linestyle="--", label="perfect calibration")
axes[0].set(title="Predicted risk is higher than real risk", xlabel="predicted risk (%), 10 groups of orders", ylabel="orders really late (%)")
axes[0].legend(frameon=False)
months = calibration_months[(calibration_months["target"] == "late") & (calibration_months["model"] == MODELS[0])]
for column, color, style, text in [("real", "#191919", "-", "real"), ("no correction", BLUE, "-", "predicted"),
                                   ("monthly correction", GREY, "--", "predicted, monthly correction")]:
    axes[1].plot(months["month"], months[column] * 100, marker="o", color=color, linestyle=style, label=text)
retrained = retraining_months[(retraining_months["model"] == MODELS[0]) & (retraining_months["version"] == "retrained every month")]
axes[1].plot(retrained["month"], retrained["mean predicted risk"] * 100, marker="o", color=GREEN, label="predicted, model retrained every month")
axes[1].set(title=f"Late orders by month ({MODELS[0]})", ylabel="% late", ylim=(0, None))
axes[1].legend(frameon=False)
save_fig("03_calibration.png")

# 4) regions
regions = shown[shown["group type"] == "region"].sort_values("real share")
labels = [f"{r['group']} ({r['problems']} late)" for _, r in regions.iterrows()]
rows = np.arange(len(regions))
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
axes[0].errorbar(regions["ROC-AUC"], rows, fmt="o", color=BLUE, ecolor=GREY, capsize=3,
                 xerr=[regions["ROC-AUC"] - regions["low 95%"], regions["high 95%"] - regions["ROC-AUC"]])
axes[0].axvline(0.5, color="#666666", linestyle="--", linewidth=1)
axes[0].set(title="Ranking quality, with 95% interval", xlabel="ROC-AUC (0.5 = chance, 1 = perfect)", yticks=rows, yticklabels=labels)
for ax, (first, second), title, xlabel in [
        (axes[1], [("real share", "really late", ORANGE), ("mean predicted risk", "predicted", BLUE)],
         "Predicted and real late orders", "% of the orders of the region"),
        (axes[2], [("share checked", "orders checked", BLUE), ("problems found (recall)", "late orders found", GREEN)],
         "Who is checked, with 10% checks per day", "% of the orders / of the late orders of the region")]:
    for shift, (column, text, color) in zip([-0.2, 0.2], [first, second]):
        ax.barh(rows + shift, regions[column] * 100, height=0.36, color=color, label=text)
        for y, v in zip(rows + shift, regions[column] * 100):
            ax.text(v, y, f" {v:.0f}%", va="center", color="#191919")
    ax.set(title=title, xlabel=xlabel)
    ax.legend(frameon=False, loc="lower right")
save_fig("04_regions.png")

print(f"\nresults saved in: {OUT_DIR}")

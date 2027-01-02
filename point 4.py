# ======================================================================
# POINT 4 - PREDICTIVE MODELS: LATE DELIVERY AND LOW SATISFACTION
# input : model_table.csv, feature_dictionary.csv   (created by point 3)
# output: 4_output/
#           metrics_test.csv         final comparison on the test set
#           capacity_test.csv        what we find if we check 5%, 10%, ... 50% of the orders of each day
#           tuning_validation.csv    every hyper-parameter tried, with its score in each validation period
#           differences_test.csv     is gradient boosting really better? (bootstrap)
#           feature_importance.csv   which features matter for logistic regression and gradient boosting
#           predictions.csv          probability of each order (used by points 5 and 6)
#           01_... 05_...png         charts for the report
# run time: about 10-15 minutes
# ======================================================================
# Course material used here (professor's repository):
#   training / validation / test, model selection -> slides "Intro Machine Learning" 30-36, notebook sonar-tree
#   split by date                                 -> notebooks timeseries_forecasting, TreeRegression-Timeseries
#   missing values, scaling, one-hot encoding     -> slides "Intro Machine Learning" 46-50, notebook logistic_reg3
#   logistic regression                           -> slides "Linear Models" 12-15
#   random forest and gradient boosting           -> slides "Trees" 24-29
#   confusion matrix, why accuracy is not enough  -> slides "Intro Machine Learning" 24-26
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save charts without opening windows
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "4_output"
OUT_DIR.mkdir(exist_ok=True)
SEED = 42                       # same random numbers at every run: results can be reproduced
CAPACITY = 0.10                 # example: every day we can check 10% of the new orders
CAPACITIES = [0.05, 0.10, 0.20, 0.30, 0.50]

BLUE, ORANGE, GREY, GREEN = "#257de0", "#f47230", "#9c9c9c", "#2f9e6e"
MODEL_COLORS = {"baseline": GREY, "logistic regression": BLUE, "random forest": GREEN, "gradient boosting": ORANGE}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "axes.axisbelow": True, "font.size": 9,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})

def save_fig(name):
    plt.tight_layout()
    plt.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close()

# ---------- 4.0 LOAD ----------
data = pd.read_csv(BASE_DIR / "model_table.csv", parse_dates=["order_approved_at", "late_known_at", "low_known_at"])
features = pd.read_csv(BASE_DIR / "feature_dictionary.csv")
NUMERIC = features.loc[features["kind"] == "num", "feature"].tolist()
CATEGORICAL = features.loc[features["kind"] == "cat", "feature"].tolist()
FEATURES = NUMERIC + CATEGORICAL        # ONLY these columns enter the models (no leakage)
assert len(FEATURES) == len(features), "some feature has an unknown kind"   # check
for column in CATEGORICAL:              # one order has no payment: its payment type becomes "missing"
    data[column] = data[column].fillna("missing")
print(f"orders: {len(data)} | features: {len(FEATURES)}")
missing = data[FEATURES].isna().sum()
print("missing values per feature:\n", missing[missing > 0].sort_values(ascending=False).to_string())

# The two questions: target name -> (label column, moment in which the label becomes known)
TARGETS = {"late": ("y_late", "late_known_at"),      # delivered after the promised day
           "low": ("y_low", "low_known_at")}         # review score 1 or 2
TARGET_TITLE = {"late": "Late delivery", "low": "Low satisfaction"}

# ---------- 4.1 TIME-BASED SPLIT ----------
# The model studies the past and is examined on the future. No random split: it would mix them.
# Three rehearsals (validation periods), each one after its training data. A single period could be unusual:
# February-April 2018 has almost three times the normal late deliveries. It is the idea of K-fold
# (slides "Intro Machine Learning" 37-39), but always keeping the order past -> future.
#   rehearsal 1: study Jan-Jul 2017           -> check on Aug-Oct 2017
#   rehearsal 2: study Jan-Oct 2017           -> check on Nov 2017-Jan 2018
#   rehearsal 3: study Jan 2017-Jan 2018      -> check on Feb-Apr 2018
#   final exam : study Jan 2017-Apr 2018      -> test on May-Aug 2018
TRAIN_START = pd.Timestamp("2017-01-01")     # 2016 has only a few hundred orders
VALIDATION_PERIODS = [(pd.Timestamp("2017-08-01"), pd.Timestamp("2017-11-01")),
                      (pd.Timestamp("2017-11-01"), pd.Timestamp("2018-02-01")),
                      (pd.Timestamp("2018-02-01"), pd.Timestamp("2018-05-01"))]
TEST_START = pd.Timestamp("2018-05-01")
TEST_END = pd.Timestamp("2018-09-01")        # after August 2018 the dataset is almost empty

# At the end of a period we can only use orders whose outcome was already known. But careful:
# a good outcome is known EARLY (on-time parcel), a bad one LATE (only after the promised day).
# Keeping every known label would make the last weeks look almost perfect. So we keep an order only if
# its promised day is already over at the end of the period: then good and bad outcomes are both known.
# For reviews we wait 7 more days, because customers need time to answer.
DAYS_AFTER_PROMISE = {"late": 1, "low": 7}
promised_date = data["order_approved_at"] + pd.to_timedelta(data["promised_days"], unit="D")

def outcome_known_by(target, end):
    label, known_at = TARGETS[target]
    promise_is_over = promised_date + pd.Timedelta(days=DAYS_AFTER_PROMISE[target]) <= end
    return data[label].notna() & promise_is_over & (data[known_at] <= end)

def approved_between(start, end):
    return data["order_approved_at"].between(start, end, inclusive="left")

def study_data(target, end):
    """Everything that could be studied on the day `end`."""
    return data[approved_between(TRAIN_START, end) & outcome_known_by(target, end)]

def split_by_time(target):
    rehearsals = [(study_data(target, start), data[approved_between(start, end) & outcome_known_by(target, end)])
                  for start, end in VALIDATION_PERIODS]
    test = data[approved_between(TEST_START, TEST_END) & data[TARGETS[target][0]].notna()]
    return rehearsals, study_data(target, TEST_START), test

# ---------- 4.2 DATA PREPARATION ----------
# Every rule (median, mean, list of categories) is learned inside fit(), so only from the training data.
def prepare_with_imputation():
    """Logistic regression and random forest do not get empty cells:
    median + a yes/no column "this value was missing", same scale, one-hot encoding."""
    numeric_steps = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    categorical_steps = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100)
    return ColumnTransformer([("num", numeric_steps, NUMERIC), ("cat", categorical_steps, CATEGORICAL)])

def prepare_for_boosting():
    """Gradient boosting handles empty cells by itself: we leave them empty and only give a code to each category."""
    codes = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    return ColumnTransformer([("cat", codes, CATEGORICAL), ("num", "passthrough", NUMERIC)])

# ---------- 4.3 MODELS and the hyper-parameters to try ----------
def build(name, **params):
    if name == "baseline":                  # same risk for every order = share of problems in the training set
        return make_pipeline(prepare_with_imputation(), DummyClassifier(strategy="prior"))
    if name == "logistic regression":
        return make_pipeline(prepare_with_imputation(), LogisticRegression(max_iter=3000, **params))
    if name == "random forest":             # bagging: many trees in parallel, then the average
        return make_pipeline(prepare_with_imputation(),
                             RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED, **params))
    if name == "gradient boosting":         # boosting: trees in sequence, each one corrects the previous ones
        return make_pipeline(prepare_for_boosting(),
                             HistGradientBoostingClassifier(categorical_features=list(range(len(CATEGORICAL))),
                                                            learning_rate=0.05, early_stopping=False,
                                                            random_state=SEED, **params))
    raise ValueError(name)
# Operational model for point 6: logistic regression. Validation scores are close to random forest and boosting, and it is simpler and overfits much less.
# This choice was finalised after the test results were known
GRID = {
    "baseline": [{}],
    # C small = strong regularization = simpler model
    "logistic regression": [{"C": c} for c in (0.001, 0.01, 0.1, 1.0)],
    # deeper trees = more complex model
    "random forest": [{"max_depth": d, "min_samples_leaf": m} for d in (5, 10, 20) for m in (20, 100)],
    # more leaves and more trees = more complex model
    "gradient boosting": [{"max_leaf_nodes": leaves, "max_iter": trees, "min_samples_leaf": 100}
                          for leaves in (4, 8, 16, 31) for trees in (100, 200, 400)],
}

# ---------- 4.4 METRICS ----------
def alarms(p, day, capacity=CAPACITY):
    """1 for the riskiest orders OF EACH DAY, 0 for the others.
    Today we cannot know the orders of tomorrow, so the ranking must be made day by day.
    We do not use "risk above 50%": problems are rare, so almost no order would reach it."""
    # shuffle first, so that orders with the same risk (the whole baseline) are picked at random
    table = pd.DataFrame({"p": p, "day": np.asarray(day)}).sample(frac=1, random_state=SEED)
    position = table.groupby("day")["p"].rank(ascending=False, method="first")      # 1 = riskiest of the day
    checks_of_the_day = (table.groupby("day")["p"].transform("size") * capacity).round().clip(lower=1)
    return (position <= checks_of_the_day).astype(int).sort_index().to_numpy()

def evaluate(y, p, day):
    alarm = alarms(p, day)
    return {"PR-AUC": average_precision_score(y, p), "times better than chance": average_precision_score(y, p) / y.mean(),
            "ROC-AUC": roc_auc_score(y, p), "precision": precision_score(y, alarm), "recall": recall_score(y, alarm),
            "F1": f1_score(y, alarm), "accuracy": accuracy_score(y, alarm)}

# ---------- 4.5 MODEL SELECTION ON THE THREE REHEARSALS, FINAL EXAM ON TEST ----------
# Score of a setting = PR-AUC / share of problems in that period = "how many times better than chance".
# The share of problems changes a lot between periods, so the raw PR-AUC would only count the worst one.
tuning_rows, metric_rows, capacity_rows, difference_rows = [], [], [], []
importance_tables, prediction_tables = [], []
test_results = {}
random_generator = np.random.default_rng(SEED)

def pr_auc(model, part, label):
    return average_precision_score(part[label], model.predict_proba(part[FEATURES])[:, 1])

def add_predictions(model, target, name, split_name, start, end):
    """Probability of every order of the period, also without label: at approval nobody knows who will cancel."""
    rows = data[approved_between(start, end)]
    prediction_tables.append(pd.DataFrame({
        "order_id": rows["order_id"], "order_approved_at": rows["order_approved_at"],
        "y_true": rows[TARGETS[target][0]], "split": split_name, "target": target, "model": name,
        "probability": model.predict_proba(rows[FEATURES])[:, 1].round(6)}))

for target, (label, known_at) in TARGETS.items():
    rehearsals, development, test = split_by_time(target)
    print(f"\n=== {TARGET_TITLE[target]} ===")
    parts = [(f"{kind} {i}", part) for i, pair in enumerate(rehearsals, 1) for kind, part in zip(("study", "check"), pair)]
    for part_name, part in parts + [("final study", development), ("TEST", test)]:
        print(f"  {part_name:<11} {len(part):>6} orders | {part['order_approved_at'].min():%Y-%m-%d} -> "
              f"{part['order_approved_at'].max():%Y-%m-%d} | problems: {part[label].mean():.1%}")

    chosen_params = {}
    y_test = test[label].to_numpy().astype(int)
    test_day = test["order_approved_at"].dt.date.to_numpy()
    for name, combinations in GRID.items():
        # step 1: every setting does the three rehearsals, we keep the one with the best average
        best_score, best_models = -1, None
        for params in combinations:
            models = [build(name, **params).fit(study[FEATURES], study[label]) for study, _ in rehearsals]
            scores = [pr_auc(m, check, label) for m, (_, check) in zip(models, rehearsals)]
            times_better = [score / check[label].mean() for score, (_, check) in zip(scores, rehearsals)]
            study_times_better = [pr_auc(m, study, label) / study[label].mean() for m, (study, _) in zip(models, rehearsals)]
            tuning_rows.append({"target": target, "model": name, "params": str(params), **params,
                                **{f"PR-AUC check {i}": score for i, score in enumerate(scores, 1)},
                                "times better than chance (study)": np.mean(study_times_better),
                                "times better than chance (check)": np.mean(times_better)})
            if np.mean(times_better) > best_score:
                best_score, best_models, chosen_params[name] = np.mean(times_better), models, params
        print(f"  {name:<20} chosen: {chosen_params[name]}")

        # step 2: refit the chosen setting on everything before the test
        final_model = build(name, **chosen_params[name]).fit(development[FEATURES], development[label])

        # step 3: the exam
        p_test = final_model.predict_proba(test[FEATURES])[:, 1]
        test_results[target, name] = (y_test, p_test, test_day)
        metric_rows.append({"target": target, "model": name, "params": str(chosen_params[name]),
                            "times better (check)": best_score, **evaluate(y_test, p_test, test_day)})
        for capacity in CAPACITIES:
            alarm = alarms(p_test, test_day, capacity)
            capacity_rows.append({"target": target, "model": name, "share checked": capacity,
                                  "checks per day": alarm.sum() / len(set(test_day)),
                                  "problems found (recall)": recall_score(y_test, alarm),
                                  "right alarms (precision)": precision_score(y_test, alarm)})

        # probabilities for points 5 and 6 (each period is scored by a model that never studied it)
        for i, (model, (start, end)) in enumerate(zip(best_models, VALIDATION_PERIODS), 1):
            add_predictions(model, target, name, f"validation_{i}", start, end)
        add_predictions(final_model, target, name, "test", TEST_START, TEST_END)

        # which features matter: shuffle one feature at a time and see how much the score drops (last rehearsal)
        if name in ("logistic regression", "gradient boosting"):
            check = rehearsals[-1][1]
            importance = permutation_importance(best_models[-1], check[FEATURES], check[label], n_repeats=3,
                                                scoring="average_precision", random_state=SEED)
            importance_tables.append(pd.DataFrame({"target": target, "model": name, "feature": FEATURES,
                                                   "PR-AUC drop": importance.importances_mean,
                                                   "std": importance.importances_std}))

    # step 4: is the difference with gradient boosting real or luck?
    # bootstrap: draw the test DAYS again 500 times (orders of the same day are similar, so we move them together)
    p_boosting = test_results[target, "gradient boosting"][1]
    rows_of_day = [np.flatnonzero(test_day == day) for day in np.unique(test_day)]
    samples = [np.concatenate([rows_of_day[i] for i in random_generator.integers(0, len(rows_of_day), len(rows_of_day))])
               for _ in range(500)]
    for other in ["baseline", "logistic regression", "random forest"]:
        p_other = test_results[target, other][1]
        gaps = [average_precision_score(y_test[s], p_boosting[s]) - average_precision_score(y_test[s], p_other[s])
                for s in samples]
        difference_rows.append({"target": target, "comparison": f"gradient boosting - {other}",
                                "PR-AUC difference": average_precision_score(y_test, p_boosting)
                                                     - average_precision_score(y_test, p_other),
                                "low 95%": np.percentile(gaps, 2.5), "high 95%": np.percentile(gaps, 97.5)})

    # side check: class_weight="balanced" (used in logistic_reg3) makes the probabilities too high
    study, check = rehearsals[-1]
    for text, extra in [("normal", {}), ("balanced", {"class_weight": "balanced"})]:
        model = build("logistic regression", **chosen_params["logistic regression"], **extra).fit(study[FEATURES], study[label])
        print(f"  logistic {text:<9} check 3 PR-AUC {pr_auc(model, check, label):.3f} | mean predicted risk "
              f"{model.predict_proba(check[FEATURES])[:, 1].mean():.1%} (real {check[label].mean():.1%})")

# ---------- 4.6 SAVE THE TABLES ----------
metrics_table = pd.DataFrame(metric_rows)
tuning_table = pd.DataFrame(tuning_rows)
capacity_table = pd.DataFrame(capacity_rows)
differences_table = pd.DataFrame(difference_rows)
importance_table = pd.concat(importance_tables).sort_values(["target", "model", "PR-AUC drop"], ascending=[True, True, False])
predictions = pd.concat(prediction_tables)
metrics_table.to_csv(OUT_DIR / "metrics_test.csv", index=False)
tuning_table.to_csv(OUT_DIR / "tuning_validation.csv", index=False)
capacity_table.to_csv(OUT_DIR / "capacity_test.csv", index=False)
differences_table.to_csv(OUT_DIR / "differences_test.csv", index=False)
importance_table.to_csv(OUT_DIR / "feature_importance.csv", index=False)
predictions.to_csv(OUT_DIR / "predictions.csv", index=False)
print("\n[test set]\n", metrics_table.drop(columns="params").round(3).to_string(index=False))
print("\n[test set, different numbers of checks per day: logistic regression]\n",
      capacity_table[capacity_table["model"] == "logistic regression"].round(3).to_string(index=False))
print("\n[gradient boosting vs the others, test PR-AUC]\n", differences_table.round(3).to_string(index=False))

# ---------- 4.7 CHARTS ----------
# 1) complexity: the score on the studied data keeps growing, the one on new data does not (overfitting, as in sonar-tree)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, target in zip(axes, TARGETS):
    rows = tuning_table[(tuning_table["target"] == target) & (tuning_table["model"] == "gradient boosting")]
    curve = rows[rows["max_iter"] == 200].sort_values("max_leaf_nodes")
    ax.plot(curve["max_leaf_nodes"], curve["times better than chance (study)"], marker="o", color=GREY, label="data already studied")
    ax.plot(curve["max_leaf_nodes"], curve["times better than chance (check)"], marker="s", color=ORANGE, label="new data (average of 3 periods)")
    ax.set(title=f"{TARGET_TITLE[target]}: gradient boosting, 200 trees", xlabel="leaves per tree (complexity)",
           ylabel="PR-AUC: times better than chance", ylim=(0, None), xticks=curve["max_leaf_nodes"])
    ax.legend(frameon=False)
save_fig("01_overfitting.png")

# 2) precision-recall curves on the test set
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, target in zip(axes, TARGETS):
    for name in GRID:
        y, p, _ = test_results[target, name]
        if name == "baseline":
            ax.axhline(y.mean(), color=GREY, linestyle="--", label=f"baseline ({y.mean():.3f})")
            continue
        precision, recall, _ = precision_recall_curve(y, p)
        shown = recall >= 0.01              # the first points are based on very few orders
        ax.plot(recall[shown], precision[shown], color=MODEL_COLORS[name],
                label=f"{name} ({average_precision_score(y, p):.3f})")
    ax.set(title=f"{TARGET_TITLE[target]}: precision-recall (test)", xlabel="recall: share of problems found",
           ylabel="precision: share of right alarms", ylim=(0, None))
    ax.legend(frameon=False, title="PR-AUC")
save_fig("02_precision_recall.png")

# 3) confusion matrices of logistic regression and gradient boosting: alarm on the riskiest 10% of each day
fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
for row, name in zip(axes, ["logistic regression", "gradient boosting"]):
    for ax, target in zip(row, TARGETS):
        y, p, day = test_results[target, name]
        matrix = confusion_matrix(y, alarms(p, day))
        ax.imshow(matrix / matrix.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                share = matrix[i, j] / matrix[i].sum()
                ax.text(j, i, f"{matrix[i, j]:,}\n({share:.0%})", ha="center", va="center",
                        color="white" if share > 0.5 else "#191919")
        ax.set(title=f"{TARGET_TITLE[target]}: {name}", xticks=[0, 1], yticks=[0, 1],
               xticklabels=["no alarm", "alarm"], yticklabels=["fine", "problem"], xlabel="model says", ylabel="reality")
        ax.grid(False)
save_fig("03_confusion_matrices.png")

# 4) most important features
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for row, name in zip(axes, ["logistic regression", "gradient boosting"]):
    for ax, target in zip(row, TARGETS):
        table = importance_table[(importance_table["target"] == target) & (importance_table["model"] == name)]
        top = table.head(8).iloc[::-1]
        ax.barh(top["feature"], top["PR-AUC drop"], xerr=top["std"], color=MODEL_COLORS[name], height=0.7, ecolor=GREY)
        ax.set(title=f"{TARGET_TITLE[target]}: {name}", xlabel="PR-AUC lost if the feature is shuffled")
save_fig("04_feature_importance.png")

# 5) more checks find more problems, but each extra check finds less
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, target in zip(axes, TARGETS):
    for name in GRID:
        table = capacity_table[(capacity_table["target"] == target) & (capacity_table["model"] == name)]
        ax.plot(table["share checked"] * 100, table["problems found (recall)"] * 100, marker="o", markersize=4,
                color=MODEL_COLORS[name], linestyle="--" if name == "baseline" else "-", label=name)
    ax.set(title=f"{TARGET_TITLE[target]}: problems found (test)", xlabel="% of the orders checked every day",
           ylabel="% of problems found", ylim=(0, None))
    ax.legend(frameon=False)
save_fig("05_capacity.png")

print(f"\nresults saved in: {OUT_DIR}")

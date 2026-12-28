# ======================================================================
# POINT 3 - FEATURE ENGINEERING AT ORDER APPROVAL
# input : order_level_enriched.csv, geo_zip.csv
#         archive/ items, products, sellers, payments, translation
# output: model_table.csv     one row per approved order with items:
#                             keys, features, targets, label timestamps
#         data_dictionary.csv every column: time_status, use, kind, group, meaning
#         feature_dictionary.csv the model features only (read by points 4, 5 and 7)
#         (no charts, so there is no 3_output/ folder)
# ======================================================================
# GOLDEN RULE: every feature of an order must be computable at prediction_time = order_approved_at.
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "archive"
ORDERS_FILE = BASE_DIR / "order_level_enriched.csv"
GEO_FILE = BASE_DIR / "geo_zip.csv"
ONE_DAY = pd.Timedelta(days=1)

# ---------- 3.0 LOAD ----------
DATE_COLUMNS = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
                "order_delivered_customer_date", "order_estimated_delivery_date",
                "first_shipping_limit", "last_shipping_limit", "review_answer_timestamp"]
orders_table = pd.read_csv(ORDERS_FILE, parse_dates=DATE_COLUMNS)
for column_name in DATE_COLUMNS:                      # merge_asof needs one common datetime unit
    orders_table[column_name] = orders_table[column_name].astype("datetime64[ns]")

order_items_table = pd.read_csv(DATA_DIR / "olist_order_items_dataset.csv")
products_table = pd.read_csv(DATA_DIR / "olist_products_dataset.csv")
sellers_table = pd.read_csv(DATA_DIR / "olist_sellers_dataset.csv")
payments_table = pd.read_csv(DATA_DIR / "olist_order_payments_dataset.csv")
translations_table = pd.read_csv(DATA_DIR / "product_category_name_translation.csv", encoding="utf-8-sig")
geo_zip_table = pd.read_csv(GEO_FILE)

# ---------- 3.1 POPULATION ----------
# Only conditions that are known at approval: approved, with items, promise not already expired.
# We do NOT filter on order_status: at approval nobody knows if the order will be canceled.
population = orders_table[orders_table["order_approved_at"].notna() & orders_table["n_items"].notna()].copy()
population = population[population["order_approved_at"] < population["order_estimated_delivery_date"] + ONE_DAY]
population = population[~(population["order_delivered_customer_date"] <= population["order_approved_at"])]   # data anomaly
print(f"population: {len(population)} of {len(orders_table)} orders")

# ---------- 3.2 TARGETS and the moment in which each one becomes known ----------
is_delivered = (population["order_status"] == "delivered") & population["order_delivered_customer_date"].notna()
population["y_late"] = population["is_late"].where(is_delivered)                         # NaN = no label
population["y_low"] = (population["review_score"] <= 2).astype(float).where(population["review_score"].notna())
# A late order is known to be late as soon as the promised day is over,
# an on-time order only when it is delivered.
population["late_known_at"] = population["order_delivered_customer_date"].where(
    population["y_late"] != 1, population["order_estimated_delivery_date"] + ONE_DAY).where(is_delivered)
population["low_known_at"] = population["review_answer_timestamp"]

# ---------- 3.3 PREDICTION TIME, LEAD TIME AND SEASONALITY ----------
# PREDICTION TIME: the instant at which the model is asked to predict.
# Every feature in this script must be known at this instant.
prediction_time = population["order_approved_at"]

# LEAD TIME: how much time the promise leaves, measured from prediction_time.
# Dividing by ONE_DAY turns the time difference into a decimal number of days.
population["promised_days"] = (population["order_estimated_delivery_date"] - prediction_time) / ONE_DAY   # total time left
population["shipping_window_days"] = (population["last_shipping_limit"] - prediction_time) / ONE_DAY        # time given to the seller
population["carrier_window_days"] = (population["order_estimated_delivery_date"] - population["last_shipping_limit"]) / ONE_DAY  # time given to the carrier

# SEASONALITY: where prediction_time falls in the calendar.
population["approval_month"] = prediction_time.dt.month
population["approval_weekday"] = prediction_time.dt.dayofweek
population["approval_hour"] = prediction_time.dt.hour
population["is_weekend"] = (prediction_time.dt.dayofweek >= 5).astype(int)
population["is_nov_dec"] = prediction_time.dt.month.isin([11, 12]).astype(int)                     # Black Friday / Christmas

# ---------- 3.4 BASKET COMPOSITION AND PRODUCT CHARACTERISTICS ----------
# PRODUCT CHARACTERISTICS: attach the English category name and physical size to each product.
products_with_category = products_table.merge(translations_table, on="product_category_name", how="left",
                                              validate="many_to_one")
products_with_category["category"] = products_with_category["product_category_name_english"].fillna("unknown")
products_with_category["volume_l"] = (products_with_category["product_length_cm"]
                                      * products_with_category["product_height_cm"]
                                      * products_with_category["product_width_cm"]) / 1000
products_with_category["max_side_cm"] = products_with_category[
    ["product_length_cm", "product_height_cm", "product_width_cm"]].max(axis=1)

# One row per unit sold: each item now carries the characteristics of its product.
items_with_products = order_items_table.merge(
    products_with_category[["product_id", "category", "product_weight_g", "volume_l", "max_side_cm",
                            "product_photos_qty", "product_description_lenght"]],
    on="product_id", how="left", validate="many_to_one")

# BASKET COMPOSITION: collapse the units of each order into one row.
# min_count=1 keeps the total missing (not zero) when every product weight is unknown.
basket_summary = items_with_products.groupby("order_id").agg(
    max_item_price=("price", "max"),
    total_weight_g=("product_weight_g", lambda s: s.sum(min_count=1)),
    total_volume_l=("volume_l", lambda s: s.sum(min_count=1)),
    max_side_cm=("max_side_cm", "max"),
    mean_photos=("product_photos_qty", "mean"),
    mean_description_len=("product_description_lenght", "mean"),
)
# category of the order = category of its most expensive item
# (sort by price descending inside each order, keep the first row, then index by order_id so it aligns on join)
basket_summary["main_category"] = (items_with_products
                                   .sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True])
                                   .drop_duplicates("order_id").set_index("order_id")["category"])
# main payment type = the payment with the largest amount in each order
main_payment_type_by_order = (payments_table.sort_values(["order_id", "payment_value"], ascending=[True, False])
                              .drop_duplicates("order_id").set_index("order_id")["payment_type"]
                              .rename("main_payment_type"))
population = population.join(basket_summary, on="order_id").join(main_payment_type_by_order, on="order_id")

# ---------- 3.5 GEOGRAPHY ----------
# main seller = seller of the most expensive item of each order
main_seller_items = (order_items_table
                     .sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True])
                     .drop_duplicates("order_id")[["order_id", "seller_id"]])
sellers_with_location = sellers_table.merge(geo_zip_table, left_on="seller_zip_code_prefix", right_on="zip_prefix",
                                            how="left", validate="many_to_one")
main_seller_per_order = main_seller_items.merge(sellers_with_location[["seller_id", "seller_state"]],
                                                on="seller_id", how="left", validate="many_to_one")
population = population.merge(main_seller_per_order[["order_id", "seller_state"]], on="order_id",
                              how="left", validate="one_to_one")

# SAME STATE: 1 if seller and customer are in the same state, 0 otherwise.
population["same_state"] = (population["seller_state"] == population["customer_state"]).astype(int)

# APPROXIMATE CUSTOMER-SELLER DISTANCE: mean_distance_km is the Haversine distance computed in point 2.
# Here it is turned into the speed the seller would need to keep the promise.
# clip(lower=1) avoids dividing by zero or by a negative number of days.
population["km_per_promised_day"] = population["mean_distance_km"] / population["promised_days"].clip(lower=1)

# ---------- 3.6 SELLER HISTORY: only events that happened strictly BEFORE prediction_time ----------
def past_events_summary(queries, event_rows, key):
    """For each query row (key, t): count and sum of the past event values with the same key.
    event_rows: columns [key, time, value]. merge_asof + allow_exact_matches=False = strictly before t."""
    events_sorted = event_rows.dropna(subset=["time", "value"]).sort_values("time").copy()
    # running totals inside each key, in time order: the row holds the total up to and including itself
    grouped_values = events_sorted.groupby(key)["value"]
    events_sorted["cum_sum"] = grouped_values.cumsum()
    events_sorted["cum_n"] = grouped_values.cumcount() + 1
    query_rows = queries[[key, "t"]].copy()
    query_rows["original_row_position"] = np.arange(len(query_rows))   # remember the original order
    # take, for each query, the last event strictly before its time (allow_exact_matches=False)
    merged_result = pd.merge_asof(query_rows.sort_values("t"),
                                  events_sorted[[key, "time", "cum_sum", "cum_n"]],
                                  left_on="t", right_on="time", by=key,
                                  direction="backward", allow_exact_matches=False
                                  ).sort_values("original_row_position")
    return merged_result["cum_n"].fillna(0).to_numpy(), merged_result["cum_sum"].fillna(0).to_numpy()

def event_table(time_column, value_column, key="seller_id", frame=None):
    """Pick the event columns needed by past_events_summary, renamed to time / value.
    If no frame is given, the events come from order_seller_pairs (the default of the original script)."""
    if frame is None:
        frame = order_seller_pairs
    return frame[[key, time_column, value_column]].rename(columns={time_column: "time", value_column: "value"})

# one row per (order, seller): this is both the list of queries and the source of events
order_seller_pairs = (order_items_table.groupby(["order_id", "seller_id"], as_index=False)
                      .agg(limit=("shipping_limit_date", "min"))
                      .merge(population[["order_id", "order_approved_at", "order_delivered_carrier_date", "y_late",
                                         "late_known_at", "y_low", "low_known_at"]],
                             on="order_id", how="inner", validate="many_to_one"))
order_seller_pairs["limit"] = pd.to_datetime(order_seller_pairs["limit"]).astype("datetime64[ns]")
order_seller_pairs["t"] = order_seller_pairs["order_approved_at"]
order_seller_pairs["one"] = 1.0
# SHIPPING TIMES: when the seller actually handed the order to the carrier, as known at prediction time.
# A carrier date earlier than the approval (data anomaly) is moved to the approval; a missing one stays missing.
# These are events: past_events_summary later uses only those that happened before each prediction_time.
carrier_date = order_seller_pairs["order_delivered_carrier_date"]
order_seller_pairs["shipped_at"] = carrier_date.where(carrier_date.isna() | (carrier_date >= order_seller_pairs["t"]),
                                                      order_seller_pairs["t"])
order_seller_pairs["handover_late"] = (carrier_date > order_seller_pairs["limit"]).astype(float).where(carrier_date.notna())
order_seller_pairs["handling_d"] = (order_seller_pairs["shipped_at"] - order_seller_pairs["t"]) / ONE_DAY

# SELLER HISTORY, step 1: counts and sums of past outcomes, per seller.
def global_average(frame, time_column, value_column, source):
    """Average of the outcome over all orders known before each row's time: prior for sellers with little history."""
    count_past, sum_past = past_events_summary(frame, event_table(time_column, value_column, "all", source), "all")
    return np.where(count_past > 0, sum_past / np.maximum(count_past, 1), 0.0)

# all sellers share the constant key "all" on the global average
order_seller_pairs["all"] = 0
population["all"] = 0
population["t"] = population["order_approved_at"]

# SELLER HISTORY, step 2: smoothed rates. PRIOR_WEIGHT = 20 means a seller with 20 past orders
# weighs as much as the global average. This stops sellers with 1 or 2 orders from getting extreme rates.
PRIOR_WEIGHT = 20
for outcome_name, time_column, value_column in [("late", "late_known_at", "y_late"),
                                                ("low", "low_known_at", "y_low"),
                                                ("handover_late", "shipped_at", "handover_late")]:
    count_past, sum_past = past_events_summary(order_seller_pairs, event_table(time_column, value_column), "seller_id")
    prior_rate = global_average(order_seller_pairs, time_column, value_column, order_seller_pairs)
    order_seller_pairs[f"seller_{outcome_name}_rate"] = (sum_past + PRIOR_WEIGHT * prior_rate) / (count_past + PRIOR_WEIGHT)

# SELLER HISTORY, step 3: experience and speed.
order_seller_pairs["seller_n_past_orders"], _ = past_events_summary(order_seller_pairs, event_table("t", "one"), "seller_id")
count_handling, sum_handling = past_events_summary(order_seller_pairs, event_table("shipped_at", "handling_d"), "seller_id")
order_seller_pairs["seller_mean_handling_days"] = np.where(count_handling > 0,
                                                           sum_handling / np.maximum(count_handling, 1), np.nan)

# SELLER HISTORY, step 4: backlog = orders the seller has open at prediction_time.
# An order is open from approval until it is shipped, or for at most 30 days.
order_seller_pairs["closed_at"] = (order_seller_pairs["shipped_at"].fillna(order_seller_pairs["t"] + 30 * ONE_DAY)
                                   .clip(upper=order_seller_pairs["t"] + 30 * ONE_DAY))
opened_count, _ = past_events_summary(order_seller_pairs, event_table("t", "one"), "seller_id")
closed_count, _ = past_events_summary(order_seller_pairs, event_table("closed_at", "one"), "seller_id")
order_seller_pairs["seller_backlog"] = opened_count - closed_count

# multi-seller orders: keep the riskiest / least experienced seller of each order
seller_features_per_order = order_seller_pairs.groupby("order_id").agg(
    seller_late_rate=("seller_late_rate", "max"),
    seller_low_rate=("seller_low_rate", "max"),
    seller_handover_late_rate=("seller_handover_late_rate", "max"),
    seller_mean_handling_days=("seller_mean_handling_days", "max"),
    seller_n_past_orders=("seller_n_past_orders", "min"),
    seller_backlog=("seller_backlog", "max"),
)
population = population.join(seller_features_per_order, on="order_id")

# PLATFORM STATE: what happened in the last 30 days (congestion, strikes, peaks).
def last_window_summary(frame, time_column, value_column, days=30):
    """Count and sum of events in the window [t - days, t), computed as 'up to t' minus 'up to t - days'."""
    event_rows = event_table(time_column, value_column, "all", frame)
    count_now, sum_now = past_events_summary(population, event_rows, "all")
    count_before_window, sum_before_window = past_events_summary(
        population.assign(t=population["t"] - days * ONE_DAY), event_rows, "all")
    return count_now - count_before_window, sum_now - sum_before_window

population["one"] = 1.0
count_last_30d, sum_last_30d = last_window_summary(population, "late_known_at", "y_late")
population["recent_late_rate_30d"] = np.where(count_last_30d > 0, sum_last_30d / np.maximum(count_last_30d, 1), np.nan)
population["orders_last_7d"], _ = last_window_summary(population, "t", "one", days=7)

# same as above, restricted to the customer's state
count_now_state, sum_now_state = past_events_summary(
    population, event_table("late_known_at", "y_late", "customer_state", population), "customer_state")
count_before_state, sum_before_state = past_events_summary(
    population.assign(t=population["t"] - 30 * ONE_DAY),
    event_table("late_known_at", "y_late", "customer_state", population), "customer_state")
count_last_30d_state = count_now_state - count_before_state
sum_last_30d_state = sum_now_state - sum_before_state
population["state_late_rate_30d"] = ((sum_last_30d_state + PRIOR_WEIGHT * population["recent_late_rate_30d"].fillna(0))
                                     / (count_last_30d_state + PRIOR_WEIGHT))

# ---------- 3.7 FEATURE LIST ----------
# (name, kind, group, meaning): the features the model uses, computed or taken from order_level_enriched.csv
FEATURES = [
    ("promised_days", "num", "promise", "days from approval to promised date"),
    ("shipping_window_days", "num", "promise", "days from approval to seller shipping deadline"),
    ("carrier_window_days", "num", "promise", "days from shipping deadline to promised date"),
    ("approval_hours", "num", "time", "hours from purchase to approval"),
    ("approval_month", "num", "time", "month of approval (seasonality)"),
    ("approval_weekday", "num", "time", "weekday of approval"),
    ("approval_hour", "num", "time", "hour of approval"),
    ("is_weekend", "num", "time", "approved on Saturday or Sunday"),
    ("is_nov_dec", "num", "time", "peak season"),
    ("n_items", "num", "basket", "items in the order"),
    ("n_products", "num", "basket", "distinct products"),
    ("n_sellers", "num", "basket", "distinct sellers"),
    ("n_categories", "num", "basket", "distinct categories"),
    ("total_price", "num", "basket", "sum of item prices"),
    ("total_freight", "num", "basket", "sum of freight"),
    ("freight_ratio", "num", "basket", "freight / price"),
    ("max_item_price", "num", "basket", "most expensive item"),
    ("max_installments", "num", "payment", "maximum installments"),
    ("n_payment_types", "num", "payment", "distinct payment types"),
    ("main_payment_type", "cat", "payment", "type with the largest amount"),
    ("total_weight_g", "num", "product", "total weight"),
    ("total_volume_l", "num", "product", "total volume"),
    ("max_side_cm", "num", "product", "longest side among items"),
    ("mean_photos", "num", "product", "mean number of listing photos"),
    ("mean_description_len", "num", "product", "mean description length"),
    ("main_category", "cat", "product", "category of the most expensive item"),
    ("mean_distance_km", "num", "geography", "customer-seller great-circle distance"),
    ("km_per_promised_day", "num", "geography", "speed required to keep the promise"),
    ("same_state", "num", "geography", "seller and customer in the same state"),
    ("customer_state", "cat", "geography", "customer state"),
    ("seller_state", "cat", "geography", "state of the main seller"),
    ("seller_n_past_orders", "num", "seller history", "orders approved before t"),
    ("seller_late_rate", "num", "seller history", "smoothed late rate, outcomes known before t"),
    ("seller_low_rate", "num", "seller history", "smoothed low-review rate, reviews before t"),
    ("seller_handover_late_rate", "num", "seller history", "smoothed rate of missed shipping deadlines"),
    ("seller_mean_handling_days", "num", "seller history", "mean approval-to-carrier days before t"),
    ("seller_backlog", "num", "seller history", "open orders of the seller at t"),
    ("recent_late_rate_30d", "num", "platform state", "late rate of outcomes known in the last 30 days"),
    ("state_late_rate_30d", "num", "platform state", "same, for the customer state (smoothed)"),
    ("orders_last_7d", "num", "platform state", "orders approved in the previous 7 days"),
]
feature_dictionary_table = pd.DataFrame(FEATURES, columns=["feature", "kind", "group", "meaning"])
assert feature_dictionary_table["feature"].is_unique

# ---------- 3.7b DATA DICTIONARY: when each column becomes known, and whether the model uses it ----------
# Classification of the raw columns of order_level_enriched.csv (the same sets that point 2 used to hold)
IDENTIFIER = {"order_id", "customer_id", "customer_unique_id"}
TARGET = {"is_late", "delay_days", "review_score"}
POST_DELIVERY = {"order_status", "delivery_days", "transit_days", "handling_days",
                 "order_delivered_carrier_date", "order_delivered_customer_date",
                 "review_answer_timestamp", "n_reviews"}
AT_APPROVAL = {"order_approved_at", "approval_hours", "first_shipping_limit", "last_shipping_limit"}

def time_status_of(column_name):
    # the moment at which the value becomes known
    if column_name in IDENTIFIER:
        return "identifier"
    if column_name in TARGET:
        return "target"
    if column_name in POST_DELIVERY:
        return "post_delivery"
    if column_name in AT_APPROVAL:
        return "at_approval"
    return "known_at_purchase"   # default: everything else is known when the order is placed

# one row per raw column of order_level_enriched.csv
raw_dictionary = pd.DataFrame({"name": orders_table.columns})
raw_dictionary["time_status"] = raw_dictionary["name"].map(time_status_of)
raw_dictionary = raw_dictionary.merge(feature_dictionary_table.rename(columns={"feature": "name"}),
                                      on="name", how="left")   # adds kind, group, meaning where they exist
feature_names = set(feature_dictionary_table["feature"])
raw_dictionary["use"] = np.where(raw_dictionary["name"].isin(feature_names), "feature", "not_used")

# one row per feature computed in this script (not present in order_level_enriched.csv)
# they are all computed at prediction_time, so their time_status is at_approval
computed_dictionary = (feature_dictionary_table[~feature_dictionary_table["feature"].isin(orders_table.columns)]
                       .rename(columns={"feature": "name"})
                       .assign(time_status="at_approval", use="feature"))

data_dictionary = pd.concat([raw_dictionary, computed_dictionary], ignore_index=True)
assert data_dictionary["name"].is_unique

# LEAKAGE CHECK, driven by the dictionary: every feature must be known at purchase or at approval
used_features = data_dictionary[data_dictionary["use"] == "feature"]
leaking = used_features[~used_features["time_status"].isin(["known_at_purchase", "at_approval"])]
assert leaking.empty, f"leakage: features known only later: {leaking['name'].tolist()}"

data_dictionary.to_csv(BASE_DIR / "data_dictionary.csv", index=False)
feature_dictionary_table.to_csv(BASE_DIR / "feature_dictionary.csv", index=False)
# the model features: the rows of the dictionary marked as "feature"
model_feature_names = data_dictionary.loc[data_dictionary["use"] == "feature", "name"].tolist()

# ---------- 3.8 EXPORT ----------
# handling_days / transit_days are exported ONLY for the leakage demonstration of point 5
COLUMNS_TO_KEEP = ["order_id", "order_approved_at", "y_late", "y_low", "late_known_at", "low_known_at",
                   "order_status", "region", "handling_days", "transit_days"]
model_table = (population[COLUMNS_TO_KEEP + model_feature_names]
               .sort_values(["order_approved_at", "order_id"]))
assert model_table["order_id"].is_unique
model_table.to_csv(BASE_DIR / "model_table.csv", index=False)

print(f"saved model_table.csv: {model_table.shape} | features: {len(model_feature_names)}")
print(f"late: {model_table['y_late'].mean():.2%} of {model_table['y_late'].notna().sum()} labelled | "
      f"low review: {model_table['y_low'].mean():.2%} of {model_table['y_low'].notna().sum()} labelled")
print("missing values (top 8):")
print(model_table[model_feature_names].isna().mean().sort_values(ascending=False).head(8).round(4).to_string())

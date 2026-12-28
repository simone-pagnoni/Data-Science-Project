# ======================================================================
# POINT 3 - FEATURE ENGINEERING AT ORDER APPROVAL
# input : order_level_enriched.csv, geo_zip.csv 
#         archive/ items, products, sellers, payments, translation
# output: model_table.csv        one row per approved order with items:
#                                keys, features, targets, label timestamps
#         feature_dictionary.csv feature name, kind, group, meaning
#         (no charts, so there is no 3_output/ folder)
# ======================================================================
# GOLDEN RULE: every feature of an order must be computable at t = order_approved_at.
from pathlib import Path
        
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "archive"
ORDERS_FILE = BASE_DIR / "order_level_enriched.csv"
GEO_FILE = BASE_DIR / "geo_zip.csv"
DAY = pd.Timedelta(days=1)

# ---------- 3.0 LOAD ----------
DATE_COLS = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
             "order_delivered_customer_date", "order_estimated_delivery_date",
             "first_shipping_limit", "last_shipping_limit", "review_answer_timestamp"]
orders = pd.read_csv(ORDERS_FILE, parse_dates=DATE_COLS)
for c in DATE_COLS:                                   # merge_asof needs one common datetime unit
    orders[c] = orders[c].astype("datetime64[ns]")

items = pd.read_csv(DATA_DIR / "olist_order_items_dataset.csv")
products = pd.read_csv(DATA_DIR / "olist_products_dataset.csv")
sellers = pd.read_csv(DATA_DIR / "olist_sellers_dataset.csv")
payments = pd.read_csv(DATA_DIR / "olist_order_payments_dataset.csv")
translations = pd.read_csv(DATA_DIR / "product_category_name_translation.csv", encoding="utf-8-sig")
geo = pd.read_csv(GEO_FILE)

# ---------- 3.1 POPULATION ----------
# Only conditions that are known at approval: approved, with items, promise not already expired.
# We do NOT filter on order_status: at approval nobody knows if the order will be canceled.
pop = orders[orders["order_approved_at"].notna() & orders["n_items"].notna()].copy()
pop = pop[pop["order_approved_at"] < pop["order_estimated_delivery_date"] + DAY]
pop = pop[~(pop["order_delivered_customer_date"] <= pop["order_approved_at"])]   # data anomaly
print(f"population: {len(pop)} of {len(orders)} orders")

# ---------- 3.2 TARGETS and the moment in which each one becomes known ----------
delivered = (pop["order_status"] == "delivered") & pop["order_delivered_customer_date"].notna()
pop["y_late"] = pop["is_late"].where(delivered)                         # NaN = no label
pop["y_low"] = (pop["review_score"] <= 2).astype(float).where(pop["review_score"].notna())
# A late order is known to be late as soon as the promised day is over,
# an on-time order only when it is delivered.
pop["late_known_at"] = pop["order_delivered_customer_date"].where(
    pop["y_late"] != 1, pop["order_estimated_delivery_date"] + DAY).where(delivered)
pop["low_known_at"] = pop["review_answer_timestamp"]

# ---------- 3.3 TIME, PROMISE AND SEASON ----------
t = pop["order_approved_at"]
pop["promised_days"] = (pop["order_estimated_delivery_date"] - t) / DAY       # time left from approval
pop["shipping_window_days"] = (pop["last_shipping_limit"] - t) / DAY          # time given to the seller
pop["carrier_window_days"] = (pop["order_estimated_delivery_date"] - pop["last_shipping_limit"]) / DAY
pop["approval_month"] = t.dt.month
pop["approval_weekday"] = t.dt.dayofweek
pop["approval_hour"] = t.dt.hour
pop["is_weekend"] = (t.dt.dayofweek >= 5).astype(int)
pop["is_nov_dec"] = t.dt.month.isin([11, 12]).astype(int)                     # Black Friday / Christmas

# ---------- 3.4 BASKET AND PRODUCTS ----------
prod = products.merge(translations, on="product_category_name", how="left", validate="many_to_one")
prod["category"] = prod["product_category_name_english"].fillna("unknown")
prod["volume_l"] = (prod["product_length_cm"] * prod["product_height_cm"] * prod["product_width_cm"]) / 1000
prod["max_side_cm"] = prod[["product_length_cm", "product_height_cm", "product_width_cm"]].max(axis=1)
it = items.merge(prod[["product_id", "category", "product_weight_g", "volume_l", "max_side_cm",
                       "product_photos_qty", "product_description_lenght"]],
                 on="product_id", how="left", validate="many_to_one")
basket = it.groupby("order_id").agg(
    max_item_price=("price", "max"),
    total_weight_g=("product_weight_g", lambda s: s.sum(min_count=1)),
    total_volume_l=("volume_l", lambda s: s.sum(min_count=1)),
    max_side_cm=("max_side_cm", "max"),
    mean_photos=("product_photos_qty", "mean"),
    mean_description_len=("product_description_lenght", "mean"),
)
# category of the order = category of its most expensive item
basket["main_category"] = (it.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True])
                           .drop_duplicates("order_id").set_index("order_id")["category"])
pay_type = (payments.sort_values(["order_id", "payment_value"], ascending=[True, False])
            .drop_duplicates("order_id").set_index("order_id")["payment_type"].rename("main_payment_type"))
pop = pop.join(basket, on="order_id").join(pay_type, on="order_id")

# ---------- 3.5 GEOGRAPHY ----------
# main seller = seller of the most expensive item
main_seller = (items.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True])
               .drop_duplicates("order_id")[["order_id", "seller_id"]])
sel = sellers.merge(geo, left_on="seller_zip_code_prefix", right_on="zip_prefix",
                    how="left", validate="many_to_one")
main_seller = main_seller.merge(sel[["seller_id", "seller_state"]], on="seller_id",
                                how="left", validate="many_to_one")
pop = pop.merge(main_seller[["order_id", "seller_state"]], on="order_id", how="left", validate="one_to_one")
pop["same_state"] = (pop["seller_state"] == pop["customer_state"]).astype(int)
pop["km_per_promised_day"] = pop["mean_distance_km"] / pop["promised_days"].clip(lower=1)

# ---------- 3.6 HISTORY: only events that happened strictly BEFORE t ----------
def history(queries, events, key):
    """For each query row (key, t): count and sum of the past event values with the same key.
    events: columns [key, time, value]. merge_asof + allow_exact_matches=False = strictly before t."""
    ev = events.dropna(subset=["time", "value"]).sort_values("time").copy()
    g = ev.groupby(key)["value"]
    ev["cum_sum"] = g.cumsum()
    ev["cum_n"] = g.cumcount() + 1
    q = queries[[key, "t"]].copy()
    q["_row"] = np.arange(len(q))
    res = pd.merge_asof(q.sort_values("t"), ev[[key, "time", "cum_sum", "cum_n"]],
                        left_on="t", right_on="time", by=key,
                        direction="backward", allow_exact_matches=False).sort_values("_row")
    return res["cum_n"].fillna(0).to_numpy(), res["cum_sum"].fillna(0).to_numpy()

# one row per (order, seller): this is both the list of queries and the source of events
os_ = (items.groupby(["order_id", "seller_id"], as_index=False)
       .agg(limit=("shipping_limit_date", "min"))
       .merge(pop[["order_id", "order_approved_at", "order_delivered_carrier_date", "y_late",
                   "late_known_at", "y_low", "low_known_at"]],
              on="order_id", how="inner", validate="many_to_one"))
os_["limit"] = pd.to_datetime(os_["limit"]).astype("datetime64[ns]")
os_["t"] = os_["order_approved_at"]
os_["one"] = 1.0
carrier = os_["order_delivered_carrier_date"]
os_["shipped_at"] = carrier.where(carrier.isna() | (carrier >= os_["t"]), os_["t"])
os_["handover_late"] = (carrier > os_["limit"]).astype(float).where(carrier.notna())
os_["handling_d"] = (os_["shipped_at"] - os_["t"]) / DAY

def events(time_col, value_col, key="seller_id", frame=os_):
    return frame[[key, time_col, value_col]].rename(columns={time_col: "time", value_col: "value"})

# global rate known at t: used as prior for sellers with little history
os_["all"] = 0
pop["all"] = 0
pop["t"] = pop["order_approved_at"]

def global_rate(frame, time_col, value_col, source):
    n, s = history(frame, events(time_col, value_col, "all", source), "all")
    return np.where(n > 0, s / np.maximum(n, 1), 0.0)

PRIOR_WEIGHT = 20          # a seller with 20 past orders weighs as much as the global average
for name, time_col, value_col in [("late", "late_known_at", "y_late"),
                                  ("low", "low_known_at", "y_low"),
                                  ("handover_late", "shipped_at", "handover_late")]:
    n, s = history(os_, events(time_col, value_col), "seller_id")
    prior = global_rate(os_, time_col, value_col, os_)
    os_[f"seller_{name}_rate"] = (s + PRIOR_WEIGHT * prior) / (n + PRIOR_WEIGHT)

os_["seller_n_past_orders"], _ = history(os_, events("t", "one"), "seller_id")
n_h, s_h = history(os_, events("shipped_at", "handling_d"), "seller_id")
os_["seller_mean_handling_days"] = np.where(n_h > 0, s_h / np.maximum(n_h, 1), np.nan)

# backlog = orders approved in the last 30 days and not yet given to the carrier at t
os_["closed_at"] = os_["shipped_at"].fillna(os_["t"] + 30 * DAY).clip(upper=os_["t"] + 30 * DAY)
opened, _ = history(os_, events("t", "one"), "seller_id")
closed, _ = history(os_, events("closed_at", "one"), "seller_id")
os_["seller_backlog"] = opened - closed

# multi-seller orders: keep the riskiest / least experienced seller
seller_feat = os_.groupby("order_id").agg(
    seller_late_rate=("seller_late_rate", "max"),
    seller_low_rate=("seller_low_rate", "max"),
    seller_handover_late_rate=("seller_handover_late_rate", "max"),
    seller_mean_handling_days=("seller_mean_handling_days", "max"),
    seller_n_past_orders=("seller_n_past_orders", "min"),
    seller_backlog=("seller_backlog", "max"),
)
pop = pop.join(seller_feat, on="order_id")

# platform conditions: what happened in the last 30 days (congestion, strikes, peaks)
def last_window(frame, time_col, value_col, days=30):
    ev = events(time_col, value_col, "all", frame)
    n1, s1 = history(pop, ev, "all")
    n0, s0 = history(pop.assign(t=pop["t"] - days * DAY), ev, "all")
    return n1 - n0, s1 - s0

pop["one"] = 1.0
n, s = last_window(pop, "late_known_at", "y_late")
pop["recent_late_rate_30d"] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
pop["orders_last_7d"], _ = last_window(pop, "t", "one", days=7)
# same, restricted to the customer's state
n1, s1 = history(pop, events("late_known_at", "y_late", "customer_state", pop), "customer_state")
n0, s0 = history(pop.assign(t=pop["t"] - 30 * DAY),
                 events("late_known_at", "y_late", "customer_state", pop), "customer_state")
n, s = n1 - n0, s1 - s0
pop["state_late_rate_30d"] = (s + PRIOR_WEIGHT * pop["recent_late_rate_30d"].fillna(0)) / (n + PRIOR_WEIGHT)

# ---------- 3.7 FEATURE DICTIONARY ----------
# (name, kind, group, meaning)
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
fd = pd.DataFrame(FEATURES, columns=["feature", "kind", "group", "meaning"])
assert fd["feature"].is_unique
FORBIDDEN = {"is_late", "delay_days", "review_score", "delivery_days", "transit_days", "handling_days",
             "order_status", "order_delivered_carrier_date", "order_delivered_customer_date",
             "review_answer_timestamp", "n_reviews"}
assert not FORBIDDEN & set(fd["feature"]), "leakage: forbidden column among the features"

# ---------- 3.8 EXPORT ----------
# handling_days / transit_days are exported ONLY for the leakage demonstration of point 5
KEEP = ["order_id", "order_approved_at", "y_late", "y_low", "late_known_at", "low_known_at",
        "order_status", "region", "handling_days", "transit_days"]
out = pop[KEEP + fd["feature"].tolist()].sort_values(["order_approved_at", "order_id"])
assert out["order_id"].is_unique
out.to_csv("model_table.csv", index=False)
fd.to_csv("feature_dictionary.csv", index=False)

print(f"saved model_table.csv: {out.shape} | features: {len(fd)}")
print(f"late: {out['y_late'].mean():.2%} of {out['y_late'].notna().sum()} labelled | "
      f"low review: {out['y_low'].mean():.2%} of {out['y_low'].notna().sum()} labelled")
print("missing values (top 8):")
print(out[fd["feature"]].isna().mean().sort_values(ascending=False).head(8).round(4).to_string())
# ======================================================================
# POINT 2 - EXPLORATION AND VISUALIZATION
# input : order_level.csv (point 1, current folder)
#         original Olist files (archive/ folder)
# output: charts saved in 2_output/
# ======================================================================
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save charts without opening windows
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---------- 0. PATHS ----------
ORDER_FILE = Path("order_level.csv")          # saved by point 1, in the current folder
DATA_DIR = Path("archive")                    # the nine original Olist files
OUT_DIR = Path("2_output")                    # charts are saved here
OUT_DIR.mkdir(exist_ok=True)

def save_fig(name):
    # saves the current figure to 2_output/ and frees its memory
    plt.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close()

# ---------- 2.0 LOAD ----------
# dates are saved as text in the CSV, so every datetime column is parsed again here
DATE_COLS = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
             "order_delivered_customer_date", "order_estimated_delivery_date",
             "first_shipping_limit", "last_shipping_limit", "review_answer_timestamp"]
order_level = pd.read_csv(ORDER_FILE, parse_dates=DATE_COLS)

items = pd.read_csv(DATA_DIR / "olist_order_items_dataset.csv", parse_dates=["shipping_limit_date"])
sellers = pd.read_csv(DATA_DIR / "olist_sellers_dataset.csv")
products = pd.read_csv(DATA_DIR / "olist_products_dataset.csv")
translations = pd.read_csv(DATA_DIR / "product_category_name_translation.csv", encoding="utf-8-sig")
geolocation = pd.read_csv(DATA_DIR / "olist_geolocation_dataset.csv")

# plot style: blue = volume / neutral, orange = problems (late, low score)
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
BLUE_CMAP = LinearSegmentedColormap.from_list("blue_seq", ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
ORANGE_CMAP = LinearSegmentedColormap.from_list("orange_seq", ["#fbc9a8", "#f47230", "#b34a14", "#6e2c0a"])
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.titlecolor": "#191919", "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.grid": True, "grid.color": "#e7e7e7",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 9,
})

# ---------- 2.1 DELIVERY METRICS (NaN when the order is not delivered) ----------
def days_between(later, earlier):
    return (order_level[later] - order_level[earlier]).dt.total_seconds() / 86400       # seconds in a day

order_level["delivery_days"] = days_between("order_delivered_customer_date", "order_purchase_timestamp")
order_level["estimated_days"] = days_between("order_estimated_delivery_date", "order_purchase_timestamp")
# the promised timestamp is always 00:00, so lateness is measured in calendar days
order_level["delay_days"] = (order_level["order_delivered_customer_date"].dt.normalize() - order_level["order_estimated_delivery_date"]).dt.days
order_level["is_late"] = (order_level["delay_days"] > 0).astype(float).where(order_level["delay_days"].notna())
order_level["approval_hours"] = days_between("order_approved_at", "order_purchase_timestamp") * 24
order_level["handling_days"] = days_between("order_delivered_carrier_date", "order_approved_at")
order_level["transit_days"] = days_between("order_delivered_customer_date", "order_delivered_carrier_date")
order_level["freight_ratio"] = (order_level["total_freight"] / order_level["total_price"]).replace([np.inf, -np.inf], np.nan)
order_level["purchase_month"] = order_level["order_purchase_timestamp"].dt.to_period("M")

# ---------- 2.2 GEOLOCATION: one coordinate per zip, then distance ----------
# geolocation has many points per zip prefix: we keep one per zip (median), otherwise joins multiply rows
in_brazil = (geolocation["geolocation_lat"].between(-34, 6) & geolocation["geolocation_lng"].between(-74, -34))     # rectangle filter around brasil
print("[geolocation] rows:", len(geolocation), "| outside Brazil, dropped:", (~in_brazil).sum())
geo_zip = (geolocation[in_brazil].groupby("geolocation_zip_code_prefix")
           .agg(lat=("geolocation_lat", "median"), lng=("geolocation_lng", "median")).reset_index())
assert geo_zip["geolocation_zip_code_prefix"].is_unique
print("zip prefixes with a coordinate:", len(geo_zip))

# Save the per-zip coordinates as their own file, so the next points can reuse them
# without re-running the geolocation cleaning
geo_zip_out = geo_zip.reset_index()[["geolocation_zip_code_prefix", "lat", "lng"]]
geo_zip_out.columns = ["zip_prefix", "lat", "lng"]
geo_zip_out.to_csv("geo_zip.csv", index=False)

n_before = len(order_level)
order_level = order_level.merge(
    geo_zip.rename(columns={"geolocation_zip_code_prefix": "customer_zip_code_prefix",
                            "lat": "customer_lat", "lng": "customer_lng"}),
    on="customer_zip_code_prefix", how="left", validate="many_to_one")
sellers_geo = sellers.merge(
    geo_zip.rename(columns={"geolocation_zip_code_prefix": "seller_zip_code_prefix",
                            "lat": "seller_lat", "lng": "seller_lng"}),
    on="seller_zip_code_prefix", how="left", validate="many_to_one")
assert len(order_level) == n_before
print("orders without customer coordinates:", order_level["customer_lat"].isna().sum())
print("sellers without coordinates:", sellers_geo["seller_lat"].isna().sum())

def haversine_km(lat1, lng1, lat2, lng2):
    # great-circle distance on a sphere of radius 6371 km, formula ready to use
    lat1, lng1, lat2, lng2 = (np.radians(v) for v in (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))

# distance per item (each item has its own seller), then averaged per order
items_geo = (items[["order_id", "seller_id"]]
             .merge(sellers_geo[["seller_id", "seller_lat", "seller_lng"]], on="seller_id", how="left", validate="many_to_one")
             .merge(order_level[["order_id", "customer_lat", "customer_lng"]], on="order_id", how="left", validate="many_to_one"))
items_geo["distance_km"] = haversine_km(items_geo["customer_lat"], items_geo["customer_lng"], items_geo["seller_lat"], items_geo["seller_lng"])
distance_summary = items_geo.groupby("order_id").agg(mean_distance_km=("distance_km", "mean")).reset_index()
order_level = order_level.merge(distance_summary, on="order_id", how="left", validate="one_to_one")
assert len(order_level) == n_before
print("orders with a distance:", order_level["mean_distance_km"].notna().sum())

# ---------- 2.3 DELIVERED ORDERS: population for every delivery analysis ----------
is_delivered = (order_level["order_status"] == "delivered") & order_level["order_delivered_customer_date"].notna()
delivered = order_level[is_delivered].copy()
print("[delivered orders analysed]:", len(delivered), "of", len(order_level))

# ---------- 2.4 DELIVERY PERFORMANCE ----------
late_by_timestamp = (delivered["order_delivered_customer_date"] > delivered["order_estimated_delivery_date"]).mean()
print(f"late rate by calendar day: {delivered['is_late'].mean():.2%} | by exact timestamp: {late_by_timestamp:.2%}")
print(delivered[["delivery_days", "estimated_days", "delay_days"]].describe().round(1).to_string())
print("orders with carrier date before approval date:", (delivered["handling_days"] < 0).sum())
stage_days = pd.Series({
    "seller handling": delivered["handling_days"].median(),
    "carrier transit": delivered["transit_days"].median()})
print("median days per stage:\n", stage_days.round(2).to_string())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
bins = np.arange(0, 61, 2)
axes[0].hist(delivered["estimated_days"].clip(upper=60), bins=bins, color=GREY, alpha=0.7, label="promised")
axes[0].hist(delivered["delivery_days"].clip(upper=60), bins=bins, color=BLUE, alpha=0.8, label="actual")
axes[0].set(title="Days from purchase to delivery", xlabel="days (capped at 60)", ylabel="orders")
axes[0].legend(frameon=False)
counts, edges = np.histogram(delivered["delay_days"].clip(-30, 30), bins=np.arange(-30, 32))
axes[1].bar(edges[:-1], counts, width=0.9, align="edge", color=[ORANGE if e > 0 else BLUE for e in edges[:-1]])
axes[1].set(title=f"Delay vs promise: {delivered['is_late'].mean():.1%} late",
            xlabel="days after promised date (negative = early)", ylabel="orders")
axes[2].barh(stage_days.index, stage_days.values, color=BLUE, height=0.5)
for i, v in enumerate(stage_days.values):
    axes[2].text(v, i, f" {v:.1f}", va="center", color="#191919")
axes[2].set(title="Median days per stage", xlabel="days")
axes[2].invert_yaxis()
plt.tight_layout()
save_fig("01_delivery_performance.png")

# ---------- 2.5 FREIGHT COST ----------
print("\n[freight]")
print(delivered[["total_freight", "total_price", "freight_ratio"]].describe().round(2).to_string())
freight_by_state = (delivered.groupby("customer_state")
                    .agg(n_orders=("order_id", "count"), median_freight=("total_freight", "median"),
                         median_ratio=("freight_ratio", "median"))
                    .sort_values("median_freight"))
print(freight_by_state.round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
axes[0].hist(delivered["freight_ratio"].dropna().clip(upper=1.5), bins=40, color=BLUE)
axes[0].set(title="Freight as a share of the item price", xlabel="freight / price (capped at 1.5)", ylabel="orders")
axes[1].barh(freight_by_state.index, freight_by_state["median_freight"], color=BLUE, height=0.7)
axes[1].set(title="Median freight per order by customer state", xlabel="freight (BRL)")
plt.tight_layout()
save_fig("02_freight_cost.png")

# ---------- 2.6 REVIEW SCORES ----------
reviewed = delivered[delivered["review_score"].notna()].copy()
score_share = reviewed["review_score"].value_counts(normalize=True).sort_index() * 100
delay_bucket = pd.cut(reviewed["delay_days"], bins=[-np.inf, -8, 0, 3, 7, np.inf],
                      labels=["8+ early", "0-7 early", "1-3 late", "4-7 late", "8+ late"])
by_delay = (reviewed.groupby(delay_bucket, observed=True)
            .agg(n_orders=("order_id", "count"), mean_score=("review_score", "mean"),
                 low_score_share=("review_score", lambda s: (s <= 2).mean() * 100)))
print("\n[review scores] share per score (%):\n", score_share.round(1).to_string())
print(by_delay.round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(score_share.index.astype(int), score_share.values, color=BLUE)
for x, v in zip(score_share.index.astype(int), score_share.values):
    axes[0].text(x, v, f"{v:.0f}%", ha="center", va="bottom", color="#191919")
axes[0].set(title="Review score distribution", xlabel="score", ylabel="% of orders")
axes[1].bar(by_delay.index.astype(str), by_delay["low_score_share"],
            color=[BLUE if "early" in label else ORANGE for label in by_delay.index.astype(str)])
for i, v in enumerate(by_delay["low_score_share"]):
    axes[1].text(i, v, f"{v:.0f}%", ha="center", va="bottom", color="#191919")
axes[1].set(title="Low scores (1-2) by delivery delay", xlabel="days vs promised date",
            ylabel="% of orders with score <= 2")
plt.tight_layout()
save_fig("03_review_scores.png")

# ---------- 2.7 PRODUCT CATEGORIES (item level, outcome from the order) ----------
items_cat = (items[["order_id", "product_id", "price", "freight_value"]]
             .merge(products[["product_id", "product_category_name"]], on="product_id", how="left", validate="many_to_one")
             .merge(translations, on="product_category_name", how="left", validate="many_to_one")
             .merge(delivered[["order_id", "is_late", "review_score"]], on="order_id", how="inner", validate="many_to_one"))
items_cat["category"] = items_cat["product_category_name_english"].fillna("unknown")
category_stats = (items_cat.groupby("category")
                  .agg(n_items=("order_id", "count"), revenue=("price", "sum"), mean_freight=("freight_value", "mean"),
                       late_rate=("is_late", "mean"), mean_review=("review_score", "mean")))
top_categories = category_stats.sort_values("n_items", ascending=False).head(15)
print("\n[top 15 categories by items sold]")
print(top_categories.round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
axes[0].barh(top_categories.index, top_categories["late_rate"] * 100, color=ORANGE, height=0.7)
axes[0].axvline(delivered["is_late"].mean() * 100, color="#666666", linestyle="--", linewidth=1)
axes[0].set(title="Late rate (dashed = all orders)", xlabel="% late")
axes[1].barh(top_categories.index, top_categories["mean_review"], color=BLUE, height=0.7)
axes[1].axvline(reviewed["review_score"].mean(), color="#666666", linestyle="--", linewidth=1)
axes[1].set(title="Mean review score (dashed = all orders)", xlabel="score", xlim=(3, 5))
axes[0].invert_yaxis()
plt.tight_layout()
save_fig("04_product_categories.png")

# ---------- 2.8 SELLERS ----------
items_sell = (items[["order_id", "seller_id", "price", "shipping_limit_date"]]
              .merge(delivered[["order_id", "is_late", "review_score", "order_delivered_carrier_date"]],
                     on="order_id", how="inner", validate="many_to_one"))
# handover is late when the carrier collected the parcel after the seller's deadline
items_sell["handover_late"] = ((items_sell["order_delivered_carrier_date"] > items_sell["shipping_limit_date"])
                               .astype(float).where(items_sell["order_delivered_carrier_date"].notna()))
seller_stats = (items_sell.groupby("seller_id")
                .agg(n_orders=("order_id", "nunique"), revenue=("price", "sum"), late_rate=("is_late", "mean"),
                     handover_late_rate=("handover_late", "mean"), mean_review=("review_score", "mean"))
                .sort_values("revenue", ascending=False))
MIN_SELLER_ORDERS = 30      # below this the rates are too noisy to compare sellers
seller_active = seller_stats[seller_stats["n_orders"] >= MIN_SELLER_ORDERS]
revenue_sorted = seller_stats["revenue"].to_numpy()
cum_revenue = np.cumsum(revenue_sorted) / revenue_sorted.sum()
cum_sellers = np.arange(1, len(revenue_sorted) + 1) / len(revenue_sorted)
top10_share = cum_revenue[int(0.1 * len(revenue_sorted)) - 1]
print(f"\n[sellers] with delivered orders: {len(seller_stats)} | with >= {MIN_SELLER_ORDERS} orders: {len(seller_active)}")
print(f"top 10% of sellers = {top10_share:.1%} of revenue")
print(seller_active[["late_rate", "handover_late_rate", "mean_review"]].describe().round(3).to_string())
print(seller_active[["late_rate", "handover_late_rate", "mean_review"]].corr().round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(cum_sellers * 100, cum_revenue * 100, color=BLUE, linewidth=2)
axes[0].plot([0, 100], [0, 100], color=GREY, linestyle="--", linewidth=1)
axes[0].set(title=f"Revenue concentration: top 10% of sellers = {top10_share:.0%}",
            xlabel="% of sellers (largest first)", ylabel="% of revenue")
axes[1].scatter(seller_active["late_rate"] * 100, seller_active["mean_review"], s=14, color=BLUE, alpha=0.5, edgecolors="none")
axes[1].set(title=f"Sellers with >= {MIN_SELLER_ORDERS} orders", xlabel="late rate (%)", ylabel="mean review score")
plt.tight_layout()
save_fig("05_sellers.png")

# ---------- 2.9 REGIONAL DIFFERENCES (IBGE macro-regions) ----------
REGION = {"AC": "North", "AP": "North", "AM": "North", "PA": "North", "RO": "North", "RR": "North", "TO": "North",
          "AL": "Northeast", "BA": "Northeast", "CE": "Northeast", "MA": "Northeast", "PB": "Northeast",
          "PE": "Northeast", "PI": "Northeast", "RN": "Northeast", "SE": "Northeast",
          "DF": "Central-West", "GO": "Central-West", "MT": "Central-West", "MS": "Central-West",
          "ES": "Southeast", "MG": "Southeast", "RJ": "Southeast", "SP": "Southeast",
          "PR": "South", "RS": "South", "SC": "South"}
delivered["region"] = delivered["customer_state"].map(REGION)
agg_spec = dict(n_orders=("order_id", "count"), median_delivery_days=("delivery_days", "median"),
                late_rate=("is_late", "mean"), median_freight=("total_freight", "median"),
                low_score_share=("review_score", lambda s: (s.dropna() <= 2).mean()))
state_stats = delivered.groupby("customer_state").agg(**agg_spec).sort_values("late_rate", ascending=False)
region_stats = delivered.groupby("region").agg(**agg_spec).sort_values("late_rate", ascending=False)
print("\n[regions]\n", region_stats.round(3).to_string())
print("\n[states]\n", state_stats.round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
axes[0].barh(state_stats.index, state_stats["late_rate"] * 100, color=ORANGE, height=0.7)
axes[0].axvline(delivered["is_late"].mean() * 100, color="#666666", linestyle="--", linewidth=1)
axes[0].set(title="Late rate by customer state (dashed = Brazil)", xlabel="% late")
axes[1].barh(state_stats.index, state_stats["median_delivery_days"], color=BLUE, height=0.7)
axes[1].set(title="Median delivery days by customer state", xlabel="days")
axes[0].invert_yaxis()
plt.tight_layout()
save_fig("06_regional_differences.png")

# ---------- 2.10 TEMPORAL VISUALIZATION ----------
monthly = order_level.groupby("purchase_month").agg(n_orders=("order_id", "count"))
monthly = monthly.join(delivered.groupby("purchase_month")
                       .agg(late_rate=("is_late", "mean"), mean_review=("review_score", "mean")))
monthly = monthly.loc["2017-01":"2018-08"]      # earlier months have few orders, the last two are almost empty
print("\n[monthly]\n", monthly.round(3).to_string())
months = monthly.index.astype(str)

fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
axes[0].bar(range(len(months)), monthly["n_orders"], color=BLUE, width=0.7)
axes[0].set(title="Orders per month", ylabel="orders")
axes[1].plot(range(len(months)), monthly["late_rate"] * 100, color=ORANGE, linewidth=2, marker="o", markersize=5)
axes[1].set(title="Late rate by purchase month", ylabel="% late")
axes[2].plot(range(len(months)), monthly["mean_review"], color=BLUE, linewidth=2, marker="o", markersize=5)
axes[2].set(title="Mean review score by purchase month", ylabel="score")
axes[2].set_xticks(range(0, len(months), 2))
axes[2].set_xticklabels(months[::2], rotation=45, ha="right")
plt.tight_layout()
save_fig("07_monthly_trends.png")

purchase = order_level["order_purchase_timestamp"]
heat = (pd.crosstab(purchase.dt.dayofweek, purchase.dt.hour)
        .reindex(index=range(7), columns=range(24), fill_value=0))
weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
late_by_weekday = delivered.groupby(delivered["order_purchase_timestamp"].dt.dayofweek)["is_late"].mean() * 100
print("\n[late rate by purchase weekday (%)]\n", late_by_weekday.round(2).set_axis(weekday_names).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2, 1]})
im = axes[0].imshow(heat, aspect="auto", cmap=BLUE_CMAP)
axes[0].grid(False)
axes[0].set(title="When customers buy (all orders)", xlabel="hour of day", yticks=range(7), yticklabels=weekday_names)
plt.colorbar(im, ax=axes[0], label="orders")
axes[1].bar(weekday_names, late_by_weekday.values, color=ORANGE)
axes[1].set(title="Late rate by purchase weekday", ylabel="% late")
plt.tight_layout()
save_fig("08_weekday_hour_patterns.png")

# ---------- 2.11 GEOSPATIAL VISUALIZATION ----------
customer_zip = (order_level.groupby("customer_zip_code_prefix")
                .agg(lat=("customer_lat", "first"), lng=("customer_lng", "first"), n_orders=("order_id", "count"))
                .dropna().sort_values("n_orders"))      # densest zips drawn on top
state_xy = (delivered.groupby("customer_state")
            .agg(lat=("customer_lat", "median"), lng=("customer_lng", "median"),
                 n_orders=("order_id", "count"), late_rate=("is_late", "mean")))

fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
sc = axes[0].scatter(customer_zip["lng"], customer_zip["lat"], c=np.log10(customer_zip["n_orders"]),
                     cmap=BLUE_CMAP, s=6, edgecolors="none")
axes[0].scatter(sellers_geo["seller_lng"], sellers_geo["seller_lat"], s=14, color=ORANGE,
                edgecolors="white", linewidths=0.3, label="sellers")
axes[0].set(title="Where orders go (customer zips) and where sellers are",
            xlabel="longitude", ylabel="latitude", aspect="equal")
axes[0].legend(frameon=False, loc="lower left")
plt.colorbar(sc, ax=axes[0], label="orders per zip (log10)", shrink=0.7)
sc2 = axes[1].scatter(state_xy["lng"], state_xy["lat"], s=state_xy["n_orders"] / 15,
                      c=state_xy["late_rate"] * 100, cmap=ORANGE_CMAP, edgecolors="#666666", linewidths=0.5, alpha=0.9)
for state, row in state_xy.iterrows():
    axes[1].annotate(state, (row["lng"], row["lat"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
axes[1].set(title="Customer states: size = orders, colour = late rate", xlabel="longitude", aspect="equal")
plt.colorbar(sc2, ax=axes[1], label="late rate (%)", shrink=0.7)
plt.tight_layout()
save_fig("09_geo_scatter.png")

dist = delivered.dropna(subset=["mean_distance_km"]).copy()
dist["distance_bin"] = pd.qcut(dist["mean_distance_km"], 10, duplicates="drop")   # 10 groups, same number of orders
by_distance = (dist.groupby("distance_bin", observed=True)
               .agg(median_km=("mean_distance_km", "median"), median_delivery=("delivery_days", "median"),
                    median_promised=("estimated_days", "median"), late_rate=("is_late", "mean")))
print("\n[distance vs delivery]\n", by_distance.round(2).to_string())
print("rank correlation distance - delivery days:",
      round(dist["mean_distance_km"].rank().corr(dist["delivery_days"].rank()), 2))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].plot(by_distance["median_km"], by_distance["median_promised"], color=GREY, linewidth=2, marker="o", markersize=5, label="promised")
axes[0].plot(by_distance["median_km"], by_distance["median_delivery"], color=BLUE, linewidth=2, marker="o", markersize=5, label="actual")
axes[0].set(title="Delivery time by customer-seller distance", xlabel="distance (km, median of each decile)", ylabel="median days")
axes[0].legend(frameon=False)
axes[1].plot(by_distance["median_km"], by_distance["late_rate"] * 100, color=ORANGE, linewidth=2, marker="o", markersize=5)
axes[1].set(title="Late rate by distance", xlabel="distance (km, median of each decile)", ylabel="% late")
plt.tight_layout()
save_fig("10_distance_vs_delivery.png")

# ---------- 2.12 EXPORT: enriched order table + data dictionary for point 3 ----------
# region was only added to the 'delivered' copy: we add it to order_level so the file is complete
order_level["region"] = order_level["customer_state"].map(REGION)

ENRICHED_FILE = Path("order_level_enriched.csv")
order_level.to_csv(ENRICHED_FILE, index=False)
print(f"\nsaved {ENRICHED_FILE} | rows: {len(order_level)} | columns: {order_level.shape[1]}")

# time status of each column, to know what point 3 may use as a feature:
#   identifier        : keys and IDs, never a feature
#   known_at_purchase : known when the order is placed (safe as a feature)
#   at_approval       : known at the approval moment (point 3 prediction time)
#   post_delivery     : only known after delivery or after the status changes (never a feature)
#   target            : the outcome we predict (never a feature)
IDENTIFIER = {"order_id", "customer_id", "customer_unique_id"}
TARGET = {"is_late", "delay_days", "review_score"}
POST_DELIVERY = {"order_status", "delivery_days", "transit_days", "handling_days",
                 "order_delivered_carrier_date", "order_delivered_customer_date",
                 "review_answer_timestamp", "n_reviews"}
AT_APPROVAL = {"order_approved_at", "approval_hours"}

def time_status(col):
    if col in IDENTIFIER:
        return "identifier"
    if col in TARGET:
        return "target"
    if col in POST_DELIVERY:
        return "post_delivery"
    if col in AT_APPROVAL:
        return "at_approval"
    return "known_at_purchase"

dictionary = pd.DataFrame({
    "column": order_level.columns,
    "dtype": [str(t) for t in order_level.dtypes],
    "time_status": [time_status(c) for c in order_level.columns],
})
dictionary.to_csv("data_dictionary.csv", index=False)
print(dictionary["time_status"].value_counts().to_string())

print(f"\ncharts saved in: {OUT_DIR.resolve()}")

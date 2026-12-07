# pandas numpy matplotlib sklearn seaborn keras
import pandas as pd

# LOAD Section for all .csv files
customers = pd.read_csv(r"archive\olist_customers_dataset.csv")
geolocation = pd.read_csv(r"archive\olist_geolocation_dataset.csv")
items = pd.read_csv(r"archive\olist_order_items_dataset.csv",
                    parse_dates=["shipping_limit_date"])            # converts each date value from str to dataframe
payments = pd.read_csv(r"archive\olist_order_payments_dataset.csv")
reviews = pd.read_csv(r"archive\olist_order_reviews_dataset.csv",
                      parse_dates=["review_creation_date",
                                   "review_answer_timestamp"])
orders = pd.read_csv(r"archive\olist_orders_dataset.csv",
                     parse_dates=["order_purchase_timestamp",
                                  "order_approved_at",
                                  "order_delivered_carrier_date",
                                  "order_delivered_customer_date",
                                  "order_estimated_delivery_date"])
products = pd.read_csv(r"archive\olist_products_dataset.csv")       # int colummns saved as float
sellers = pd.read_csv(r"archive\olist_sellers_dataset.csv")
translations = pd.read_csv(r"archive\product_category_name_translation.csv")

'''
print(customers.info())
print(geolocation.info())
print(items.info())
print(payments.info())
print(reviews.info())
print(orders.info())
print(products.info())
print(sellers.info())
print(translations.info())
'''

# AUDIT Section:
# before aggregating we measure how many child rows each order has in every table, just to know the cardinality joins, using n_orders as the reference for all counts below
n_orders = orders["order_id"].nunique()
print("\nORDERS:", n_orders, "rows, unique order_id:", orders["order_id"].is_unique)
print("[orders -> customers] customer_id unique in customers:", customers["customer_id"].is_unique)
print("[orders -> items / payments / reviews] rows per order")
for name, df in [("items", items), ("payments", payments), ("reviews", reviews)]:
    per_order = df.groupby("order_id").size()
    print(f"  {name}: rows={len(df)}, orders with rows={len(per_order)}, "
          f"orders without rows={n_orders - len(per_order)}, "
          f"min={per_order.min()}, max={per_order.max()}, "
          f"orders with more than 1 row={(per_order > 1).sum()}")
print("[items -> products / sellers] key unique in parent:",
      products["product_id"].is_unique, sellers["seller_id"].is_unique)
print("\n[orphans: child keys missing from parent]")        # how many rows we lose by having a value without an order associated (we expect 0)
                                                            # the left join will simply drop silently any child row whose key is missing from the order table, we don't want that
print("  orders.customer_id not in customers:", (~orders["customer_id"].isin(customers["customer_id"])).sum())
print("  items.order_id not in orders:", (~items["order_id"].isin(orders["order_id"])).sum())
print("  payments.order_id not in orders:", (~payments["order_id"].isin(orders["order_id"])).sum())
print("  reviews.order_id not in orders:", (~reviews["order_id"].isin(orders["order_id"])).sum())
print("  items.product_id not in products:", (~items["product_id"].isin(products["product_id"])).sum())
print("  items.seller_id not in sellers:", (~items["seller_id"].isin(sellers["seller_id"])).sum())
print("  products.product_category_name not in translations:", (~products["product_category_name"].dropna().isin(translations["product_category_name"])).sum())

# NAIVE JOIN Section: joining the raw tables directly multiplies rows, here we show the size of the problem.
naive_rows = (orders[["order_id"]]
              .merge(items[["order_id"]], on="order_id", how="left")            # one order -> many items: rows multiply, values counted more than once
              .merge(payments[["order_id"]], on="order_id", how="left")
              .merge(reviews[["order_id"]], on="order_id", how="left"))
print(f"\n[naive join] orders={n_orders}, rows after naive join={len(naive_rows)}, "
      f"extra rows={len(naive_rows) - n_orders}")
naive_money = (orders[["order_id"]]
               .merge(items[["order_id", "price"]], on="order_id", how="left")
               .merge(payments[["order_id", "payment_value"]], on="order_id", how="left"))
print(f"  sum of price:   naive={naive_money['price'].sum():,.2f}  "
      f"true={items['price'].sum():,.2f}")
print(f"  sum of payment: naive={naive_money['payment_value'].sum():,.2f}  "
      f"true={payments['payment_value'].sum():,.2f}")

# SUMMARIES Section: aggregates items to one row per unique order_id, eventually compute other columns to match that order as useful
items_summary = items.groupby("order_id").agg(                                  # doing the same for each table to join
    n_items=("order_item_id", "count"),
    n_products=("product_id", "nunique"),
    n_sellers=("seller_id", "nunique"),
    first_shipping_limit=("shipping_limit_date", "min"),
    last_shipping_limit=("shipping_limit_date", "max"),
    total_price=("price", "sum"),
    total_freight=("freight_value", "sum")
).reset_index()
payments_summary = payments.groupby("order_id").agg(
    n_payments=("payment_sequential", "count"),
    total_payment_value=("payment_value", "sum"),
    max_installments=("payment_installments", "max"),
    n_payment_types=("payment_type", "nunique"),
).reset_index()
n_reviews = reviews.groupby("order_id").size().rename("n_reviews")              # here we don't need to aggregate multiples rows, we only select the last review for each order as it is
latest_review = (reviews.sort_values(["order_id", "review_answer_timestamp"])   # groups reviews of same order in same group
                 .groupby("order_id").tail(1)                                   # takes the last answer date from every group
                 [["order_id", "review_score", "review_answer_timestamp"]])
reviews_summary = (latest_review.merge(n_reviews, left_on="order_id", right_index=True
).reset_index(drop=True))
items_categories = (items[["order_id", "product_id"]]                           # category belongs to the product, not to the order:
                                                                                # before summarising per order we first need to make a temporary item level and attach products and translations at that
                    .merge(products[["product_id", "product_category_name"]], on="product_id", how="left", validate="many_to_one")
                    .merge(translations, on="product_category_name", how="left", validate="many_to_one"))
categories_summary = items_categories.groupby("order_id").agg(
    n_categories=("product_category_name_english", "nunique"),
).reset_index()

# JOIN Section                                                                 # computes join using summaries we have created, left join keeps all from order table
order_level = orders.merge(customers, on="customer_id", how="left",validate="many_to_one")
order_level = order_level.merge(items_summary, on="order_id", how="left", validate="one_to_one")
order_level = order_level.merge(payments_summary, on="order_id", how="left", validate="one_to_one")
order_level = order_level.merge(reviews_summary, on="order_id", how="left", validate="one_to_one")
order_level = order_level.merge(categories_summary, on="order_id", how="left", validate="one_to_one")

# CHECKS Section
print("\norders in source:", len(orders))
print("rows in order_level:", len(order_level))
print("duplicated order_id in order_level:", order_level["order_id"].duplicated().sum())
print("orders without items:", order_level["n_items"].isna().sum())
print("orders without payments:", order_level["n_payments"].isna().sum())
print("orders without reviews:", order_level["review_score"].isna().sum())
print("orders without customer match:", order_level["customer_unique_id"].isna().sum())
print("sum of n_items equals items rows:", order_level["n_items"].sum() == len(items))
print("sum of total_payment_value equals payments total:", round(order_level["total_payment_value"].sum() - payments["payment_value"].sum(), 2) == 0)
print("sum of n_reviews equals review rows:", order_level["n_reviews"].sum() == len(reviews), "\n")

# ---------- INSPECT ----------
print(order_level.shape)            # n * m matrix dimension
order_level.info()                  # types + count non null
print(order_level.head(3).T)        # transposed view: columns become rows, easier to read
print(order_level.isna().sum())     # count null

# other key checks, summed items must equal the rows of the original items table: no unit lost or counted twice
assert order_level["order_id"].is_unique, "duplicated order_id"
assert len(order_level) == len(orders), "rows changed after joins"
assert order_level["n_items"].sum() == len(items), "items sum mismatch"

order_level.to_csv("order_level.csv", index=False)

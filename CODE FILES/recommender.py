
import pandas as pd
from collections import defaultdict

def _explode_products(df, product_col):
    prods = (df.assign(_items=df[product_col].astype(str).str.split(r"[|,]")).explode("_items"))
    prods["_items"] = prods["_items"].str.strip()
    prods = prods[prods["_items"].notna() & (prods["_items"] != "")]
    return prods.rename(columns={"_items":"Item"})

def build_item_cooccurrence(df, colmap):
    if colmap["product"] not in df.columns: return None
    prod_df = _explode_products(df, colmap["product"])
    if prod_df.empty: return None
    order_col = colmap.get("order_id")
    if order_col not in df.columns:
        order_col = "_order_id"
        prod_df[order_col] = df[colmap["customer_id"]].astype(str) + "|" + df[colmap["date"]].astype(str)
    co = defaultdict(lambda: defaultdict(int))
    items_by_order = prod_df.groupby(order_col)["Item"].apply(lambda x: sorted(set(x)))
    for items in items_by_order:
        for i in range(len(items)):
            for j in range(len(items)):
                if i==j: continue
                co[items[i]][items[j]] += 1
    return {k: dict(v) for k,v in co.items()}

def recommend_for_customer(customer_id, df, co_dict, colmap, topn=6):
    if co_dict is None: return []
    user_df = df[df[colmap["customer_id"]]==customer_id]
    if user_df.empty: return []
    items = (user_df.assign(_i=user_df[colmap["product"]].astype(str).str.split(r"[|,]")).explode("_i")["_i"].str.strip().dropna().unique().tolist())
    scores = defaultdict(float)
    for it in set(items):
        for nb, w in co_dict.get(it, {}).items():
            if nb in items: continue
            scores[nb] += w
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [p for p,_ in ranked[:topn]]

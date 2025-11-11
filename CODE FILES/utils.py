
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def load_data(path, colmap):
    df = pd.read_csv(path)
    if colmap.get("date") in df.columns:
        df[colmap["date"]] = pd.to_datetime(df[colmap["date"]], errors="coerce")
    for k in ["items","revenue","net_sales","frequency","monetary","aov","lifetime_days","purchase_rate","total_items"]:
        c = colmap.get(k)
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def compute_kpis(df, colmap):
    ns = colmap["net_sales"]; oid = colmap.get("order_id"); cid = colmap["customer_id"]
    n_customers = df[cid].nunique()
    n_orders = df[oid].nunique() if oid in df.columns else len(df)
    net_sales_sum = float(df[ns].fillna(0).sum())
    aov = net_sales_sum / max(n_orders,1)
    return dict(n_customers=n_customers, n_orders=n_orders, net_sales_sum=net_sales_sum, aov=aov)

def make_timeseries_fig(df, colmap):
    d, ns = colmap["date"], colmap["net_sales"]
    ts = (df.dropna(subset=[d]).assign(day=lambda x: x[d].dt.to_period("D").dt.to_timestamp())
            .groupby("day")[ns].sum().reset_index())
    return px.line(ts, x="day", y=ns, title="Daily Net Sales")

def compute_rfm_scores(df, colmap):
    cid, d, ns = colmap["customer_id"], colmap["date"], colmap["net_sales"]
    today = pd.Timestamp.utcnow().tz_localize(None).normalize()
    g = (df.groupby(cid)
          .agg(last_date=(d,"max"), F=(ns,"count"), M=(ns,"sum"), AOV=(ns,"mean"))
          .reset_index()
          .rename(columns={cid:"Customer_ID"}))
    g["R_days"] = (today - g["last_date"]).dt.days
    g["R_score"] = pd.qcut(-g["R_days"].rank(method="first"), 5, labels=[1,2,3,4,5]).astype(int)
    g["F_score"] = pd.qcut(g["F"].rank(method="first"), 5, labels=[1,2,3,4,5]).astype(int)
    g["M_score"] = pd.qcut(g["M"].rank(method="first"), 5, labels=[1,2,3,4,5]).astype(int)
    return g

def segment_with_rules(rfm):
    rfm = rfm.copy()
    rfm["segment"] = "Promising"
    rfm.loc[(rfm["R_score"]>=4) & (rfm["F_score"]>=4) & (rfm["M_score"]>=4), "segment"] = "Loyal"
    rfm.loc[(rfm["R_score"]<=2) & (rfm["F_score"]<=3), "segment"] = "At Risk"
    rfm.loc[(rfm["R_score"]>=4) & (rfm["F_score"]<=2), "segment"] = "New"
    seg = rfm.groupby("segment").agg(count=("Customer_ID","count"),
                                     avg_M=("M","mean"),
                                     avg_F=("F","mean")).reset_index()
    return seg

def make_bubble_segments(seg_df):
    if seg_df.empty: return go.Figure()
    fig = px.scatter(seg_df, x="avg_F", y="avg_M", size="count", color="segment",
                     hover_data=["count"], title="Segment Profile — Frequency vs Monetary", labels={"avg_F": "Average Purchase Frequency", "avg_M": "Average Spending (₦)"})
    return fig

def label_churn(df, colmap, inactivity_days=90):
    cid, d, ns = colmap["customer_id"], colmap["date"], colmap["net_sales"]
    last = df.groupby(cid).agg(last_date=(d,"max"), total_spend=(ns,"sum"), n_orders=(ns,"count")).reset_index()
    last["days_since"] = (pd.Timestamp.utcnow().tz_localize(None) - last["last_date"]).dt.days
    last["label"] = (last["days_since"] > inactivity_days).astype(int)
    return last

def prep_ml_features(labeled, colmap):
    feats = ["days_since","total_spend","n_orders"]; X = labeled[feats].fillna(0).values; y = labeled["label"].values.astype(int); return X,y,feats

def compute_cohorts(df, colmap):
    cid, d = colmap["customer_id"], colmap["date"]
    t = df.dropna(subset=[cid,d]).copy()
    t["order_month"] = t[d].dt.to_period("M").dt.to_timestamp()
    first = t.groupby(cid)["order_month"].min().rename("cohort_month")
    t = t.join(first, on=cid)
    cohort = t.groupby(["cohort_month","order_month"])[cid].nunique().reset_index()
    piv = cohort.pivot(index="cohort_month", columns="order_month", values=cid).fillna(0)
    if piv.shape[1]==0: return None
    cohort_size = piv.iloc[:,0].replace(0,np.nan)
    return (piv.divide(cohort_size, axis=0)).fillna(0).round(3)

def make_cohort_heatmap(retention):
    if retention is None or retention.empty: return go.Figure()
    z = retention.values; x = [c.strftime("%b %Y") for c in retention.columns]; y = [r.strftime("%b %Y") for r in retention.index]
    fig = go.Figure(data=go.Heatmap(z=z, x=x, y=y, colorscale="Greens"))
    fig.update_layout(title="Cohort Retention Heatmap", xaxis_title="Order Month", yaxis_title="Cohort Month")
    return fig

def pareto_share(df, colmap):
    cid, ns = colmap["customer_id"], colmap["net_sales"]
    rev = df.groupby(cid)[ns].sum().sort_values(ascending=False).reset_index()
    rev["cum_share"] = rev[ns].cumsum()/rev[ns].sum()
    return rev

def make_pareto_curve(df, colmap):
    rev = pareto_share(df, colmap); rev["cust_rank"] = np.arange(1,len(rev)+1)/len(rev)
    fig = go.Figure(); fig.add_scatter(x=rev["cust_rank"], y=rev["cum_share"], mode="lines", name="Cum. Revenue Share")
    fig.update_layout(title="Pareto Curve (Customers vs Revenue Share)", xaxis_title="Customer percentile", yaxis_title="Cumulative revenue share")
    return fig

def make_attr_bar(df, colmap):
    attr, ns = colmap.get("attribution"), colmap["net_sales"]
    if attr not in df.columns: return go.Figure()
    ch = df.groupby(attr)[ns].sum().sort_values(ascending=False).reset_index()
    return px.bar(ch, x=attr, y=ns, title="Channel/Attribution Performance")

def make_repurchase_hist(df, colmap):
    cid, d = colmap["customer_id"], colmap["date"]
    t = df[[cid,d]].dropna().copy().sort_values([cid,d])
    t["prev"] = t.groupby(cid)[d].shift(1); t["days"] = (t[d]-t["prev"]).dt.days
    vals = t["days"].dropna(); 
    if vals.empty: return go.Figure()
    return px.histogram(vals, nbins=40, title="Repurchase Intervals (days)")

def make_seasonality_heatmap(df, colmap, top_n=20):
    p, d, ns = colmap["product"], colmap["date"], colmap["net_sales"]
    t = df[[p,d,ns]].dropna().copy(); t["month"] = t[d].dt.month
    top = t.groupby(p)[ns].sum().sort_values(ascending=False).head(top_n).index
    t = t[t[p].isin(top)]
    piv = t.pivot_table(index=p, columns="month", values=ns, aggfunc="sum", fill_value=0)
    return px.imshow(piv.values, x=piv.columns, y=piv.index, aspect="auto", labels=dict(x="Month", y="Product", color="Sales"), title=f"Product Seasonality (Top {top_n})")

def insights_cards(df, rfm, seg, colmap):
    rev = pareto_share(df, colmap); p80 = (rev["cum_share"] >= 0.80).idxmax()+1; top_share = f"{(p80/len(rev))*100:.0f}%"
    loyal = seg.loc[seg["segment"]=="Loyal","count"].sum(); at_risk = seg.loc[seg["segment"]=="At Risk","count"].sum()
    return f'<div class="card"><b>Key Insights</b><br>• Top customers (≈{top_share}) contribute 80% of revenue — prioritize retention.<br>• Loyal: <b>{int(loyal)}</b> — VIP perks & bundles.<br>• At‑risk: <b>{int(at_risk)}</b> — win‑back at 60–90 days.<br></div>'

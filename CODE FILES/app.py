import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utils import (
    load_data, compute_kpis, make_timeseries_fig, compute_rfm_scores, label_churn,
    prep_ml_features, compute_cohorts, make_cohort_heatmap, pareto_share, insights_cards,
    segment_with_rules, make_bubble_segments, make_attr_bar, make_pareto_curve,
    make_repurchase_hist, make_seasonality_heatmap
)
from recommender import build_item_cooccurrence, recommend_for_customer

st.set_page_config(page_title="Afrimash Customer Intelligence", layout="wide", initial_sidebar_state="expanded")

# File paths
LOGO_PATH = r"C:\Users\ellam\OneDrive\Desktop\AfriMash Dashboard_Streamlit App_Ahaban AI\afrimash_logo.png"
DATA_PATH = r"C:\Users\ellam\OneDrive\Desktop\AfriMash Dashboard_Streamlit App_Ahaban AI\merged_transaction_rfm_data_clean.csv"
RAG_DATA_PATH = r"C:\Users\ellam\OneDrive\Desktop\AfriMash Dashboard_Streamlit App_Ahaban AI\rag_customer_insights_master.csv"

# Color scheme
PRIMARY = "#76B82A"
DEEP = "#2E7D32"
ACCENT = "#FF8C00"
BG = "#F7F8F7"

# Enhanced CSS styling
st.markdown(f"""
<style>
/* Main app background */
.stApp {{
    background-color: {BG};
}}

/* Enhanced header with better logo integration */
.header {{
    background: linear-gradient(135deg, {DEEP} 0%, {PRIMARY} 100%);
    color: white;
    padding: 24px 32px;
    border-radius: 16px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 20px;
    box-shadow: 0 4px 20px rgba(46, 125, 50, 0.2);
}}

.header .logo-container {{
    background: white;
    border-radius: 12px;
    padding: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
}}

.header .title {{
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    font-size: 2rem;
    color: white;
    text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
    letter-spacing: 0.5px;
}}

/* Stylized tabs */
.stTabs [data-baseweb="tab-list"] {{
    gap: 8px;
    background-color: white;
    padding: 8px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}}

.stTabs [data-baseweb="tab"] {{
    height: 50px;
    background-color: transparent;
    border-radius: 8px;
    color: #6b7280;
    font-weight: 600;
    font-size: 1rem;
    padding: 0 24px;
    transition: all 0.3s ease;
}}

.stTabs [data-baseweb="tab"]:hover {{
    background-color: {BG};
    color: {DEEP};
}}

.stTabs [aria-selected="true"] {{
    background: linear-gradient(135deg, {PRIMARY}, {DEEP}) !important;
    color: white !important;
    box-shadow: 0 4px 12px rgba(118, 184, 42, 0.3);
}}

/* KPI cards */
.kpi {{
    background: white;
    border-radius: 16px;
    padding: 20px;
    border: 1px solid #e7e7e7;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.06);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}}

.kpi:hover {{
    transform: translateY(-2px);
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
}}

.kpi .label {{
    color: #6b7280;
    font-size: 0.9rem;
    font-weight: 500;
    margin-bottom: 8px;
}}

.kpi .value {{
    font-size: 1.8rem;
    font-weight: 700;
    color: {DEEP};
    line-height: 1.2;
}}

/* Card styling */
.card {{
    background: white;
    border-radius: 16px;
    padding: 20px;
    border: 1px solid #e7e7e7;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.06);
}}

/* Callout boxes */
.callout {{
    border-left: 6px solid {PRIMARY};
    padding: 16px 20px;
    background: #f6fff1;
    border-radius: 8px;
    font-size: 0.95rem;
    margin-top: 16px;
    box-shadow: 0 2px 8px rgba(118, 184, 42, 0.1);
}}

.callout b {{
    color: {DEEP};
    font-weight: 700;
}}

/* Chat message styling */
.chat-message {{
    padding: 16px;
    border-radius: 12px;
    margin-bottom: 12px;
    max-width: 80%;
}}

.user-message {{
    background: linear-gradient(135deg, {PRIMARY}, {DEEP});
    color: white;
    margin-left: auto;
    text-align: right;
}}

.bot-message {{
    background: white;
    border: 1px solid #e7e7e7;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}}

/* Section headers */
h3 {{
    color: {DEEP};
    font-weight: 700;
    margin-bottom: 20px;
    border-bottom: 3px solid {PRIMARY};
    padding-bottom: 8px;
}}

h4 {{
    color: {DEEP};
    font-weight: 600;
    margin-top: 24px;
    margin-bottom: 12px;
}}

/* Streamlit selectbox styling */
.stSelectbox > div > div {{
    border-radius: 8px;
    border-color: {PRIMARY};
}}

/* Dataframe styling */
.dataframe {{
    border-radius: 8px;
    overflow: hidden;
}}

/* Chat container */
.chat-container {{
    background: white;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.06);
    max-height: 600px;
    overflow-y: auto;
}}
</style>
""", unsafe_allow_html=True)

# Header with logo
st.markdown('<div class="header">', unsafe_allow_html=True)
col1, col2 = st.columns([1, 6])
with col1:
    if os.path.exists(LOGO_PATH):
        st.markdown('<div class="logo-container">', unsafe_allow_html=True)
        st.image(LOGO_PATH, width=80)
        st.markdown('</div>', unsafe_allow_html=True)
with col2:
    st.markdown("""
<div class="header">
    <img src="{}" width="120" style="margin-right:20px; box-shadow:0 2px 6px rgba(0,0,0,0.1);">
    <span class="title">Afrimash Customer Intelligence Dashboard</span>
</div>
""".format(LOGO_PATH), unsafe_allow_html=True)

# Column mapping
COLMAP = {
    "customer_id": "Customer_ID","order_id": "Order_Number","date": "Date","product": "Product_Name",
    "items": "Items_Sold","revenue": "Revenue","net_sales": "Net_Sales","status": "Status",
    "frequency": "Frequency","monetary": "Monetary","aov": "Avg_Order_Value",
    "lifetime_days": "Customer_Lifetime_Days","purchase_rate": "Purchase_Rate",
    "customer_type": "Customer_Type","attribution": "Attribution","total_items": "Total_Items_Sold",
}

# Load data
df = load_data(DATA_PATH, COLMAP)
if df is None or df.empty:
    st.error("Data not found or empty. Please ensure the CSV path is correct.")
    st.stop()

# Compute analytics
rfm = compute_rfm_scores(df, COLMAP)
segments = segment_with_rules(rfm)
cooccur = build_item_cooccurrence(df, COLMAP)

# Initialize chatbot (simplified version for better performance)
@st.cache_resource
def load_chatbot():
    """Load the chatbot - using simplified version for reliability"""
    try:
        from mashbot import SimpleMashBot
        return SimpleMashBot(RAG_DATA_PATH)
    except Exception as e:
        st.warning(f"Could not load chatbot: {e}")
        return None

mashbot = load_chatbot()

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Tabs
tabs = st.tabs([
    " Overview ",
    " Customer Segmentation ",
    " Retention & Churn Risk ",
    " Recommendations ",
    " Advanced Insights ",
    " MashBot Assistant "
])

with tabs[0]:
    k = compute_kpis(df, COLMAP)
    c1,c2,c3,c4 = st.columns(4)
    for col,label,val in [(c1,"Revenue (Net Sales)", f"₦{k['net_sales_sum']:,.0f}"),
                          (c2,"Avg. Order Value", f"₦{k['aov']:,.0f}"),
                          (c3,"Total Orders", f"{k['n_orders']:,}"),
                          (c4,"Customers", f"{k['n_customers']:,}")]:
        with col: 
            st.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{val}</div></div>', unsafe_allow_html=True)
    
    st.markdown("#### Sales Trend")
    st.plotly_chart(make_timeseries_fig(df, COLMAP), use_container_width=True)
    
    st.markdown("#### At-a-glance Insights")
    st.markdown(insights_cards(df, rfm, segments, COLMAP), unsafe_allow_html=True)

with tabs[1]:
    st.markdown("### Customer Segments")
    c1,c2 = st.columns([1,1])
    with c1:
        fig_pie = px.pie(segments, names="segment", values="count", color_discrete_sequence=[PRIMARY, ACCENT, "#A3D65C", "#E1E1E1"])
        fig_pie.update_layout(height=380, title="Customer Distribution by Segment")
        st.plotly_chart(fig_pie, use_container_width=True)
    with c2:
        bubble = make_bubble_segments(segments)
        st.plotly_chart(bubble, use_container_width=True)
    
    st.markdown("""
<div class="callout">
<b>Actions:</b>
<ul>
  <li>Reward <i>Loyal</i> customers (VIP perks).</li>
  <li>Convert <i>Promising</i> customers (bundles).</li>
  <li>Win back <i>At Risk</i> customers (re-engage).</li>
  <li>Nurture <i>New</i> customers (onboarding).</li>
</ul>
</div>
""", unsafe_allow_html=True)


with tabs[2]:
    st.markdown("### Retention & Churn Risk")
    cohorts = compute_cohorts(df, COLMAP)
    if cohorts is not None and not cohorts.empty:
        st.plotly_chart(make_cohort_heatmap(cohorts), use_container_width=True)
    
    labeled = label_churn(df, COLMAP, inactivity_days=90)
    churn_rate = (labeled["label"].mean()*100) if "label" in labeled else float("nan")
    st.markdown(f"**Estimated churned customers (90d inactivity):** {churn_rate:.1f}%")
    
    st.markdown("""
<div class="callout">
<b>Actions:</b>
<ul>
  <li>Send replenishment reminders around day 25 and 45.</li>
  <li>Offer small discount nudges near the 90-day inactivity mark.</li>
  <li>Run A/B tests comparing WhatsApp and email re-engagement messages.</li>
</ul>
</div>
""", unsafe_allow_html=True)


with tabs[3]:
    st.markdown("### Personalized Recommendations")
    customers = df[COLMAP["customer_id"]].dropna().unique().tolist()
    chosen = st.selectbox("Choose a customer", customers)
    if chosen:
        recs = recommend_for_customer(chosen, df, cooccur, COLMAP, topn=6)
        if len(recs)==0:
            st.info("No history for this customer; showing popular items")
            base = df.groupby(COLMAP["product"])[COLMAP["items"]].sum().sort_values(ascending=False).head(6).reset_index()
            st.dataframe(base.rename(columns={COLMAP["product"]:"Product", COLMAP["items"]:"Units"}), use_container_width=True)
        else:
            st.dataframe(pd.DataFrame({"Recommended Product": recs}), use_container_width=True)
    
    st.markdown('<div class="callout"><b>Actions:</b> • Add "frequently bought together" bundles. • Post-checkout cross-sell carousel.</div>', unsafe_allow_html=True)

with tabs[4]:
    st.markdown("### Growth Levers")
    c1,c2 = st.columns(2)
    with c1:
        st.plotly_chart(make_pareto_curve(df, COLMAP), use_container_width=True)
    with c2:
        st.plotly_chart(make_attr_bar(df, COLMAP), use_container_width=True)
    
    c3,c4 = st.columns(2)
    with c3:
        st.plotly_chart(make_repurchase_hist(df, COLMAP), use_container_width=True)
    with c4:
        st.plotly_chart(make_seasonality_heatmap(df, COLMAP, top_n=20), use_container_width=True)

with tabs[5]:
    st.markdown("### 🤖 MashBot - Your AI Assistant")
    
    st.markdown("""
    <div class="callout">
    <b>💡 Ask me anything about:</b><br>
    • Customer segmentation and behavior<br>
    • Churn prediction and retention strategies<br>
    • Revenue drivers and product performance<br>
    • Growth opportunities and recommendations
    </div>
    """, unsafe_allow_html=True)
    
    # Chat container
    chat_container = st.container()
    
    with chat_container:
        # Display chat history
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(f"""
                <div class="chat-message user-message">
                    <b>You:</b> {message["content"]}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="chat-message bot-message">
                    <b>🤖 MashBot:</b> {message["content"]}
                </div>
                """, unsafe_allow_html=True)
    
    # Chat input
    col1, col2 = st.columns([5, 1])
    with col1:
        user_input = st.text_input(
            "Ask a question...",
            key="user_input",
            placeholder="e.g., Which customer segments are most likely to churn?",
            label_visibility="collapsed"
        )
    with col2:
        send_button = st.button("Send 🚀", use_container_width=True)
    
    # Clear chat button
    if st.button("Clear Chat 🗑️"):
        st.session_state.messages = []
        st.rerun()
    
    # Process user input
    if send_button and user_input:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # Get bot response
        if mashbot:
            try:
                bot_response = mashbot.answer_query(user_input)
            except Exception as e:
                bot_response = f"I encountered an error processing your question: {str(e)}"
        else:
            bot_response = "The chatbot is currently unavailable. Please ensure the RAG data file is properly configured."
        
        # Add bot message
        st.session_state.messages.append({"role": "assistant", "content": bot_response})
        
        # Rerun to update chat display
        st.rerun()
    
    # Sample questions
    st.markdown("#### 💭 Try these sample questions:")
    sample_questions = [
        "Which products generate the highest revenue?",
        "Which customer segments are most likely to churn?",
        "What are the key revenue drivers?",
        "How can we improve customer retention?"
    ]
    
    cols = st.columns(2)
    for i, question in enumerate(sample_questions):
        with cols[i % 2]:
            if st.button(question, key=f"sample_{i}"):
                st.session_state.messages.append({"role": "user", "content": question})
                if mashbot:
                    try:
                        bot_response = mashbot.answer_query(question)
                    except Exception as e:
                        bot_response = f"Error: {str(e)}"
                else:
                    bot_response = "Chatbot unavailable."
                st.session_state.messages.append({"role": "assistant", "content": bot_response})
                st.rerun()

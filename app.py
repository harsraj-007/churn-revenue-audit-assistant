import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

st.set_page_config(page_title="OTT Churn & Revenue Analytics Assistant", layout="wide")
DB_PATH = "customer_churn.db"
PLAN_ORDER = ["Basic", "Standard", "Premium"]


# --- 1. DATA CLEANING & FEATURE ENGINEERING ---
@st.cache_data
def load_and_clean_data():
    conn = sqlite3.connect(DB_PATH)
    df_cust = pd.read_sql("SELECT * FROM db_customer", conn)
    df_sub = pd.read_sql("SELECT * FROM db_subscription", conn)
    df_sup = pd.read_sql("SELECT * FROM db_support", conn)

    # Clean db_customer
    df_cust.rename(columns={"name": "customer_name"}, inplace=True)
    df_cust.drop(columns=["interests", "pincode"], inplace=True)
    df_cust["dob"] = pd.to_datetime(df_cust["dob"])
    df_cust["gender"] = df_cust["gender"].replace({"Men": "Male", "Women": "Female"})
    state_map = df_cust.dropna(subset=["country"]).set_index("state")["country"].to_dict()
    df_cust["country"] = df_cust["country"].fillna(df_cust["state"].map(state_map))

    # Clean db_subscription
    for col in ["subscription_start_date", "renewal_date", "cancellation_date"]:
        df_sub[col] = pd.to_datetime(df_sub[col])
    df_sub["churn_flag"] = np.where(df_sub["cancellation_date"].notna(), 1, 0)

    # Clean & deduplicate db_support (prevents row inflation on join)
    df_sup.drop(columns=["col_1", "comment"], inplace=True)
    df_sup["complaint_date"] = pd.to_datetime(df_sup["complaint_date"])
    df_sup["complaint_count"] = df_sup.groupby("customerid")["customerid"].transform("count")
    df_sup = df_sup.sort_values("complaint_date").drop_duplicates("customerid", keep="last")

    # Merge all 3 tables
    df = (
        df_sub.merge(df_cust, on="customerid", how="left")
        .merge(df_sup, on="customerid", how="left")
    )

    # Feature engineering (Tenure, Churn Risk, Escalation flag)
    today = pd.Timestamp.today()
    df["tenure_days"] = np.where(
        df["cancellation_date"].notna(),
        (df["cancellation_date"] - df["subscription_start_date"]).dt.days,
        (today - df["subscription_start_date"]).dt.days,
    )
    df["escalated_flag"] = np.where(df["escalations"] == "Y", 1, 0)
    df["complaint_count"] = df["complaint_count"].fillna(0).astype(int)
    conditions = [
        df["churn_score"] < 50,
        (df["churn_score"] >= 50) & (df["churn_score"] < 70),
        df["churn_score"] >= 70,
    ]
    df["churn_risk"] = np.select(conditions, ["low", "med", "high"], default="unknown")

    # Save cleaned table back to SQLite so the AI assistant can query it cleanly
    df.to_sql("cleaned_churn_data", conn, if_exists="replace", index=False)
    conn.close()
    return df


# --- 2. SAFE READ-ONLY SQL EXECUTOR ---
def run_readonly_sql(sql_query: str):
    cleaned = sql_query.strip().upper()
    if not cleaned.startswith("SELECT") or ";" in cleaned.rstrip(";"):
        return None, "Blocked: Only single read-only SELECT queries are allowed."
    try:
        conn = sqlite3.connect(DB_PATH)
        result_df = pd.read_sql(sql_query, conn)
        conn.close()
        return result_df, None
    except Exception as e:
        return None, f"SQL Error: {e}"


# --- 3. STREAMLIT UI ---
st.title("OTT Customer Churn & Revenue Analytics Assistant")
df = load_and_clean_data()

tab1, tab2 = st.tabs(["Executive Dashboard", "AI SQL Assistant (Text & Voice)"])

# === TAB 1: EXECUTIVE DASHBOARD ===
with tab1:
    churn_rate = df["churn_flag"].mean() * 100
    arpu = df["monthly_charges"].mean()
    rev_at_risk = df.loc[df["churn_flag"] == 1, "monthly_charges"].sum()
    corr_esc = df["escalated_flag"].corr(df["churn_flag"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Churn Rate", f"{churn_rate:.2f}%")
    c2.metric("ARPU (Monthly)", f"₹{arpu:.2f}")
    c3.metric("Monthly Revenue Lost", f"₹{rev_at_risk:,.2f}")
    c4.metric("Escalation vs Churn Corr.", f"{corr_esc:.2f}")

    st.divider()
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Churn Rate by Plan Type")
        plan_churn = (df.groupby("plan_type")["churn_flag"].mean() * 100).reindex(PLAN_ORDER)
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        ax1.bar(plan_churn.index, plan_churn.values, color=["#66c2a5", "#8da0cb", "#fc8d62"])
        ax1.set_ylabel("Churn Rate (%)")
        fig1.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with col_b:
        st.subheader("Correlation Heatmap (Ordered Encoding)")
        df_enc = df[["plan_type", "contract_type", "churn_score", "churn_flag", "churn_risk", "escalated_flag"]].copy()
        orders = {
            "plan_type": PLAN_ORDER,
            "contract_type": ["Monthly", "Annual"],
            "churn_risk": ["low", "med", "high"],
        }
        for col, order in orders.items():
            df_enc[col] = pd.Categorical(df_enc[col], categories=order, ordered=True).codes
        fig2, ax2 = plt.subplots(figsize=(6, 4.4))
        sns.heatmap(df_enc.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax2)
        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha="right")
        ax2.set_yticklabels(ax2.get_yticklabels(), rotation=0)
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.subheader("Plan-Level Summary (Pivot Table)")
    pivot = pd.pivot_table(
        df,
        index="plan_type",
        values=["monthly_charges", "customerid", "churn_flag"],
        aggfunc={"monthly_charges": "sum", "customerid": "nunique", "churn_flag": "mean"},
    ).reindex(PLAN_ORDER)
    pivot["churn_flag"] = (pivot["churn_flag"] * 100).round(2)
    pivot["monthly_charges"] = pivot["monthly_charges"].round(2)
    pivot.rename(
        columns={"churn_flag": "Churn Rate (%)", "customerid": "Customers", "monthly_charges": "Total Monthly Rev (₹)"},
        inplace=True,
    )
    st.dataframe(pivot, use_container_width=True)

    st.divider()
    col_c, col_d = st.columns(2)

    with col_c:
        st.subheader("Monthly Churn Trend")
        df_trend = df[df["churn_flag"] == 1].copy()
        df_trend["cancellation_month"] = df_trend["cancellation_date"].dt.to_period("M")
        churn_trend = df_trend.groupby("cancellation_month").size().sort_index()
        months = churn_trend.index.astype(str)
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        ax3.plot(months, churn_trend.values, color="#66c2a5", marker="o", linestyle="--")
        ax3.set_ylabel("Churned Customers")
        tick_positions = range(0, len(months), 4)
        ax3.set_xticks(tick_positions)
        ax3.set_xticklabels(months[::4], rotation=45, ha="right")
        fig3.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

    with col_d:
        st.subheader("Churn Rate by State")
        state_churn = (df.groupby("state")["churn_flag"].mean() * 100).sort_values(ascending=False)
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        colors = plt.cm.Set2(np.linspace(0, 1, len(state_churn)))
        ax4.bar(state_churn.index, state_churn.values, color=colors)
        ax4.set_ylabel("Churn Rate (%)")
        ax4.set_xticks(range(len(state_churn)))
        ax4.set_xticklabels(state_churn.index, rotation=45, ha="right")
        fig4.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)

    with st.expander("Deep-Dive EDA Plots (Catplot & Pairplot)"):
        st.subheader("Multi-Dimensional Comparison (Plan vs Charges by Gender & Risk)")
        g = sns.catplot(
            data=df.sample(min(400, len(df)), random_state=42),
            x="plan_type",
            y="monthly_charges",
            hue="gender",
            col="churn_risk",
            order=PLAN_ORDER,
            height=4,
            aspect=0.9,
        )
        st.pyplot(g.fig)
        plt.close(g.fig)

        st.subheader("Pairwise Feature Relationships (Pairplot)")
        df_pair = df_enc.sample(min(300, len(df_enc)), random_state=42)
        p = sns.pairplot(df_pair, corner=True)
        st.pyplot(p.fig)
        plt.close(p.fig)

# === TAB 2: GEMINI TEXT & VOICE TO SQL ASSISTANT ===
with tab2:
    st.write("Ask questions by **typing** or **speaking**. The AI transcribes your voice, generates a verified SQL query, and returns grounded numbers.")
    api_key = os.getenv("GEMINI_API_KEY", "")

    col_text, col_voice = st.columns([2, 1])
    with col_text:
        user_q = st.text_input(
            "Type a business question:",
            placeholder="e.g. Which state has the highest monthly revenue lost from churned users?",
        )
    with col_voice:
        audio_q = st.audio_input("Or speak your question:")

    if st.button("Ask AI Assistant") and (user_q or audio_q):
        if not api_key:
            st.error("GEMINI_API_KEY not found. Please add it to your .env file.")
        else:
            client = genai.Client(api_key=api_key)
            final_q = user_q.strip()

            if audio_q and not final_q:
                with st.spinner("Transcribing your voice question..."):
                    audio_bytes = audio_q.getvalue()
                    transcribe_resp = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=[
                            "Transcribe this spoken business/data question accurately into plain English text. Return ONLY the transcribed question.",
                            types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                        ],
                    )
                    final_q = transcribe_resp.text.strip()
                    st.info(f"**Heard:** {final_q}")

            schema_info = """
            Table: cleaned_churn_data
            Columns: customerid, customer_name, country, state, gender, plan_type (Basic/Standard/Premium),
            contract_type (Monthly/Annual), subscription_type (Organic/Paid/Referral), monthly_charges (float),
            cltv (int), churn_score (int), churn_flag (1=churned, 0=active), cancellation_reason,
            escalated_flag (1=escalated, 0=no), csat_score, complaint_count (int), tenure_days (int), churn_risk (low/med/high).
            """

            def query_churn_database(sql_query: str) -> str:
                """Runs a read-only SQLite SELECT query on cleaned_churn_data."""
                return sql_query

            with st.spinner("Generating and running SQL query..."):
                resp = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=f"You are a Data Analytics SQL Assistant. Use the tool to answer this question using SQLite syntax.\n{schema_info}\nQuestion: {final_q}",
                    config=types.GenerateContentConfig(
                        tools=[query_churn_database],
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                        temperature=0,
                    ),
                )

                if resp.function_calls:
                    sql_query = resp.function_calls[0].args["sql_query"]
                    result_df, err = run_readonly_sql(sql_query)

                    if err:
                        st.error(err)
                    else:
                        summary = client.models.generate_content(
                            model="gemini-2.5-flash",
                            contents=(
                                f"User question: {final_q}\n"
                                f"SQL used: {sql_query}\n"
                                f"Result:\n{result_df.head(20).to_string(index=False)}\n"
                                "Give a clear, concise 2-3 sentence business answer based ONLY on these numbers. "
                                "Use ₹ (INR) for currency."
                            ),
                        )
                        st.success(summary.text)
                        with st.expander("SQL Verification: View Exact Query & Data", expanded=True):
                            st.code(sql_query, language="sql")
                            st.dataframe(result_df, use_container_width=True)
                else:
                    st.info(resp.text)
import streamlit as st
import pandas as pd
import plotly.express as px

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Customer Segmentation Analysis",
    page_icon="👥",
    layout="wide"
)

# ---------------------------------------------------------
# Custom Styling
# ---------------------------------------------------------
st.markdown("""
<style>
.stApp {
    background-color: #07152B;
    color: white;
}

.main .block-container {
    padding-top: 1.5rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

h1 {
    color: white !important;
    font-size: 38px !important;
    font-weight: 700 !important;
}

h3 {
    color: #B8C7E0 !important;
}

section[data-testid="stSidebar"] {
    background-color: #050F20;
    border-right: 1px solid #12345A;
}

section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: white !important;
}

div[data-testid="metric-container"] {
    background: linear-gradient(145deg, #0D2B55, #081D3A);
    border: 1px solid #1B5FA7;
    border-radius: 14px;
    padding: 16px;
}

div[data-testid="metric-container"] label {
    color: #AFC7E5 !important;
}

div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: white !important;
}

div[data-testid="stPlotlyChart"] {
    background-color: #081B36;
    border: 1px solid #123E6A;
    border-radius: 12px;
    padding: 8px;
}

hr {
    border-color: #17466F !important;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------
def normalize_columns(df):
    """Make column names easier to match."""
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace("\ufeff", "", regex=False)
        .str.replace(".", " ", regex=False)
        .str.replace("_", " ", regex=False)
    )
    return df


def find_column(df, candidates):
    """Return the first matching column from candidate names."""
    normalized = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for candidate in candidates:
        key = candidate.strip().lower()
        if key in normalized:
            return normalized[key]

    # Partial matching as a fallback
    for col in df.columns:
        col_lower = str(col).lower()
        for candidate in candidates:
            if candidate.lower() in col_lower:
                return col

    return None


@st.cache_data
def load_data():
    # Preferred file: already-created RFM/customer segment output
    segment_file = "output/customer_segments.csv"

    try:
        df = pd.read_csv(segment_file)
    except FileNotFoundError:
        # Fallback to cleaned transaction data
        cleaned_file = "output/cleaned_online_retail.csv"

        try:
            df = pd.read_csv(cleaned_file)
        except FileNotFoundError:
            st.error(
                "Dataset not found. Please make sure either "
                "'output/customer_segments.csv' or "
                "'output/cleaned_online_retail.csv' exists."
            )
            st.stop()

    df = normalize_columns(df)

    # Detect important columns
    customer_col = find_column(
        df,
        ["Customer ID", "CustomerID", "Customer Id"]
    )

    segment_col = find_column(
        df,
        ["Customer Segment", "Segment", "CustomerSegment"]
    )

    revenue_col = find_column(
        df,
        ["Monetary", "Total Revenue", "Revenue", "Sales", "Amount"]
    )

    frequency_col = find_column(
        df,
        ["Frequency", "Purchase Frequency", "Total Orders"]
    )

    recency_col = find_column(
        df,
        ["Recency", "Days Since Last Purchase"]
    )

    rfm_score_col = find_column(
        df,
        ["RFM Score", "RFMSCORE", "RFMScore"]
    )

    # If this is transaction-level data, create customer-level RFM
    if segment_col is None or revenue_col is None or frequency_col is None:
        date_col = find_column(
            df,
            ["Invoice Date", "InvoiceDate", "Order Date", "Date"]
        )
        quantity_col = find_column(df, ["Quantity"])
        price_col = find_column(
            df,
            ["Price", "Unit Price", "UnitPrice"]
        )

        if customer_col and date_col and quantity_col and price_col:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df[quantity_col] = pd.to_numeric(df[quantity_col], errors="coerce").fillna(0)
            df[price_col] = pd.to_numeric(df[price_col], errors="coerce").fillna(0)
            df["Revenue"] = df[quantity_col] * df[price_col]

            df = df.dropna(subset=[customer_col, date_col])

            snapshot_date = df[date_col].max() + pd.Timedelta(days=1)

            customer_df = (
                df.groupby(customer_col)
                .agg(
                    Recency=(date_col, lambda x: (snapshot_date - x.max()).days),
                    Frequency=(date_col, "nunique"),
                    Monetary=("Revenue", "sum")
                )
                .reset_index()
            )

            # Create simple RFM scores
            customer_df["R_Score"] = pd.qcut(
                customer_df["Recency"].rank(method="first"),
                5,
                labels=[5, 4, 3, 2, 1]
            ).astype(int)

            customer_df["F_Score"] = pd.qcut(
                customer_df["Frequency"].rank(method="first"),
                5,
                labels=[1, 2, 3, 4, 5]
            ).astype(int)

            customer_df["M_Score"] = pd.qcut(
                customer_df["Monetary"].rank(method="first"),
                5,
                labels=[1, 2, 3, 4, 5]
            ).astype(int)

            customer_df["RFM Score"] = (
                customer_df["R_Score"].astype(str)
                + customer_df["F_Score"].astype(str)
                + customer_df["M_Score"].astype(str)
            )

            def segment_customer(row):
                r, f, m = row["R_Score"], row["F_Score"], row["M_Score"]

                if r >= 4 and f >= 4 and m >= 4:
                    return "Champions"
                if r >= 3 and f >= 4:
                    return "Loyal Customers"
                if r >= 4 and f <= 2:
                    return "New Customers"
                if r <= 2 and f >= 3 and m >= 3:
                    return "At Risk"
                if r <= 2 and f <= 2 and m <= 2:
                    return "Lost Customers"
                return "Potential Loyalists"

            customer_df["Customer Segment"] = customer_df.apply(
                segment_customer,
                axis=1
            )

            df = customer_df

    # Re-detect after possible aggregation
    customer_col = find_column(df, ["Customer ID", "CustomerID", "Customer Id"])
    segment_col = find_column(df, ["Customer Segment", "Segment", "CustomerSegment"])
    revenue_col = find_column(df, ["Monetary", "Total Revenue", "Revenue", "Sales", "Amount"])
    frequency_col = find_column(df, ["Frequency", "Purchase Frequency", "Total Orders"])
    recency_col = find_column(df, ["Recency", "Days Since Last Purchase"])
    rfm_score_col = find_column(df, ["RFM Score", "RFMSCORE", "RFMScore"])

    required = {
        "Customer ID": customer_col,
        "Customer Segment": segment_col,
        "Revenue/Monetary": revenue_col,
        "Frequency": frequency_col,
        "Recency": recency_col
    }

    missing = [name for name, col in required.items() if col is None]

    if missing:
        st.error("Required customer/RFM columns could not be detected.")
        st.write("Missing:", missing)
        st.write("Available columns:", df.columns.tolist())
        st.stop()

    # Standardize names used by the dashboard
    rename_map = {
        customer_col: "Customer ID",
        segment_col: "Customer Segment",
        revenue_col: "Revenue",
        frequency_col: "Frequency",
        recency_col: "Recency"
    }

    if rfm_score_col is not None:
        rename_map[rfm_score_col] = "RFM Score"

    df = df.rename(columns=rename_map)

    for col in ["Revenue", "Frequency", "Recency"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df


df = load_data()

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.title("👥 Customer Segmentation Analysis")
st.markdown("### RFM-Based Customer Behavior & Revenue Analysis")

# ---------------------------------------------------------
# Sidebar Filters
# ---------------------------------------------------------
st.sidebar.header("🔎 Filters")

segments = sorted(df["Customer Segment"].dropna().unique().tolist())

selected_segments = st.sidebar.multiselect(
    "Customer Segment",
    segments,
    default=segments
)

filtered_df = df[
    df["Customer Segment"].isin(selected_segments)
].copy()

# ---------------------------------------------------------
# KPIs
# ---------------------------------------------------------
total_customers = filtered_df["Customer ID"].nunique()
total_revenue = filtered_df["Revenue"].sum()
avg_revenue = (
    filtered_df["Revenue"].mean()
    if not filtered_df.empty else 0
)
avg_frequency = (
    filtered_df["Frequency"].mean()
    if not filtered_df.empty else 0
)
avg_recency = (
    filtered_df["Recency"].mean()
    if not filtered_df.empty else 0
)

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Total Customers", f"{total_customers:,}")
c2.metric("Total Revenue", f"${total_revenue:,.2f}")
c3.metric("Avg. Revenue / Customer", f"${avg_revenue:,.2f}")
c4.metric("Avg. Purchase Frequency", f"{avg_frequency:.2f}")
c5.metric("Avg. Recency", f"{avg_recency:.1f} days")

st.divider()

# ---------------------------------------------------------
# Segment Distribution + Revenue by Segment
# ---------------------------------------------------------
col1, col2 = st.columns(2)

segment_distribution = (
    filtered_df
    .groupby("Customer Segment")["Customer ID"]
    .nunique()
    .reset_index(name="Customers")
)

fig_distribution = px.pie(
    segment_distribution,
    names="Customer Segment",
    values="Customers",
    hole=0.45,
    title="Customer Segment Distribution"
)

fig_distribution.update_layout(
    paper_bgcolor="#081B36",
    plot_bgcolor="#081B36",
    font_color="white",
    title_font_color="white"
)

col1.plotly_chart(
    fig_distribution,
    use_container_width=True
)

segment_revenue = (
    filtered_df
    .groupby("Customer Segment")["Revenue"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

fig_revenue = px.bar(
    segment_revenue,
    x="Customer Segment",
    y="Revenue",
    title="Revenue by Customer Segment",
    text_auto=".2s"
)

fig_revenue.update_layout(
    paper_bgcolor="#081B36",
    plot_bgcolor="#081B36",
    font_color="white",
    title_font_color="white",
    xaxis=dict(gridcolor="#1E3A5F"),
    yaxis=dict(gridcolor="#1E3A5F")
)

fig_revenue.update_traces(marker_color="#1479E8")

col2.plotly_chart(
    fig_revenue,
    use_container_width=True
)

# ---------------------------------------------------------
# Purchase Frequency + Recency by Segment
# ---------------------------------------------------------
col1, col2 = st.columns(2)

segment_frequency = (
    filtered_df
    .groupby("Customer Segment")["Frequency"]
    .mean()
    .reset_index()
)

fig_frequency = px.bar(
    segment_frequency,
    x="Customer Segment",
    y="Frequency",
    title="Average Purchase Frequency by Segment",
    text_auto=".2f"
)

fig_frequency.update_layout(
    paper_bgcolor="#081B36",
    plot_bgcolor="#081B36",
    font_color="white",
    title_font_color="white"
)

fig_frequency.update_traces(marker_color="#00A8FF")

col1.plotly_chart(
    fig_frequency,
    use_container_width=True
)

segment_recency = (
    filtered_df
    .groupby("Customer Segment")["Recency"]
    .mean()
    .reset_index()
)

fig_recency = px.bar(
    segment_recency,
    x="Customer Segment",
    y="Recency",
    title="Average Recency by Segment",
    text_auto=".1f"
)

fig_recency.update_layout(
    paper_bgcolor="#081B36",
    plot_bgcolor="#081B36",
    font_color="white",
    title_font_color="white"
)

fig_recency.update_traces(marker_color="#3B82F6")

col2.plotly_chart(
    fig_recency,
    use_container_width=True
)

# ---------------------------------------------------------
# Top 10 Customers
# ---------------------------------------------------------
st.subheader("🏆 Top 10 Customers by Revenue")

top_customers = (
    filtered_df
    .groupby("Customer ID")
    .agg(
        Total_Revenue=("Revenue", "sum"),
        Total_Orders=("Frequency", "sum")
    )
    .sort_values("Total_Revenue", ascending=False)
    .head(10)
    .reset_index()
)

st.dataframe(
    top_customers,
    use_container_width=True,
    hide_index=True
)

# ---------------------------------------------------------
# RFM Scatter Plot
# ---------------------------------------------------------
if not filtered_df.empty:
    fig_scatter = px.scatter(
        filtered_df,
        x="Frequency",
        y="Revenue",
        size="Revenue",
        color="Customer Segment",
        hover_data=["Customer ID", "Recency"],
        title="Customer Segmentation: Frequency vs Revenue"
    )

    fig_scatter.update_layout(
        paper_bgcolor="#081B36",
        plot_bgcolor="#081B36",
        font_color="white",
        title_font_color="white",
        xaxis=dict(gridcolor="#1E3A5F"),
        yaxis=dict(gridcolor="#1E3A5F")
    )

    st.plotly_chart(
        fig_scatter,
        use_container_width=True
    )

# ---------------------------------------------------------
# Data Preview
# ---------------------------------------------------------
with st.expander("📋 View Customer Segmentation Data"):
    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Global Plastic Pollution and Recycling Trends Analysis",
    page_icon="♻️",
    layout="wide"
)

# =========================================================
# LIGHT THEME
# =========================================================

st.markdown("""
<style>
.stApp {
    background-color: #F5F7FA;
    color: #263445;
}
[data-testid="stHeader"] {
    background-color: #F5F7FA;
}
[data-testid="stSidebar"] {
    background-color: #EAF0F6;
}
h1, h2, h3, h4 {
    color: #183B56 !important;
}
p, label, span, li {
    color: #34495E;
}
[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #DCE4EC;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.04);
}
[data-testid="stMetricLabel"] {
    color: #526579 !important;
}
[data-testid="stMetricValue"] {
    color: #183B56 !important;
}
.stTabs [data-baseweb="tab"] {
    color: #34495E;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    color: #087E8B !important;
}
div[data-testid="stAlert"] {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# Chart colours
COLORS = {
    "Recycled": "#16A085",
    "Incinerated": "#E9A23B",
    "Mismanaged": "#E76F51",
    "Landfilled": "#4776B4"
}

PALETTE = [
    "#16A085", "#4776B4", "#E9A23B",
    "#E76F51", "#8E6BBF", "#48A9A6",
    "#D17A9C", "#718096"
]

def chart_layout(fig, height=430):
    fig.update_layout(
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#34495E", size=12),
        title_font=dict(color="#183B56", size=19),
        margin=dict(l=30, r=25, t=65, b=35),
        legend_title_text="",
        hovermode="closest"
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#DCE4EC"
    )
    fig.update_yaxes(
        gridcolor="#E8EDF2",
        zerolinecolor="#DCE4EC"
    )
    return fig

# =========================================================
# HEADER
# =========================================================

st.title("♻️ Global Plastic Pollution and Recycling Trends Analysis")
st.markdown(
    "### Understanding plastic waste generation and management patterns"
)
st.caption(
    "Interactive data analysis | Data preprocessing | Statistical visualization"
)

# =========================================================
# DATA UPLOAD
# =========================================================

st.sidebar.title("Dashboard Settings")

st.sidebar.subheader("1. Dataset")

uploaded = st.sidebar.file_uploader(
    "Upload CSV or Excel",
    type=["csv", "xlsx"]
)

try:
    if uploaded is not None:
        if uploaded.name.endswith(".xlsx"):
            raw = pd.read_excel(uploaded)
        else:
            raw = pd.read_csv(uploaded)
    else:
        raw = pd.read_csv("data/plastic-fate.csv")

except Exception as e:
    st.error(f"Dataset loading failed: {e}")
    st.stop()

if raw.empty:
    st.error("The dataset is empty.")
    st.stop()

# =========================================================
# COLUMN DETECTION
# =========================================================

def detect(words, cols):
    for col in cols:
        if any(word in str(col).lower() for word in words):
            return col
    return None

cols = raw.columns.tolist()

entity_default = detect(
    ["entity", "country", "region"],
    cols
)

year_default = detect(
    ["year", "date", "time"],
    cols
)

st.sidebar.subheader("2. Column Mapping")

entity_options = ["None"] + cols
year_options = ["None"] + cols

entity_choice = st.sidebar.selectbox(
    "Entity / country column",
    entity_options,
    index=entity_options.index(entity_default)
    if entity_default else 0
)

year_choice = st.sidebar.selectbox(
    "Year / date column",
    year_options,
    index=year_options.index(year_default)
    if year_default else 0
)

entity_col = None if entity_choice == "None" else entity_choice
year_col = None if year_choice == "None" else year_choice

# =========================================================
# PREPROCESSING CONTROLS
# =========================================================

st.sidebar.subheader("3. Data Preprocessing")

missing_option = st.sidebar.selectbox(
    "Missing-value treatment",
    [
        "Preserve missing values",
        "Drop rows with missing values",
        "Fill numeric with median and categorical with mode",
        "Fill categorical missing values with Not applicable"
    ]
)

remove_duplicates = st.sidebar.checkbox(
    "Remove duplicate records",
    value=True
)

outlier_option = st.sidebar.selectbox(
    "Outlier treatment",
    [
        "Detect only",
        "IQR capping"
    ]
)

encoding_option = st.sidebar.selectbox(
    "Categorical encoding",
    [
        "None",
        "Label encoding",
        "One-hot encoding"
    ]
)

scaling_option = st.sidebar.selectbox(
    "Numerical scaling",
    [
        "None",
        "Min-Max scaling",
        "Standard scaling"
    ]
)

# =========================================================
# BASIC CLEANING
# =========================================================

clean = raw.copy()

# Remove unnecessary spaces in column names
clean.columns = clean.columns.astype(str).str.strip()

# Remove unnecessary spaces in text data
for col in clean.select_dtypes(include=["object"]).columns:
    clean[col] = clean[col].apply(
        lambda x: x.strip() if isinstance(x, str) else x
    )

# Correct numeric data types
if year_col and year_col in clean.columns:
    clean[year_col] = pd.to_numeric(
        clean[year_col], errors="coerce"
    )

for col in clean.columns:
    if col.lower() in [
        "recycled", "incinerated", "mismanaged", "landfilled"
    ]:
        clean[col] = pd.to_numeric(
            clean[col], errors="coerce"
        )

# =========================================================
# MISSING VALUES
# =========================================================

missing_before = int(clean.isna().sum().sum())
duplicates_before = int(clean.duplicated().sum())

missing_details = clean.isna().sum()

if missing_option == "Drop rows with missing values":
    clean = clean.dropna()

elif missing_option == "Fill numeric with median and categorical with mode":

    for col in clean.columns:

        if clean[col].isna().any():

            if pd.api.types.is_numeric_dtype(clean[col]):
                clean[col] = clean[col].fillna(
                    clean[col].median()
                )
            else:
                modes = clean[col].mode()
                if not modes.empty:
                    clean[col] = clean[col].fillna(
                        modes.iloc[0]
                    )

elif missing_option == "Fill categorical missing values with Not applicable":

    for col in clean.select_dtypes(
        include=["object", "category"]
    ).columns:
        clean[col] = clean[col].fillna("Not applicable")

# =========================================================
# DUPLICATE REMOVAL
# =========================================================

if remove_duplicates:
    clean = clean.drop_duplicates()

duplicates_after = int(clean.duplicated().sum())

# =========================================================
# OUTLIER DETECTION AND TREATMENT
# =========================================================

measure_candidates = [
    c for c in clean.columns
    if c.lower() in [
        "recycled", "incinerated", "mismanaged", "landfilled"
    ]
]

outlier_report = []

for col in measure_candidates:

    if not pd.api.types.is_numeric_dtype(clean[col]):
        continue

    q1 = clean[col].quantile(0.25)
    q3 = clean[col].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    count = int(
        ((clean[col] < lower) | (clean[col] > upper)).sum()
    )

    outlier_report.append({
        "Variable": col,
        "Outlier Count": count,
        "Lower Limit": round(lower, 2),
        "Upper Limit": round(upper, 2)
    })

    if outlier_option == "IQR capping":
        clean[col] = clean[col].clip(lower, upper)

outlier_df = pd.DataFrame(outlier_report)

# This is the cleaned dataset used for analysis.
# It remains in original measurement units.
analysis = clean.copy()

# =========================================================
# NUMERICAL AND CATEGORICAL COLUMNS
# =========================================================

if entity_col not in analysis.columns:
    entity_col = None

if year_col not in analysis.columns:
    year_col = None

numeric_cols = analysis.select_dtypes(
    include=np.number
).columns.tolist()

if year_col in numeric_cols:
    numeric_cols.remove(year_col)

measure_cols = [
    c for c in measure_candidates
    if c in analysis.columns
    and pd.api.types.is_numeric_dtype(analysis[c])
]

if not measure_cols:
    measure_cols = numeric_cols.copy()

# =========================================================
# FILTERS
# =========================================================

st.sidebar.subheader("4. Analysis Filters")

if entity_col:

    entity_values = sorted(
        analysis[entity_col].dropna().astype(str).unique()
    )

    selected_entities = st.sidebar.multiselect(
        "Choose entities",
        entity_values,
        default=entity_values
    )

    if selected_entities:
        analysis = analysis[
            analysis[entity_col].astype(str).isin(
                selected_entities
            )
        ]
    else:
        analysis = analysis.iloc[0:0]

if year_col and pd.api.types.is_numeric_dtype(analysis[year_col]):

    years = analysis[year_col].dropna()

    if not years.empty:
        min_year = int(years.min())
        max_year = int(years.max())

        year_range = st.sidebar.slider(
            "Select year range",
            min_year,
            max_year,
            (min_year, max_year)
        )

        analysis = analysis[
            analysis[year_col].between(
                year_range[0], year_range[1]
            )
        ]

# =========================================================
# PREPARE DOWNLOADABLE PROCESSED DATA
# =========================================================

processed = clean.copy()

if encoding_option == "Label encoding":

    for col in processed.select_dtypes(
        include=["object", "category"]
    ).columns:
        processed[col] = processed[col].astype(
            "category"
        ).cat.codes

elif encoding_option == "One-hot encoding":

    categorical = processed.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    processed = pd.get_dummies(
        processed,
        columns=categorical,
        dtype=int
    )

if scaling_option != "None":

    scale_cols = processed.select_dtypes(
        include=np.number
    ).columns.tolist()

    if year_col in scale_cols:
        scale_cols.remove(year_col)

    if scale_cols:
        scaler = (
            MinMaxScaler()
            if scaling_option == "Min-Max scaling"
            else StandardScaler()
        )

        processed[scale_cols] = scaler.fit_transform(
            processed[scale_cols]
        )

# =========================================================
# OVERVIEW
# =========================================================

st.success(
    f"Dataset connected successfully: "
    f"{len(raw)} original records and {len(raw.columns)} columns."
)

st.subheader("📌 Dataset Overview")

a, b, c, d = st.columns(4)

a.metric("Original Records", f"{len(raw):,}")
b.metric("Cleaned Records", f"{len(clean):,}")
c.metric("Original Missing Values", missing_before)
d.metric("Duplicates Removed", len(raw) - len(raw.drop_duplicates())
         if remove_duplicates else 0)

st.caption(
    f"Current filtered analysis: {len(analysis)} records"
)

st.divider()

# =========================================================
# TABS
# =========================================================

tabs = st.tabs([
    "Overview",
    "Management Comparison",
    "Trend Analysis",
    "Distribution",
    "Correlation",
    "Preprocessing"
])

# =========================================================
# TAB 1: OVERVIEW
# =========================================================

with tabs[0]:

    st.subheader("Global Plastic Waste Overview")

    if measure_cols:

        total_values = analysis[measure_cols].sum()

        overview = total_values.reset_index()
        overview.columns = ["Method", "Amount"]

        fig = px.bar(
            overview,
            x="Method",
            y="Amount",
            color="Method",
            color_discrete_map=COLORS,
            text_auto=".2s",
            title="Total Plastic Waste by Management Method"
        )

        chart_layout(fig)
        st.plotly_chart(fig, use_container_width=True)

        left, right = st.columns(2)

        with left:

            fig2 = px.pie(
                overview,
                names="Method",
                values="Amount",
                hole=0.5,
                color="Method",
                color_discrete_map=COLORS,
                title="Share of Waste Management Methods"
            )

            fig2.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )

            chart_layout(fig2)
            st.plotly_chart(fig2, use_container_width=True)

        with right:

            if entity_col:

                entity_totals = (
                    analysis.groupby(entity_col)[measure_cols]
                    .sum()
                    .sum(axis=1)
                    .sort_values(ascending=False)
                    .reset_index()
                )

                entity_totals.columns = [
                    "Entity", "Total Waste"
                ]

                fig3 = px.bar(
                    entity_totals,
                    x="Total Waste",
                    y="Entity",
                    orientation="h",
                    color="Total Waste",
                    color_continuous_scale="Teal",
                    title="Total Waste by Entity",
                    text_auto=".2s"
                )

                fig3.update_layout(
                    yaxis={"categoryorder": "total ascending"}
                )

                chart_layout(fig3)
                st.plotly_chart(
                    fig3,
                    use_container_width=True
                )

        st.subheader("Key Statistical Summary")

        st.dataframe(
            analysis[measure_cols].describe().round(2),
            use_container_width=True
        )

    else:
        st.warning("No suitable waste measurement columns found.")

# =========================================================
# TAB 2: MANAGEMENT COMPARISON
# =========================================================

with tabs[1]:

    st.subheader("Comparing Waste Management Methods")

    if measure_cols:

        left, right = st.columns(2)

        with left:

            fig = px.box(
                analysis[measure_cols].melt(
                    var_name="Method",
                    value_name="Amount"
                ),
                x="Method",
                y="Amount",
                color="Method",
                color_discrete_map=COLORS,
                title="Waste Amount Distribution by Method"
            )

            chart_layout(fig)
            st.plotly_chart(fig, use_container_width=True)

        with right:

            composition = analysis[measure_cols].sum()

            percent = (
                composition / composition.sum() * 100
            ).reset_index()

            percent.columns = ["Method", "Percentage"]

            fig = px.bar(
                percent,
                x="Method",
                y="Percentage",
                color="Method",
                color_discrete_map=COLORS,
                text_auto=".1f",
                title="Percentage Contribution of Each Method"
            )

            fig.update_layout(
                yaxis_title="Percentage (%)"
            )

            chart_layout(fig)
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Management Method Ranking")

        ranking = (
            analysis[measure_cols].sum()
            .sort_values(ascending=False)
            .reset_index()
        )

        ranking.columns = ["Method", "Total Amount"]
        ranking.insert(
            0, "Rank", range(1, len(ranking) + 1)
        )

        st.dataframe(
            ranking,
            use_container_width=True,
            hide_index=True
        )

# =========================================================
# TAB 3: TREND ANALYSIS
# =========================================================

with tabs[2]:

    st.subheader("Changes in Plastic Waste Over Time")

    if year_col and measure_cols:

        trend_data = analysis.copy()

        trend_data[year_col] = pd.to_numeric(
            trend_data[year_col],
            errors="coerce"
        )

        trend_data = trend_data.dropna(
            subset=[year_col]
        )

        trend_data = trend_data.groupby(
            year_col,
            as_index=False
        )[measure_cols].sum()

        trend_data = trend_data.sort_values(year_col)

        method = st.selectbox(
            "Choose a management method",
            measure_cols,
            key="trend_method"
        )

        fig = px.line(
            trend_data,
            x=year_col,
            y=method,
            markers=True,
            title=f"Year-wise Trend: {method}",
            color_discrete_sequence=[COLORS.get(method, "#4776B4")]
        )

        fig.update_traces(
            line_width=3,
            marker_size=8
        )

        chart_layout(fig)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Combined Management Trends")

        long_trend = trend_data.melt(
            id_vars=year_col,
            value_vars=measure_cols,
            var_name="Method",
            value_name="Amount"
        )

        fig2 = px.line(
            long_trend,
            x=year_col,
            y="Amount",
            color="Method",
            color_discrete_map=COLORS,
            markers=True,
            title="All Waste Management Methods Over Time"
        )

        chart_layout(fig2)
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Waste Composition Over Time")

        area_data = trend_data.melt(
            id_vars=year_col,
            value_vars=measure_cols,
            var_name="Method",
            value_name="Amount"
        )

        fig3 = px.area(
            area_data,
            x=year_col,
            y="Amount",
            color="Method",
            color_discrete_map=COLORS,
            title="Stacked Area: Waste Management Over Time"
        )

        chart_layout(fig3)
        st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Year-wise Values")
        st.dataframe(
            trend_data.round(2),
            use_container_width=True
        )

    else:
        st.info("A numeric year/date column and waste measures are needed.")

# =========================================================
# TAB 4: DISTRIBUTION
# =========================================================

with tabs[3]:

    st.subheader("Statistical Distribution Analysis")

    if measure_cols:

        selected_variable = st.selectbox(
            "Select a waste management variable",
            measure_cols,
            key="distribution_variable"
        )

        left, right = st.columns(2)

        with left:

            fig = px.histogram(
                analysis,
                x=selected_variable,
                nbins=20,
                marginal="rug",
                color_discrete_sequence=["#4776B4"],
                title=f"Frequency Distribution: {selected_variable}"
            )

            chart_layout(fig)
            st.plotly_chart(fig, use_container_width=True)

        with right:

            fig = px.box(
                analysis,
                y=selected_variable,
                points="all",
                color_discrete_sequence=["#E9A23B"],
                title=f"Box Plot: {selected_variable}"
            )

            chart_layout(fig)
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Descriptive Statistics")

        st.dataframe(
            analysis[measure_cols].describe().round(2),
            use_container_width=True
        )

# =========================================================
# TAB 5: CORRELATION
# =========================================================

with tabs[4]:

    st.subheader("Relationships Between Variables")

    correlation_cols = analysis.select_dtypes(
        include=np.number
    ).columns.tolist()

    if len(correlation_cols) >= 2:

        corr = analysis[correlation_cols].corr()

        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Heatmap",
            aspect="auto"
        )

        chart_layout(fig, 500)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Explore Variable Relationships")

        xcol, ycol = st.columns(2)

        with xcol:
            x_variable = st.selectbox(
                "X-axis",
                correlation_cols
            )

        y_options = [
            c for c in correlation_cols
            if c != x_variable
        ]

        with ycol:
            y_variable = st.selectbox(
                "Y-axis",
                y_options
            )

        scatter = analysis[
            [x_variable, y_variable]
        ].dropna()

        fig2 = px.scatter(
            scatter,
            x=x_variable,
            y=y_variable,
            opacity=0.75,
            color_discrete_sequence=["#16A085"],
            title=f"{x_variable} vs {y_variable}"
        )

        chart_layout(fig2)
        st.plotly_chart(fig2, use_container_width=True)

        corr_value = scatter.corr().iloc[0, 1]

        st.metric(
            "Pearson Correlation",
            f"{corr_value:.3f}"
        )

        st.caption(
            "Correlation indicates association, not causation."
        )

    else:
        st.info("At least two numerical variables are required.")

# =========================================================
# TAB 6: PREPROCESSING
# =========================================================

with tabs[5]:

    st.subheader("Data Preprocessing and Cleaning")

    st.markdown("### 1. Original Dataset")

    a, b, c = st.columns(3)

    a.metric("Original Rows", len(raw))
    b.metric("Original Missing Values", missing_before)
    c.metric("Original Duplicate Rows", duplicates_before)

    st.markdown("### 2. Missing Value Analysis")

    missing_report = pd.DataFrame({
        "Column": raw.columns,
        "Missing Values": raw.isna().sum().values,
        "Missing Percentage": (
            raw.isna().mean().values * 100
        ).round(2)
    })

    fig = px.bar(
        missing_report,
        x="Column",
        y="Missing Values",
        color="Missing Values",
        color_continuous_scale="Teal",
        title="Missing Values in Each Column",
        text_auto=True
    )

    chart_layout(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        missing_report,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### 3. Outlier Detection")

    if not outlier_df.empty:

        st.dataframe(
            outlier_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No numeric waste measurement columns detected.")

    st.markdown("### 4. Before and After Preprocessing")

    comparison = pd.DataFrame({
        "Measure": [
            "Rows",
            "Columns",
            "Missing Values",
            "Duplicate Rows"
        ],
        "Before": [
            len(raw),
            len(raw.columns),
            int(raw.isna().sum().sum()),
            int(raw.duplicated().sum())
        ],
        "After": [
            len(clean),
            len(clean.columns),
            int(clean.isna().sum().sum()),
            int(clean.duplicated().sum())
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### 5. Preprocessing Techniques Applied")

    st.write(f"**Text cleaning:** Removed unnecessary spaces")
    st.write(f"**Data type correction:** Numeric year and measurement columns")
    st.write(f"**Missing value treatment:** {missing_option}")
    st.write(f"**Duplicate removal:** {'Enabled' if remove_duplicates else 'Disabled'}")
    st.write(f"**Outlier treatment:** {outlier_option}")
    st.write(f"**Categorical encoding:** {encoding_option}")
    st.write(f"**Numerical scaling:** {scaling_option}")

    st.markdown("### 6. Processed Dataset Preview")

    st.dataframe(
        processed.head(100),
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download Preprocessed Dataset",
        data=processed.to_csv(index=False).encode("utf-8"),
        file_name="plastic_waste_preprocessed.csv",
        mime="text/csv"
    )

    st.download_button(
        "⬇️ Download Cleaned Dataset (Original Scale)",
        data=clean.to_csv(index=False).encode("utf-8"),
        file_name="plastic_waste_cleaned.csv",
        mime="text/csv"
    )

    st.markdown("### 7. Final Dataset")
    st.caption(
        "The cleaned dataset retains the original measurement units. "
        "Encoding and scaling are applied only to the separate "
        "preprocessed download."
    )


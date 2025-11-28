# ============================================================
# 🐼 Assignment 1 – Streamlit Data Science EDA App (Dashboard Edition)
# ============================================================
# Features:
#   ✅ Upload CSV / Excel
#   ✅ Overview cards (rows, columns, missing, duplicates)
#   ✅ Data preview + .info() + .describe()
#   ✅ Column selection (multiselect)
#   ✅ Multiple graph types (seaborn + matplotlib)
#   ✅ Simple query interface (Top 5 categories / calls > N)
#   ✅ Dashboard-style layout with tabs & custom styling
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

# -------------------- Page Configuration --------------------
st.set_page_config(
    page_title="Data Science EDA Dashboard",
    layout="wide",
    page_icon="📊",
    initial_sidebar_state="expanded"
)

# -------------------- Custom CSS ----------------------------
# A bit of CSS to make it feel more like a dashboard
st.markdown(
    """
    <style>
        /* Make the main background slightly grey */
        .main {
            background-color: #f5f5f7;
        }

        /* Style for metric "cards" */
        .stat-card {
            padding: 1rem 1.2rem;
            border-radius: 0.8rem;
            background: white;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
            border: 1px solid #e5e7eb;
        }

        .stat-title {
            font-size: 0.85rem;
            color: #6b7280;
            margin-bottom: 0.25rem;
        }

        .stat-value {
            font-size: 1.3rem;
            font-weight: 700;
            color: #111827;
        }

        /* Remove top padding a bit */
        .block-container {
            padding-top: 1rem;
            padding-bottom: 1.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------- Global Style for seaborn --------------
sns.set(style="whitegrid")

# -------------------- App Header ----------------------------
st.markdown(
    """
    <h1 style="margin-bottom:0;">
        📊 Data Science EDA Dashboard
    </h1>
    <p style="color:#6b7280; margin-top:0.2rem;">
        Upload your dataset, explore the structure, and visualise patterns interactively.
    </p>
    """,
    unsafe_allow_html=True
)

# -------------------- Sidebar: File Uploader ----------------
st.sidebar.header("1️⃣ Upload Your Dataset")
st.sidebar.write("Supported formats: **CSV, XLSX, XLS**")

uploaded_file = st.sidebar.file_uploader(
    "Choose a file",
    type=["csv", "xlsx", "xls"]
)

# Optional: Sidebar note / tips
st.sidebar.markdown("---")
st.sidebar.subheader("💡 Tips")
st.sidebar.write(
    "- Start with a small CSV to test\n"
    "- Use the tabs above to navigate:\n"
    "  - **Overview** → structure & summary\n"
    "  - **Visuals** → charts\n"
    "  - **Smart Queries** → quick insights\n"
    "  - **Data Table** → full data"
)

# ============================================================
#               MAIN LOGIC (only if file uploaded)
# ============================================================
if uploaded_file is not None:

    # -------- Read CSV / Excel safely -----------------------
    try:
        file_name = uploaded_file.name.lower()

        if file_name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        # 🔧 Fix 1: convert any mixed-type columns (e.g., numbers + strings) to string
        for col in df.columns:
            # If column has more than one underlying Python type, cast to string
            if df[col].map(type).nunique() > 1:
                df[col] = df[col].astype(str)

        # 🔧 Fix 2: if there's a 'state' column, force it to string (for safety)
        if "state" in df.columns:
            df["state"] = df["state"].astype(str)

        # Optional: convert boolean columns to string (avoids plotting issues)
        bool_cols = df.select_dtypes(include=["bool"]).columns
        df[bool_cols] = df[bool_cols].astype(str)

    except Exception as e:
        st.error("❌ Could not read the file. Please check the file format.")
        st.exception(e)
        st.stop()

    # Quick info for later
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    # =======================================================
    #                     TABS LAYOUT
    # =======================================================
    tab_overview, tab_visuals, tab_queries, tab_data = st.tabs(
        ["📋 Overview", "📊 Visuals", "🧠 Smart Queries", "🔍 Data Table"]
    )

    # =======================================================
    #                    TAB 1: OVERVIEW
    # =======================================================
    with tab_overview:
        st.success("✅ File uploaded successfully!")

        # ----- Top Metric Cards --------------------------------
        col_a, col_b, col_c, col_d = st.columns(4)

        total_rows = df.shape[0]
        total_cols = df.shape[1]
        total_missing = int(df.isna().sum().sum())
        total_duplicates = int(df.duplicated().sum())

        with col_a:
            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="stat-title">Rows</div>
                    <div class="stat-value">{total_rows}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col_b:
            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="stat-title">Columns</div>
                    <div class="stat-value">{total_cols}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col_c:
            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="stat-title">Missing Values (Total)</div>
                    <div class="stat-value">{total_missing}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col_d:
            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="stat-title">Duplicate Rows</div>
                    <div class="stat-value">{total_duplicates}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("### 👀 Quick Preview")
        st.dataframe(df.head())

        # Two-column layout for summary & info
        left_col, right_col = st.columns([1.2, 1])

        with left_col:
            st.markdown("### 📈 Statistical Summary (Numerical)")
            if numeric_cols:
                st.dataframe(df.describe())
            else:
                st.info("No numerical columns found in this dataset.")

            st.markdown("### 🔡 Summary for Categorical Columns")
            try:
                st.dataframe(df.describe(include="object"))
            except ValueError:
                st.info("No categorical / object columns found in this dataset.")

        with right_col:
            st.markdown("### 🔍 Missing Values by Column")
            with st.expander("Click to view missing values per column", expanded=True):
                st.write(df.isna().sum())

            st.markdown("### ℹ️ DataFrame Info")
            buffer = io.StringIO()
            df.info(buf=buffer)
            info_str = buffer.getvalue()
            st.text(info_str)

    # =======================================================
    #                    TAB 2: VISUALS
    # =======================================================
    with tab_visuals:
        st.markdown("### 🎨 Data Visualisation Studio")

        st.write(
            "Choose a plot type and select the appropriate columns. "
            "Charts are generated using **seaborn + matplotlib**."
        )

        plot_type = st.selectbox(
            "Choose a plot type:",
            ["Histogram", "Boxplot", "Scatter Plot", "Bar Plot (Counts)", "Correlation Heatmap"]
        )

        # ------------- Histogram & Boxplot ------------------
        if plot_type in ["Histogram", "Boxplot"]:
            if not numeric_cols:
                st.warning("No numerical columns available for this plot type.")
            else:
                num_col = st.selectbox("Select a numerical column:", options=numeric_cols)

                fig, ax = plt.subplots(figsize=(8, 4))

                if plot_type == "Histogram":
                    sns.histplot(data=df, x=num_col, kde=True, ax=ax)
                    ax.set_title(f"Histogram of {num_col}")
                else:
                    sns.boxplot(data=df, x=num_col, ax=ax)
                    ax.set_title(f"Boxplot of {num_col}")

                st.pyplot(fig)

        # ------------- Scatter Plot -------------------------
        elif plot_type == "Scatter Plot":
            if len(numeric_cols) < 2:
                st.warning("Need at least TWO numerical columns for a scatter plot.")
            else:
                col_left, col_right = st.columns(2)
                with col_left:
                    x_col = st.selectbox("X-axis (numeric):", options=numeric_cols, key="scatter_x")
                with col_right:
                    y_col = st.selectbox("Y-axis (numeric):", options=numeric_cols, key="scatter_y")

                fig, ax = plt.subplots(figsize=(8, 4))
                sns.scatterplot(data=df, x=x_col, y=y_col, ax=ax)
                ax.set_title(f"Scatter Plot of {y_col} vs {x_col}")
                st.pyplot(fig)

        # ------------- Bar Plot (Counts) --------------------
        elif plot_type == "Bar Plot (Counts)":
            if not categorical_cols:
                st.warning("No categorical columns available for count plot.")
            else:
                cat_col = st.selectbox("Select a categorical column:", options=categorical_cols)

                fig, ax = plt.subplots(figsize=(8, 4))
                sns.countplot(data=df, x=cat_col, ax=ax)
                ax.set_title(f"Count Plot for {cat_col}")
                ax.tick_params(axis='x', rotation=45)
                st.pyplot(fig)

        # ------------- Correlation Heatmap ------------------
        elif plot_type == "Correlation Heatmap":
            if not numeric_cols:
                st.warning("No numerical columns available for correlation heatmap.")
            else:
                fig, ax = plt.subplots(figsize=(10, 6))
                corr = df[numeric_cols].corr()
                sns.heatmap(corr, annot=True, cmap="Blues", fmt=".2f", ax=ax)
                ax.set_title("Correlation Heatmap (Numerical Features)")
                st.pyplot(fig)

    # =======================================================
    #                    TAB 3: SMART QUERIES
    # =======================================================
    with tab_queries:
        st.markdown("### 🧠 Smart Query Interface")
        st.write(
            "Choose one of the options below."
        )

        query_option = st.radio(
            "Choose a query:",
            (
                "Show top 5 categories in a column",
                "Show records where customer service calls"
            )
        )

        # ---------- Query 1: Top 5 Categories ---------------
        if query_option == "Show top 5 categories in a column":
            if not categorical_cols:
                st.warning("No categorical columns found in this dataset.")
            else:
                col_cat = st.selectbox(
                    "Select categorical column:",
                    options=categorical_cols,
                    key="top5_col"
                )

                top5 = df[col_cat].value_counts().head(5)
                st.write(f"🔝 Top 5 categories in **{col_cat}**:")
                st.dataframe(top5.to_frame(name="count"))

        # ---------- Query 2: Calls > N ----------------------
        else:
            if not numeric_cols:
                st.warning("No numerical columns available for this query.")
            else:
                calls_col = st.selectbox(
                    "Select the column representing 'customer service calls':",
                    options=numeric_cols,
                    key="calls_col"
                )

                threshold = st.number_input(
                    "Show records where number of calls is greater than:",
                    min_value=0,
                    value=5,
                    step=1
                )

                filtered_df = df[df[calls_col] > threshold]

                st.write(
                    f"📞 Records where **{calls_col} > {threshold}** "
                    f"({filtered_df.shape[0]} rows found):"
                )
                st.dataframe(filtered_df)

    # =======================================================
    #                    TAB 4: DATA TABLE
    # =======================================================
    with tab_data:
        st.markdown("### 🔍 Explore Data Table")
        st.write("Select columns and how many rows you want to display.")

        # Column selection
        selected_columns = st.multiselect(
            "Select one or more columns to view:",
            options=df.columns.tolist(),
            default=df.columns.tolist()  # default: show all
        )

        # Row slider
        max_rows = min(500, df.shape[0])  # limit to 500 for performance
        n_rows = st.slider(
            "Number of rows to display:",
            min_value=5,
            max_value=max_rows,
            value=min(20, max_rows),
            step=5
        )

        # Apply selection
        if selected_columns:
            display_df = df[selected_columns].head(n_rows)
        else:
            display_df = df.head(n_rows)

        st.dataframe(display_df)

else:
    st.info("👈 Upload a CSV or Excel file from the sidebar to start exploring your data.")

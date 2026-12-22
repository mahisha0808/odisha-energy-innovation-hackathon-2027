
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from catboost import CatBoostRegressor
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AT&C Prediction Dashboard",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ AT&C Loss Prediction Dashboard")
st.caption("AI-Based Electricity Distribution Performance Monitoring")

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_models"
PFC_FILE = BASE_DIR / "data" / "pfc_data.csv"

# =====================================================
# 2. LOAD CATBOOST MODELS
# =====================================================

@st.cache_resource
def load_models():

    filenames = {
        "Billed Energy": "catboost_billed_energy_kwh.cbm",
        "Amount Billed": "catboost_amount_billed_inr.cbm",
        "Amount Collected": "catboost_amount_collected_inr.cbm",
        "Billing Ratio": "catboost_billing_ratio.cbm"
    }

    models = {}

    for name, filename in filenames.items():

        path = MODEL_DIR / filename

        if not path.exists():
            raise FileNotFoundError(f"Missing model: {path}")

        model = CatBoostRegressor()
        model.load_model(str(path))
        models[name] = model

    return models


try:
    models = load_models()
    st.success("All 4 CatBoost models loaded successfully!")

except Exception as error:
    st.error(f"Model loading error: {error}")
    st.stop()


# =====================================================
# 3. SIDEBAR INPUTS
# =====================================================

st.sidebar.header("Feeder Input Parameters")

year = st.sidebar.number_input(
    "Year",
    min_value=2020,
    max_value=2040,
    value=2026
)

month = st.sidebar.selectbox(
    "Month",
    list(range(1, 13)),
    index=11
)

input_energy = st.sidebar.number_input(
    "Input Energy (kWh)",
    min_value=1.0,
    value=100000.0,
    step=1000.0
)


# =====================================================
# 4. FEATURE ENGINEERING
# =====================================================

month_sin = np.sin(2 * np.pi * month / 12)
month_cos = np.cos(2 * np.pi * month / 12)

input_data = pd.DataFrame([{
    "year": year,
    "month_number": month,
    "month_sin": month_sin,
    "month_cos": month_cos,
    "input_energy_kwh": input_energy
}])


# =====================================================
# 5. CATBOOST PREDICTION
# =====================================================

if st.sidebar.button("Predict AT&C Performance", type="primary"):

    try:

        billing_ratio_raw = float(
            models["Billing Ratio"].predict(input_data)[0]
        )

        amount_billed_raw = float(
            models["Amount Billed"].predict(input_data)[0]
        )

        amount_collected_raw = float(
            models["Amount Collected"].predict(input_data)[0]
        )

        billed_energy_raw = input_energy * billing_ratio_raw

        billing_ratio = float(np.clip(billing_ratio_raw, 0, 1))

        billed_energy = input_energy * billing_ratio

        amount_billed = max(amount_billed_raw, 0)
        amount_collected = max(amount_collected_raw, 0)

        energy_billing_efficiency = (
            billed_energy / input_energy
        ) * 100

        if amount_billed > 0:

            collection_efficiency = (
                amount_collected / amount_billed
            ) * 100

            atc_loss = 100 - (
                energy_billing_efficiency *
                collection_efficiency / 100
            )

        else:
            collection_efficiency = np.nan
            atc_loss = np.nan

        # =================================================
        # 6. VALIDATION
        # =================================================

        energy_violation = (
            billed_energy_raw > input_energy
            or billed_energy_raw < 0
        )

        collection_violation = (
            amount_collected_raw > amount_billed_raw
        )

        negative_prediction = (
            billing_ratio_raw < 0
            or billing_ratio_raw > 1
            or amount_billed_raw < 0
            or amount_collected_raw < 0
        )

        prediction_valid = bool(
            not energy_violation
            and not collection_violation
            and not negative_prediction
            and amount_billed > 0
            and np.isfinite(atc_loss)
            and np.isfinite(collection_efficiency)
            and 0 <= collection_efficiency <= 100
        )

        # =================================================
        # 7. PREDICTION RESULTS
        # =================================================

        st.header("Prediction Results")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Predicted Billed Energy",
            f"{billed_energy:,.2f} kWh"
        )

        c2.metric(
            "Amount Billed",
            f"INR {amount_billed:,.2f}"
        )

        c3.metric(
            "Amount Collected",
            f"INR {amount_collected:,.2f}"
        )

        c4.metric(
            "Billing Ratio",
            f"{billing_ratio * 100:.2f}%"
        )

        st.divider()

        # =================================================
        # 8. PERFORMANCE ANALYSIS
        # =================================================

        st.subheader("AT&C Performance Analysis")

        if np.isfinite(atc_loss):

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Estimated AT&C Loss",
                    f"{atc_loss:.2f}%"
                )

                st.metric(
                    "Billing Efficiency",
                    f"{energy_billing_efficiency:.2f}%"
                )

                st.metric(
                    "Collection Efficiency",
                    f"{collection_efficiency:.2f}%"
                )

            with col2:

                fig = go.Figure(
                    go.Bar(
                        x=[
                            "Billing Efficiency",
                            "Collection Efficiency",
                            "AT&C Loss"
                        ],
                        y=[
                            energy_billing_efficiency,
                            collection_efficiency,
                            atc_loss
                        ],
                        text=[
                            f"{energy_billing_efficiency:.2f}%",
                            f"{collection_efficiency:.2f}%",
                            f"{atc_loss:.2f}%"
                        ],
                        textposition="auto"
                    )
                )

                fig.update_layout(
                    title="Feeder Performance Overview",
                    yaxis_title="Percentage (%)",
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        else:
            st.warning("AT&C loss cannot be calculated.")

        # =================================================
        # 9. FEEDER RISK ASSESSMENT
        # =================================================

        st.subheader("Feeder Risk Assessment")

        feeder_risk = "INVALID - UNRELIABLE"

        if not prediction_valid:

            st.error(
                "Model predictions violate physical or "
                "financial constraints. Treat this estimate "
                "as unreliable."
            )

            if energy_violation:
                st.warning("Billed energy is outside the valid range.")

            if collection_violation:
                st.warning("Amount collected exceeds amount billed.")

            if negative_prediction:
                st.warning("One or more raw predictions are invalid.")

        elif atc_loss >= 30:

            feeder_risk = "HIGH"
            st.error("HIGH RISK: Significant AT&C loss detected.")

        elif atc_loss >= 15:

            feeder_risk = "MEDIUM"
            st.warning("MEDIUM RISK: Monitor feeder performance.")

        else:

            feeder_risk = "LOW"
            st.success(
                "LOW RISK: Performance is within the selected threshold."
            )

        # =================================================
        # 10. DOWNLOAD PREDICTION REPORT
        # =================================================

        results = pd.DataFrame([{
            "Year": year,
            "Month": month,
            "Input Energy (kWh)": input_energy,
            "Predicted Billed Energy (kWh)": billed_energy,
            "Amount Billed (INR)": amount_billed,
            "Amount Collected (INR)": amount_collected,
            "Billing Ratio (%)": billing_ratio * 100,
            "Energy Billing Efficiency (%)": energy_billing_efficiency,
            "Collection Efficiency (%)": collection_efficiency,
            "AT&C Loss (%)": atc_loss,
            "Feeder Risk": feeder_risk,
            "Prediction Valid": prediction_valid
        }])

        st.download_button(
            "Download Prediction Report",
            data=results.to_csv(index=False),
            file_name="ATC_prediction_report.csv",
            mime="text/csv"
        )

    except Exception as error:
        st.error(f"Prediction error: {error}")


# =====================================================
# 11. ALL-INDIA STATE & DISCOM ANALYSIS
# =====================================================

st.divider()

st.header("🇮🇳 All-India State & DISCOM Analysis")

st.caption(
    "Explore electricity distribution performance, "
    "DISCOM records and historical AT&C trends."
)

st.info(
    "PFC historical data is used for benchmarking. "
    "It is separate from the CatBoost feeder prediction model."
)

INDIAN_STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar",
    "Chhattisgarh", "Goa", "Gujarat", "Haryana",
    "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala",
    "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya",
    "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan",
    "Sikkim", "Tamil Nadu", "Telangana", "Tripura",
    "Uttar Pradesh", "Uttarakhand", "West Bengal"
]

UNION_TERRITORIES = [
    "Andaman and Nicobar Islands",
    "Chandigarh",
    "Dadra and Nagar Haveli and Daman and Diu",
    "Delhi",
    "Jammu and Kashmir",
    "Ladakh",
    "Lakshadweep",
    "Puducherry"
]

ALL_REGIONS = INDIAN_STATES + UNION_TERRITORIES

st.subheader("📍 Select Indian State / Union Territory")

selected_indian_region = st.selectbox(
    "Choose State or Union Territory",
    ALL_REGIONS,
    index=ALL_REGIONS.index("Tamil Nadu"),
    key="indian_region_selector"
)

st.success(f"Selected Region: {selected_indian_region}")


# =====================================================
# 12. PFC DATASET TEMPLATE
# =====================================================

st.subheader("PFC Dataset")

st.write(
    "The dashboard automatically loads the PFC CSV file "
    "from the data folder. You can also upload a temporary "
    "CSV file if you want to test another dataset."
)

required_columns = [
    "Entity",
    "State",
    "Year",
    "Utility Type",
    "Billing Efficiency (%)",
    "Collection Efficiency (%)",
    "AT&C Loss (%)"
]

template = pd.DataFrame([
    {
        "Entity": "Tamil Nadu",
        "State": "Tamil Nadu",
        "Year": "2024-25",
        "Utility Type": "STATE",
        "Billing Efficiency (%)": 90.32,
        "Collection Efficiency (%)": 98.58,
        "AT&C Loss (%)": 10.96
    },
    {
        "Entity": "BESCOM",
        "State": "Karnataka",
        "Year": "2024-25",
        "Utility Type": "GOVERNMENT DISCOM",
        "Billing Efficiency (%)": 91.48,
        "Collection Efficiency (%)": 95.64,
        "AT&C Loss (%)": 12.50
    },
    {
        "Entity": "BRPL",
        "State": "Delhi",
        "Year": "2024-25",
        "Utility Type": "PRIVATE DISCOM",
        "Billing Efficiency (%)": 93.37,
        "Collection Efficiency (%)": 99.92,
        "AT&C Loss (%)": 6.70
    }
])

st.download_button(
    "Download CSV Template",
    data=template.to_csv(index=False),
    file_name="pfc_data_template.csv",
    mime="text/csv"
)


# =====================================================
# 13. AUTOMATIC PFC CSV LOADING
# =====================================================

st.subheader("PFC Dataset Loading")

public_df = None

if PFC_FILE.exists():

    try:

        public_df = pd.read_csv(PFC_FILE)

        st.success(
            f"PFC dataset loaded automatically: {PFC_FILE.name}"
        )

    except Exception as error:

        st.error(f"Unable to read local PFC CSV: {error}")

else:

    st.warning(
        "pfc_data.csv was not found in the data folder. "
        "Place your CSV file at: data/pfc_data.csv"
    )

    uploaded_file = st.file_uploader(
        "Upload PFC Performance Dataset (temporary)",
        type=["csv"],
        key="pfc_upload"
    )

    if uploaded_file is not None:

        try:
            public_df = pd.read_csv(uploaded_file)
            st.success("Uploaded PFC dataset loaded successfully!")

        except Exception as error:
            st.error(f"Unable to read uploaded CSV: {error}")


# =====================================================
# 14. VALIDATE AND CLEAN PFC DATA
# =====================================================

if public_df is not None:

    missing = [
        col for col in required_columns
        if col not in public_df.columns
    ]

    if missing:

        st.error(
            "Missing required columns: " + ", ".join(missing)
        )

        st.info(
            "Download the CSV template above and use its exact "
            "column headings."
        )

    else:

        public_df = public_df.copy()

        public_df["Entity"] = (
            public_df["Entity"].astype(str).str.strip()
        )

        public_df["State"] = (
            public_df["State"].astype(str).str.strip()
        )

        public_df["Year"] = (
            public_df["Year"].astype(str).str.strip()
        )

        public_df["Utility Type"] = (
            public_df["Utility Type"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        numeric_columns = [
            "Billing Efficiency (%)",
            "Collection Efficiency (%)",
            "AT&C Loss (%)"
        ]

        for col in numeric_columns:
            public_df[col] = pd.to_numeric(
                public_df[col],
                errors="coerce"
            )

        public_df = public_df.dropna(
            subset=required_columns
        )

        valid_types = [
            "STATE",
            "GOVERNMENT DISCOM",
            "PRIVATE DISCOM"
        ]

        public_df = public_df[
            public_df["Utility Type"].isin(valid_types)
        ].copy()

        public_df = public_df[
            public_df["Billing Efficiency (%)"].between(0, 100)
            & public_df["Collection Efficiency (%)"].between(0, 100)
            & public_df["AT&C Loss (%)"].between(0, 100)
        ].copy()

        if public_df.empty:

            st.warning("No valid PFC records found.")

        else:

            available_states = sorted(
                public_df["State"].unique().tolist()
            )

            st.success(
                f"{len(public_df)} valid records loaded "
                f"across {len(available_states)} states/regions."
            )

            # =================================================
            # 15. FILTER SELECTED STATE
            # =================================================

            if selected_indian_region not in available_states:

                st.warning(
                    f"No PFC records are available for "
                    f"{selected_indian_region} in the loaded dataset."
                )

            else:

                selected_state = selected_indian_region

                st.divider()

                st.header(
                    f"📊 {selected_state} - Performance Dashboard"
                )

                state_df = public_df[
                    public_df["State"] == selected_state
                ].copy()

                state_summary = state_df[
                    state_df["Utility Type"] == "STATE"
                ].copy()

                discom_df = state_df[
                    state_df["Utility Type"].isin([
                        "GOVERNMENT DISCOM",
                        "PRIVATE DISCOM"
                    ])
                ].copy()

                # =================================================
                # 16. YEAR FILTER
                # =================================================

                available_years = sorted(
                    state_df["Year"].unique().tolist()
                )

                selected_year = st.selectbox(
                    "Select Financial Year",
                    ["All Years"] + available_years,
                    key="state_year_filter"
                )

                if selected_year != "All Years":

                    year_df = state_df[
                        state_df["Year"] == selected_year
                    ].copy()

                else:

                    year_df = state_df.copy()

                year_state = year_df[
                    year_df["Utility Type"] == "STATE"
                ].copy()

                year_discom = year_df[
                    year_df["Utility Type"].isin([
                        "GOVERNMENT DISCOM",
                        "PRIVATE DISCOM"
                    ])
                ].copy()

                # =================================================
                # 17. STATE PERFORMANCE SUMMARY
                # =================================================

                st.subheader("State-Level Performance")

                if not year_state.empty:

                    latest_state = year_state.sort_values(
                        "Year"
                    ).iloc[-1]

                    s1, s2, s3 = st.columns(3)

                    s1.metric(
                        "Billing Efficiency",
                        f"{latest_state['Billing Efficiency (%)']:.2f}%"
                    )

                    s2.metric(
                        "Collection Efficiency",
                        f"{latest_state['Collection Efficiency (%)']:.2f}%"
                    )

                    s3.metric(
                        "AT&C Loss",
                        f"{latest_state['AT&C Loss (%)']:.2f}%"
                    )

                    st.caption(
                        f"State aggregate record: {latest_state['Year']}"
                    )

                else:

                    st.warning(
                        "No STATE aggregate record is available "
                        "for the selected financial year."
                    )

                # =================================================
                # 18. DISCOM SUMMARY
                # =================================================

                st.divider()

                st.subheader("DISCOM Performance Summary")

                if not year_discom.empty:

                    government_count = len(
                        year_discom[
                            year_discom["Utility Type"]
                            == "GOVERNMENT DISCOM"
                        ]
                    )

                    private_count = len(
                        year_discom[
                            year_discom["Utility Type"]
                            == "PRIVATE DISCOM"
                        ]
                    )

                    d1, d2, d3 = st.columns(3)

                    d1.metric(
                        "Total DISCOM Records",
                        len(year_discom)
                    )

                    d2.metric(
                        "Government DISCOMs",
                        government_count
                    )

                    d3.metric(
                        "Private DISCOMs",
                        private_count
                    )

                    avg_discom_loss = year_discom[
                        "AT&C Loss (%)"
                    ].mean()

                    st.metric(
                        "Average DISCOM AT&C Loss",
                        f"{avg_discom_loss:.2f}%"
                    )

                    highest_discom = year_discom.loc[
                        year_discom["AT&C Loss (%)"].idxmax()
                    ]

                    lowest_discom = year_discom.loc[
                        year_discom["AT&C Loss (%)"].idxmin()
                    ]

                    a, b = st.columns(2)

                    with a:
                        st.error(
                            f"Highest AT&C Loss: "
                            f"{highest_discom['Entity']} "
                            f"({highest_discom['AT&C Loss (%)']:.2f}%)"
                        )

                    with b:
                        st.success(
                            f"Lowest AT&C Loss: "
                            f"{lowest_discom['Entity']} "
                            f"({lowest_discom['AT&C Loss (%)']:.2f}%)"
                        )

                else:

                    st.info(
                        "No individual DISCOM records are available "
                        "for this state and selected year."
                    )

                # =================================================
                # 19. DISCOM AT&C LOSS GRAPH
                # =================================================

                st.divider()

                st.subheader("DISCOM-wise AT&C Loss Comparison")

                if not year_discom.empty:

                    ranking = year_discom.sort_values(
                        "AT&C Loss (%)",
                        ascending=False
                    ).copy()

                    ranking["Rank"] = range(
                        1, len(ranking) + 1
                    )

                    ranking_fig = go.Figure()

                    ranking_fig.add_trace(
                        go.Bar(
                            x=ranking["Entity"],
                            y=ranking["AT&C Loss (%)"],
                            text=ranking["AT&C Loss (%)"].round(2),
                            textposition="auto",
                            name="AT&C Loss"
                        )
                    )

                    ranking_fig.update_layout(
                        title=f"{selected_state} - DISCOM AT&C Loss",
                        xaxis_title="DISCOM",
                        yaxis_title="AT&C Loss (%)",
                        template="plotly_white"
                    )

                    st.plotly_chart(
                        ranking_fig,
                        use_container_width=True
                    )

                # =================================================
                # 20. BILLING AND COLLECTION COMPARISON
                # =================================================

                st.subheader(
                    "DISCOM Billing and Collection Efficiency"
                )

                if not year_discom.empty:

                    efficiency_fig = go.Figure()

                    efficiency_fig.add_trace(
                        go.Bar(
                            x=year_discom["Entity"],
                            y=year_discom["Billing Efficiency (%)"],
                            name="Billing Efficiency"
                        )
                    )

                    efficiency_fig.add_trace(
                        go.Bar(
                            x=year_discom["Entity"],
                            y=year_discom["Collection Efficiency (%)"],
                            name="Collection Efficiency"
                        )
                    )

                    efficiency_fig.update_layout(
                        barmode="group",
                        title=f"{selected_state} - Efficiency Comparison",
                        xaxis_title="DISCOM",
                        yaxis_title="Efficiency (%)",
                        template="plotly_white"
                    )

                    st.plotly_chart(
                        efficiency_fig,
                        use_container_width=True
                    )

                # =================================================
                # 21. STATE HISTORICAL AT&C TREND
                # =================================================

                st.divider()

                st.subheader("State Historical AT&C Loss Trend")

                if not state_summary.empty:

                    trend_state = state_summary.sort_values("Year")

                    trend_fig = go.Figure()

                    trend_fig.add_trace(
                        go.Scatter(
                            x=trend_state["Year"],
                            y=trend_state["AT&C Loss (%)"],
                            mode="lines+markers+text",
                            text=(
                                trend_state["AT&C Loss (%)"]
                                .round(2)
                                .astype(str) + "%"
                            ),
                            textposition="top center",
                            name=selected_state
                        )
                    )

                    trend_fig.update_layout(
                        title=f"{selected_state} - Year-wise AT&C Loss",
                        xaxis_title="Financial Year",
                        yaxis_title="AT&C Loss (%)",
                        template="plotly_white"
                    )

                    st.plotly_chart(
                        trend_fig,
                        use_container_width=True
                    )

                else:

                    st.info(
                        "Historical state aggregate data is unavailable."
                    )

                # =================================================
                # 22. INDIVIDUAL DISCOM HISTORICAL TREND
                # =================================================

                st.subheader("Individual DISCOM Historical Trend")

                if not discom_df.empty:

                    trend_discom_name = st.selectbox(
                        "Choose DISCOM",
                        sorted(discom_df["Entity"].unique()),
                        key="discom_trend_selector"
                    )

                    trend_discom = discom_df[
                        discom_df["Entity"] == trend_discom_name
                    ].sort_values("Year")

                    trend_discom_fig = go.Figure()

                    trend_discom_fig.add_trace(
                        go.Scatter(
                            x=trend_discom["Year"],
                            y=trend_discom["AT&C Loss (%)"],
                            mode="lines+markers+text",
                            text=(
                                trend_discom["AT&C Loss (%)"]
                                .round(2)
                                .astype(str) + "%"
                            ),
                            textposition="top center",
                            name=trend_discom_name
                        )
                    )

                    trend_discom_fig.update_layout(
                        title=f"{trend_discom_name} - AT&C Loss Trend",
                        xaxis_title="Financial Year",
                        yaxis_title="AT&C Loss (%)",
                        template="plotly_white"
                    )

                    st.plotly_chart(
                        trend_discom_fig,
                        use_container_width=True
                    )

                else:

                    st.info(
                        "No DISCOM historical records are available."
                    )

                # =================================================
                # 23. DETAILED STATE RECORDS
                # =================================================

                st.divider()

                st.subheader("Detailed State and DISCOM Records")

                display_columns = [
                    "Entity",
                    "State",
                    "Year",
                    "Utility Type",
                    "Billing Efficiency (%)",
                    "Collection Efficiency (%)",
                    "AT&C Loss (%)"
                ]

                display_df = year_df[display_columns].copy()

                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True
                )

                # =================================================
                # 24. DOWNLOAD STATE REPORT
                # =================================================

                st.download_button(
                    "Download Selected State Report",
                    data=year_df.to_csv(index=False),
                    file_name=(
                        selected_state.replace(" ", "_")
                        + "_PFC_performance.csv"
                    ),
                    mime="text/csv"
                )

                # =================================================
                # 25. DOWNLOAD ALL-INDIA REPORT
                # =================================================

                st.download_button(
                    "Download Complete All-India Dataset",
                    data=public_df.to_csv(index=False),
                    file_name="All_India_PFC_performance.csv",
                    mime="text/csv"
                )


# =====================================================
# 26. FOOTER
# =====================================================

st.divider()

st.caption(
    "Note: PFC historical data is used for benchmarking. "
    "CatBoost predictions are model estimates and should not "
    "be treated as verified feeder measurements."
)

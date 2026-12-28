
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="House Price Predictor | AI",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --------------------------------------------------
# CUSTOM CSS - PROFESSIONAL UI
# --------------------------------------------------

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: #f4f7fb;
}

/* Main content width */
.block-container {
    padding-top: 2rem;
    padding-bottom: 1rem;
    max-width: 1250px;
}

/* Hero section */
.hero {
    background: linear-gradient(120deg, #10243a, #174b62);
    padding: 38px 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 8px 24px rgba(16, 36, 58, 0.15);
}

.hero h1 {
    color: white;
    font-size: 2.5rem;
    font-weight: 750;
    margin-bottom: 10px;
}

.hero p {
    color: #d7e7ef;
    font-size: 1.05rem;
    margin-bottom: 0;
}

/* Section headings */
.section-heading {
    color: #10243a;
    font-size: 1.35rem;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 12px;
}

/* Information cards */
.info-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e4eaf1;
    box-shadow: 0 3px 12px rgba(16, 36, 58, 0.05);
    margin-bottom: 15px;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border: 1px solid #e4eaf1;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(16, 36, 58, 0.05);
}

/* Upload section */
div[data-testid="stFileUploader"] {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #dce5ed;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: #087e8b;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 0.65rem 1.2rem;
    font-weight: 650;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #075e69;
    color: white;
    border: none;
    transform: translateY(-1px);
}

/* Dataframe */
div[data-testid="stDataFrame"] {
    border: 1px solid #e4eaf1;
    border-radius: 12px;
    overflow: hidden;
}

/* Footer */
.footer {
    text-align: center;
    padding: 25px 10px 12px 10px;
    margin-top: 55px;
    border-top: 1px solid #dce5ed;
    color: #66788a;
    font-size: 0.9rem;
}

.footer strong {
    color: #087e8b;
    font-weight: 750;
}

/* Small screen adjustments */
@media (max-width: 768px) {
    .hero {
        padding: 25px 20px;
    }

    .hero h1 {
        font-size: 1.8rem;
    }

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "house_price_model.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# --------------------------------------------------
# HERO HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🏡 House Price Predictor</h1>
    <p>
        Intelligent property valuation powered by Machine Learning.
        Upload your house data and receive price predictions in seconds.
    </p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# PROJECT INFORMATION
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>🤖 AI Powered</h3>
        <p>Predictions generated using a trained Gradient Boosting model.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>📊 Data Driven</h3>
        <p>House characteristics are analysed to estimate property prices.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>⚡ Fast Results</h3>
        <p>Upload your CSV and generate multiple predictions in seconds.</p>
    </div>
    """, unsafe_allow_html=True)

# --------------------------------------------------
# CSV UPLOAD
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">📁 Upload Your House Dataset</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload a CSV file containing the house features required by the trained model."
)

uploaded_file = st.file_uploader(
    "Choose your CSV file",
    type=["csv"],
    help="Upload a CSV containing the 79 house features used by the model."
)

# --------------------------------------------------
# PROCESS UPLOADED DATA
# --------------------------------------------------

if uploaded_file is not None:

    try:
        input_data = pd.read_csv(uploaded_file)

        st.success(
            f"Dataset uploaded successfully! "
            f"{len(input_data):,} house records found."
        )

        st.markdown(
            '<div class="section-heading">📋 Dataset Preview</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            input_data.head(8),
            use_container_width=True,
            hide_index=True
        )

        # Get the features expected by the model
        expected_features = list(model.feature_names_in_)

        # Identify missing columns
        missing_columns = [
            col for col in expected_features
            if col not in input_data.columns
        ]

        if missing_columns:

            st.error(
                "Your CSV is missing the following required columns: "
                + ", ".join(missing_columns)
            )

        else:

            # Arrange features in the correct order
            model_input = input_data[expected_features]

            st.markdown(
                '<div class="section-heading">🚀 Generate Predictions</div>',
                unsafe_allow_html=True
            )

            if st.button(
                "Predict House Prices",
                type="primary",
                use_container_width=True
            ):

                with st.spinner("Analysing house information..."):

                    predictions = model.predict(model_input)

                    results = pd.DataFrame({
                        "Id": (
                            input_data["Id"].values
                            if "Id" in input_data.columns
                            else range(1, len(predictions) + 1)
                        ),
                        "Predicted_SalePrice": predictions
                    })

                st.success("Predictions generated successfully!")

                # Prediction metrics
                average_price = results[
                    "Predicted_SalePrice"
                ].mean()

                highest_price = results[
                    "Predicted_SalePrice"
                ].max()

                lowest_price = results[
                    "Predicted_SalePrice"
                ].min()

                st.markdown(
                    '<div class="section-heading">📈 Prediction Summary</div>',
                    unsafe_allow_html=True
                )

                metric1, metric2, metric3 = st.columns(3)

                metric1.metric(
                    "Average Predicted Price",
                    f"${average_price:,.2f}"
                )

                metric2.metric(
                    "Highest Predicted Price",
                    f"${highest_price:,.2f}"
                )

                metric3.metric(
                    "Lowest Predicted Price",
                    f"${lowest_price:,.2f}"
                )

                # Results table
                st.markdown(
                    '<div class="section-heading">🏠 Prediction Results</div>',
                    unsafe_allow_html=True
                )

                st.dataframe(
                    results.style.format({
                        "Predicted_SalePrice": "${:,.2f}"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

                # Download results
                csv = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="⬇️ Download Prediction Results",
                    data=csv,
                    file_name="house_price_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

    except Exception as error:
        st.error(f"Unable to process the uploaded file: {error}")

else:

    st.info(
        "👆 Upload a house dataset above to get started with price prediction."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    <p>
        House Price Prediction | Machine Learning Project
    </p>
    <p>
        Developed by <strong>@uchecyril</strong>
    </p>
    <p>
        Built with Python, Scikit-learn and Streamlit
    </p>
</div>
""", unsafe_allow_html=True)

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# 1. Application Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Audi Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "catboost_model.pkl"
PREPROCESSOR_PATH = BASE_DIR / "models" / "preprocessor.pkl"
DATA_PATH = BASE_DIR / "audi.csv"


# --------------------------------------------------
# 2. Load Model, Preprocessor and Dataset
# --------------------------------------------------

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


try:
    model, preprocessor = load_model()
    df = load_dataset()

except Exception as error:
    st.error(f"Application loading failed: {error}")
    st.stop()


# --------------------------------------------------
# 3. Application Header
# --------------------------------------------------

st.title("🚗 Audi Car Price Prediction")

st.markdown(
    """
    ### Machine Learning Based Price Estimation

    Enter your Audi car details below to estimate its
    market price using our trained CatBoost model.
    """
)

st.divider()


# --------------------------------------------------
# 4. User Input Section
# --------------------------------------------------

st.subheader("Enter Car Details")

col1, col2 = st.columns(2)

with col1:

    car_model = st.selectbox(
        "Audi Model",
        sorted(df["model"].dropna().unique())
    )

    year = st.selectbox(
        "Manufacturing Year",
        sorted(df["year"].dropna().unique(), reverse=True)
    )

    transmission = st.selectbox(
        "Transmission Type",
        sorted(df["transmission"].dropna().unique())
    )

    mileage = st.number_input(
        "Mileage (Miles)",
        min_value=0,
        max_value=300000,
        value=30000,
        step=1000
    )


with col2:

    fuel_type = st.selectbox(
        "Fuel Type",
        sorted(df["fuelType"].dropna().unique())
    )

    tax = st.number_input(
        "Road Tax (£)",
        min_value=0,
        max_value=1000,
        value=150
    )

    mpg = st.number_input(
        "Miles Per Gallon (MPG)",
        min_value=1.0,
        max_value=150.0,
        value=50.0,
        step=0.5
    )

    engine_size = st.number_input(
        "Engine Size (L)",
        min_value=0.0,
        max_value=10.0,
        value=2.0,
        step=0.1
    )


st.divider()


# --------------------------------------------------
# 5. Price Prediction
# --------------------------------------------------

if st.button("Predict Audi Car Price", use_container_width=True):

    input_data = pd.DataFrame({

        "model": [car_model],

        "year": [year],

        "transmission": [transmission],

        "mileage": [mileage],

        "fuelType": [fuel_type],

        "tax": [tax],

        "mpg": [mpg],

        "engineSize": [engine_size]

    })

    try:

        # Apply the saved preprocessing pipeline
        processed_data = preprocessor.transform(input_data)

        # Generate prediction
        prediction = model.predict(processed_data)[0]

        # Display result
        st.success("Price Prediction Generated Successfully!")

        st.metric(
            label="Estimated Audi Car Price",
            value=f"£{prediction:,.2f}"
        )

        st.info(
            "This price is an estimated value generated "
            "by the trained CatBoost machine learning model."
        )

        # Display entered car details
        with st.expander("View Your Car Details"):

            st.dataframe(
                input_data,
                use_container_width=True,
                hide_index=True
            )

    except Exception as error:

        st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# 6. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Audi Car Price Prediction | Machine Learning Portfolio Project"
)
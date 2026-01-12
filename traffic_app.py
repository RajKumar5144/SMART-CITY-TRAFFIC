import streamlit as st
import pandas as pd
import pickle
from datetime import datetime, time

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="Traffic Prediction System",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Junction-Aware Traffic Prediction System")

# ===================== LOAD MODELS =====================
@st.cache_resource
def load_models():
    model_j124 = pickle.load(open("traffic_model_j124.pkl", "rb"))
    model_j3 = pickle.load(open("traffic_model_j3.pkl", "rb"))
    return model_j124, model_j3

model_j124, model_j3 = load_models()

# ===================== CONSTANTS =====================
FEATURE_COLUMNS = [
    'Junction',
    'Year',
    'Month',
    'WeekOfYear',
    'DayOfWeek',
    'DayOfMonth',
    'Hour',
    'IsHoliday'
]

# ===================== DATA LOAD =====================
@st.cache_data
def load_dataset(file_name):
    return pd.read_csv(file_name)

# ===================== PREPROCESS =====================
def preprocess_input(df):
    df['DateTime'] = pd.to_datetime(df['DateTime'])

    df['Year'] = df['DateTime'].dt.year
    df['Month'] = df['DateTime'].dt.month
    df['WeekOfYear'] = df['DateTime'].dt.isocalendar().week.astype(int)
    df['DayOfWeek'] = df['DateTime'].dt.dayofweek
    df['DayOfMonth'] = df['DateTime'].dt.day
    df['Hour'] = df['DateTime'].dt.hour

    return df[FEATURE_COLUMNS]

# ===================== PREDICTION =====================
def predict_traffic(df):
    junction = df['Junction'].iloc[0]
    X = preprocess_input(df)

    if junction == 3:
        return model_j3.predict(X)
    else:
        return model_j124.predict(X)

# ===================== SIDEBAR =====================
st.sidebar.header("⚙️ Configuration")

data_source = st.sidebar.radio(
    "Select Data Source",
    ["Use Existing Dataset", "Upload CSV", "Manual Input"]
)

# ===================== EXISTING DATASET =====================
if data_source == "Use Existing Dataset":
    dataset_name = st.sidebar.selectbox(
        "Choose Dataset",
        ["test_ML_IOT.csv", "train_ML_IOT.csv"]
    )

    df = load_dataset(dataset_name)
    st.success(f"Loaded `{dataset_name}` successfully")

    st.sidebar.subheader("🔍 Filters")
    junction_filter = st.sidebar.multiselect(
        "Select Junction(s)",
        sorted(df["Junction"].unique()),
        default=sorted(df["Junction"].unique())
    )

    df = df[df["Junction"].isin(junction_filter)]

    if st.sidebar.button("🚀 Predict Traffic"):
        predictions = predict_traffic(df)
        df["Predicted_Vehicles"] = predictions.astype(int)

        st.subheader("📊 Prediction Results")
        st.metric("Total Records", len(df))
        st.dataframe(df, use_container_width=True)

# ===================== CSV UPLOAD =====================
elif data_source == "Upload CSV":
    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success("CSV uploaded successfully")

        if st.button("🚀 Predict Traffic"):
            predictions = predict_traffic(df)
            df["Predicted_Vehicles"] = predictions.astype(int)

            st.subheader("📊 Prediction Results")
            st.dataframe(df, use_container_width=True)

# ===================== MANUAL INPUT =====================
else:
    st.subheader("✍️ Manual Traffic Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        junction = st.selectbox("Select Junction", [1, 2, 3, 4])

    with col2:
        date = st.date_input("Select Date", datetime.today())

    with col3:
        hour = st.slider("Select Hour", 0, 23, 9)

    col4, col5 = st.columns(2)

    with col4:
        is_holiday = st.selectbox("Is Holiday?", [0, 1],
                                  format_func=lambda x: "Yes" if x == 1 else "No")

    with col5:
        st.info(f"""
        📅 Day: {date.strftime('%A')}
        📊 Week: {date.isocalendar()[1]}
        """)

    if st.button("🚦 Predict Now"):
        input_df = pd.DataFrame({
            "Junction": [junction],
            "DateTime": [datetime.combine(date, time(hour))],
            "IsHoliday": [is_holiday]
        })

        prediction = predict_traffic(input_df)

        st.success("Prediction Successful")
        st.metric(
            "🚗 Predicted Number of Vehicles",
            int(prediction[0])
        )

# ===================== FOOTER =====================
st.markdown("---")
st.caption("🚀 ML-based Traffic Prediction | Streamlit App")

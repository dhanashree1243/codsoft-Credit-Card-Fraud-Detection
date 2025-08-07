import streamlit as st
import pandas as pd
import joblib

# ------------------ Page Config ------------------ #
st.set_page_config(page_title="💳 Credit Card Fraud Detector", layout="centered")

# ------------------ Load Model ------------------ #
@st.cache_resource
def load_model():
    try:
        return joblib.load("random_forest_fraud_model.pkl")
    except FileNotFoundError:
        st.error("❌ Model file not found. Please ensure 'random_forest_fraud_model.pkl' exists.")
        return None

model = load_model()
if model is None:
    st.stop()

# ------------------ App Title ------------------ #
st.title("💳 Credit Card Fraud Detection App")
st.markdown("Predict whether a transaction is **Fraudulent** or **Legitimate** using 5 features.")

# ------------------ Feature Set ------------------ #
selected_features = ['V1', 'V2', 'V3', 'V4', 'Amount']

# ------------------ Tabs for Input Options ------------------ #
tab1, tab2 = st.tabs(["🧮 Manual Input", "📁 Upload CSV File"])

# ------------------ Tab 1: Manual Input ------------------ #
with tab1:
    st.subheader("🔢 Enter Transaction Details Manually")

    input_data = {}
    for feature in selected_features:
        input_data[feature] = st.number_input(f"Enter {feature}", value=0.0, format="%.5f")

    if st.button("🔍 Detect Fraud (Manual)"):
        try:
            input_df = pd.DataFrame([input_data])
            prediction = model.predict(input_df)[0]

            st.subheader("🧾 Prediction Result")
            if prediction == 1:
                st.error("⚠️ Fraudulent Transaction Detected!")
            else:
                st.success("✅ Transaction is Legitimate.")
        except Exception as e:
            st.error(f"Prediction error: {e}")

# ------------------ Tab 2: File Upload ------------------ #
with tab2:
    st.subheader("📤 Upload CSV File (with 5 columns only)")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)

            with st.expander("📄 View Uploaded Data"):
                st.dataframe(df.head())

            missing_features = [feat for feat in selected_features if feat not in df.columns]
            if missing_features:
                st.error(f"❌ Missing required columns: {missing_features}")
            else:
                if st.button("🔍 Detect Fraud (From File)"):
                    predictions = model.predict(df[selected_features])
                    df['Prediction'] = predictions
                    df['Prediction'] = df['Prediction'].map({0: "Legitimate ✅", 1: "Fraud ⚠️"})

                    st.subheader("🧾 File Prediction Results")
                    st.dataframe(df[selected_features + ['Prediction']].head(50))

                    csv_out = df.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Download Results", csv_out, "fraud_predictions.csv", "text/csv")

        except Exception as e:
            st.error(f"❌ Error processing file: {e}")
    else:
        st.info("Upload a CSV file with columns: V1, V2, V3, V4, Amount")

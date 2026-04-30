import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

FEATURES = [
    'Pregnancies',
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI',
    'DiabetesPedigreeFunction',
    'Age',
]

# ──────────────────────────────────────────────
# Page configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="🩺 Diabetes Risk Predictor",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────
# Retrain model (in production, load from file)
# ──────────────────────────────────────────────
@st.cache_resource
def load_model():
    URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    COLUMNS = FEATURES + ['Outcome']
    df = pd.read_csv(URL, names=COLUMNS)
    
    # Data preprocessing
    zero_not_allowed = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
    df[zero_not_allowed] = df[zero_not_allowed].replace(0, np.nan)
    for col in zero_not_allowed:
        df[col] = df.groupby('Outcome')[col].transform(lambda x: x.fillna(x.median()))

    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    # Feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train model
    model = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_split=5, random_state=42)
    model.fit(X_scaled, y)
    
    return model, scaler

model, scaler = load_model()

# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
st.title("🩺 Diabetes Risk Predictor")
st.markdown("""
> This app uses a **Random Forest** model trained on the Pima Indians Diabetes Dataset
> to predict the likelihood of diabetes based on clinical measurements.
>
> ⚠️ *This is an educational tool and NOT a substitute for medical advice.*
""")
st.divider()

# ──────────────────────────────────────────────
# Sidebar: User Inputs
# ──────────────────────────────────────────────
st.sidebar.header("📋 Enter Patient Details")
pregnancies = st.sidebar.slider("Pregnancies", 0, 17, 3)
glucose = st.sidebar.slider("Glucose (mg/dL)", 50, 200, 117)
bp = st.sidebar.slider("Blood Pressure (mm Hg)", 30, 130, 72)
skin = st.sidebar.slider("Skin Thickness (mm)", 0, 60, 23)
insulin = st.sidebar.slider("Insulin (mu U/ml)", 0, 400, 30)
bmi = st.sidebar.slider("BMI", 15.0, 67.0, 32.0, step=0.1)
dpf = st.sidebar.slider("Diabetes Pedigree Function", 0.08, 2.42, 0.37, step=0.01)
age = st.sidebar.slider("Age", 21, 90, 29)

# ──────────────────────────────────────────────
# Prediction
# ──────────────────────────────────────────────
input_data = pd.DataFrame(
    [[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]],
    columns=FEATURES,
)
input_scaled = scaler.transform(input_data)

prediction = model.predict(input_scaled)[0]
probability = model.predict_proba(input_scaled)[0]

col1, col2 = st.columns(2)

with col1:
    st.subheader("🎯 Prediction Result")
    if prediction == 1:
        st.error("⚠️ **HIGH RISK: Likely Diabetic**")
    else:
        st.success("✅ **LOW RISK: Likely Not Diabetic**")

with col2:
    st.subheader("📊 Confidence")
    st.metric("Not Diabetic", f"{probability[0]*100:.1f}%")
    st.metric("Diabetic", f"{probability[1]*100:.1f}%")

# ──────────────────────────────────────────────
# Risk Gauge
# ──────────────────────────────────────────────
st.divider()
st.subheader("🌡️ Risk Meter")
risk_pct = probability[1] * 100
color = "🟢" if risk_pct < 30 else "🟡" if risk_pct < 60 else "🔴"
st.progress(probability[1])
st.markdown(f"{color} **Diabetes Risk: {risk_pct:.1f}%**")

# ──────────────────────────────────────────────
# Feature Contributions
# ──────────────────────────────────────────────
st.divider()
st.subheader("📈 Feature Importance")
importance = model.feature_importances_
fi_df = pd.DataFrame({'Feature': FEATURES, 'Importance': importance})
fi_df = fi_df.sort_values('Importance', ascending=True)

fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(fi_df['Feature'], fi_df['Importance'], color='steelblue', alpha=0.8)
ax.set_xlabel('Importance Score')
ax.set_title('Feature Importance — What drives the prediction?')
ax.grid(axis='x', alpha=0.3)
st.pyplot(fig)

# ──────────────────────────────────────────────
# Patient Summary Table
# ──────────────────────────────────────────────
st.divider()
st.subheader("📋 Patient Summary")
summary_df = pd.DataFrame({
    'Feature': FEATURES,
    'Your Value': [pregnancies, glucose, bp, skin, insulin, bmi, dpf, age],
    'Typical (No Diabetes)': [3, 110, 68, 20, 68, 30, 0.34, 31],
    'Typical (Diabetes)': [5, 142, 70, 22, 100, 35, 0.55, 37],
})
st.dataframe(summary_df, width="stretch", hide_index=True)

st.divider()
st.caption("🎓 Educational ML Project | Pima Indians Diabetes Dataset | Random Forest Classifier")

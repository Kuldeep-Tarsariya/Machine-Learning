# import streamlit as st
# import pandas as pd
# import joblib

# model = joblib.load("KNN_heart.pkl")
# scaler = joblib.load("scaler.pkl")
# expected_columns = joblib.load("columns.pkl")

# st.title("Heart Stroke Prediction")
# st.markdown("Provide the following details")

# age = st.slider("Age", 18, 100, 40)
# sex = st.selectbox("Sex", ['M', 'F'])
# chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
# resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
# cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
# fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])
# resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
# max_hr = st.slider("Max Heart Rate", 60, 220, 150)
# exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"])
# oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
# st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

# if st.button("Predict"):

#     raw_input = {
#         'Age': age,
#         'RestingBP': resting_bp,
#         'Cholesterol': cholesterol,
#         'FastingBS': fasting_bs,
#         'MaxHR': max_hr,
#         'Oldpeak': oldpeak,
#         'Sex_' + sex: 1,
#         'ChestPainType_' + chest_pain: 1,
#         'RestingECG_' + resting_ecg: 1,
#         'ExerciseAngina_' + exercise_angina: 1,
#         'ST_Slope_' + st_slope: 1
#     }

#     input_df = pd.DataFrame([raw_input])

#     # Add missing columns
#     for col in expected_columns:
#         if col not in input_df.columns:
#             input_df[col] = 0

#     # Keep exactly the same column order used during training
#     input_df = input_df[expected_columns]

#     # Scale only once
#     scaled_input = scaler.transform(input_df)

#     prediction = model.predict(scaled_input)[0]

#     if prediction == 1:
#         st.error("High Risk of Heart Disease")
#     else:
#         st.success("Low Risk of Heart Disease")



import streamlit as st
import pandas as pd
import joblib

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="HeartCare AI",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    model = joblib.load("KNN_heart.pkl")
    scaler = joblib.load("scaler.pkl")
    columns = joblib.load("columns.pkl")
    return model, scaler, columns

model, scaler, expected_columns = load_model()

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --blue: #2563EB;
    --indigo: #4F46E5;
    --purple: #9333EA;
    --pink: #EC4899;
    --teal: #0D9488;
    --green: #16A34A;
    --red: #DC2626;
    --dark: #172554;
    --text: #334155;
    --muted: #64748B;
    --border: #E2E8F0;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #F5F7FF 0%, #F0F9FF 50%, #FDF4FF 100%);
    color: var(--dark);
}

.main .block-container {
    max-width: 1450px;
    padding: 2rem 2.2rem 3rem;
}

/* Hide Streamlit branding */

#MainMenu, footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #172554 0%, #1E3A8A 55%, #312E81 100%);
    border-right: 1px solid rgba(255,255,255,0.12);
}

section[data-testid="stSidebar"] * {
    color: #F8FAFC;
}

section[data-testid="stSidebar"] .stMarkdown {
    color: #F8FAFC;
}

.sidebar-brand {
    text-align: center;
    padding: 15px 4px 22px;
}

.sidebar-heart {
    width: 66px;
    height: 66px;
    margin: 0 auto 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 20px;
    background: linear-gradient(135deg, #3B82F6, #EC4899);
    font-size: 36px;
    box-shadow: 0 8px 25px rgba(59,130,246,0.35);
}

.sidebar-title {
    font-size: 26px;
    font-weight: 800;
    letter-spacing: -0.8px;
}

.sidebar-subtitle {
    color: #CBD5E1;
    font-size: 12px;
    margin-top: 5px;
}

.sidebar-heading {
    color: #93C5FD;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin: 25px 0 10px;
}

.sidebar-card {
    background: rgba(255,255,255,0.09);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 14px;
    padding: 15px;
    margin-bottom: 12px;
    font-size: 12px;
    line-height: 1.7;
    color: #E2E8F0;
}

.sidebar-model {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    padding: 8px 0;
    border-bottom: 1px solid rgba(255,255,255,0.12);
}

.sidebar-model:last-child {
    border-bottom: none;
}

.sidebar-model span:first-child {
    color: #CBD5E1;
}

.sidebar-model span:last-child {
    font-weight: 700;
    color: #FFFFFF;
}

.sidebar-warning {
    background: rgba(251,191,36,0.12);
    border: 1px solid rgba(251,191,36,0.4);
    border-radius: 12px;
    padding: 13px;
    font-size: 11px;
    line-height: 1.6;
    color: #FEF3C7;
    margin-top: 22px;
}

/* HERO */

.hero {
    position: relative;
    overflow: hidden;
    padding: 34px 35px;
    border-radius: 24px;
    background: linear-gradient(115deg, #FFFFFF 0%, #EEF2FF 55%, #FCE7F3 100%);
    border: 1px solid #DBEAFE;
    box-shadow: 0 12px 35px rgba(30,64,175,0.09);
    margin-bottom: 24px;
}

.hero::after {
    content: "♥";
    position: absolute;
    right: 35px;
    top: -30px;
    font-size: 175px;
    color: rgba(99,102,241,0.08);
    transform: rotate(-12deg);
}

.hero-badge {
    display: inline-block;
    padding: 7px 13px;
    border-radius: 30px;
    background: #DBEAFE;
    color: #1D4ED8;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin-bottom: 13px;
}

.hero-title {
    position: relative;
    z-index: 1;
    font-size: clamp(30px, 4vw, 43px);
    font-weight: 800;
    letter-spacing: -1.8px;
    line-height: 1.2;
    color: #172554;
    margin: 0;
}

.hero-title span {
    background: linear-gradient(90deg, #2563EB, #9333EA, #EC4899);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-text {
    position: relative;
    z-index: 1;
    max-width: 690px;
    font-size: 14px;
    color: #64748B;
    line-height: 1.8;
    margin-top: 12px;
}

/* STAT CARDS */

.stat-card {
    position: relative;
    overflow: hidden;
    padding: 18px;
    min-height: 115px;
    border: 1px solid #E2E8F0;
    border-radius: 17px;
    background: #FFFFFF;
    box-shadow: 0 5px 18px rgba(30,64,175,0.06);
}

.stat-card::after {
    content: "";
    position: absolute;
    width: 65px;
    height: 65px;
    right: -22px;
    bottom: -28px;
    background: var(--stat-color, #DBEAFE);
    opacity: 0.35;
    border-radius: 50%;
}

.stat-icon {
    font-size: 21px;
    margin-bottom: 5px;
}

.stat-value {
    font-size: 23px;
    font-weight: 800;
    color: #172554;
}

.stat-label {
    font-size: 11px;
    color: #64748B;
    margin-top: 3px;
}

/* SECTION HEADINGS */

.section-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 30px 0 17px;
}

.section-icon {
    width: 42px;
    height: 42px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    border-radius: 13px;
    background: linear-gradient(135deg, #2563EB, #6366F1);
    color: #FFFFFF;
    font-size: 21px;
    box-shadow: 0 5px 13px rgba(79,70,229,0.20);
}

.section-title {
    color: #172554;
    font-size: 21px;
    font-weight: 800;
}

.section-description {
    color: #64748B;
    font-size: 11px;
    margin-top: 3px;
}

/* INPUT GROUPS */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 18px;
    box-shadow: 0 5px 20px rgba(30,64,175,0.05);
    padding: 17px;
}

.input-heading {
    font-size: 16px;
    font-weight: 800;
    color: #1E3A8A;
    padding: 10px 12px;
    border-radius: 11px;
    background: #EFF6FF;
    margin-bottom: 15px;
}

.input-heading.pink {
    background: #FDF2F8;
    color: #BE185D;
}

.input-heading.teal {
    background: #CCFBF1;
    color: #0F766E;
}

.input-heading.purple {
    background: #F3E8FF;
    color: #7E22CE;
}

label, [data-testid="stWidgetLabel"] p {
    color: #334155 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}

div[data-baseweb="select"] > div {
    border-radius: 10px !important;
    background: #FFFFFF !important;
    border-color: #CBD5E1 !important;
    min-height: 42px;
}

div[data-baseweb="input"] > div {
    border-radius: 10px !important;
    background: #FFFFFF !important;
    border-color: #CBD5E1 !important;
    min-height: 42px;
}

div[data-baseweb="select"] * {
    color: #1E293B !important;
}

input {
    color: #1E293B !important;
}

div[data-testid="stSlider"] [data-baseweb="slider"] {
    padding-top: 5px;
}

/* PREDICTION BUTTON */

div[data-testid="stFormSubmitButton"] button {
    width: 100%;
    min-height: 55px;
    border: none;
    border-radius: 13px;
    background: linear-gradient(100deg, #2563EB, #6366F1, #C026D3);
    color: #FFFFFF;
    font-size: 15px;
    font-weight: 800;
    box-shadow: 0 8px 20px rgba(79,70,229,0.23);
}

div[data-testid="stFormSubmitButton"] button p {
    color: #FFFFFF !important;
}

div[data-testid="stFormSubmitButton"] button:hover {
    border: none;
    color: #FFFFFF;
    background: linear-gradient(100deg, #1D4ED8, #4F46E5, #A21CAF);
}

/* RESULTS */

.result-banner {
    display: flex;
    align-items: center;
    gap: 20px;
    padding: 25px;
    border-radius: 19px;
    margin-top: 12px;
}

.result-high {
    background: linear-gradient(120deg, #FFF1F2, #FFE4E6);
    border: 1px solid #FDA4AF;
}

.result-low {
    background: linear-gradient(120deg, #ECFDF5, #D1FAE5);
    border: 1px solid #6EE7B7;
}

.result-icon {
    width: 65px;
    height: 65px;
    flex-shrink: 0;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 30px;
    background: #FFFFFF;
}

.result-high .result-icon {
    color: #DC2626;
}

.result-low .result-icon {
    color: #059669;
}

.result-title {
    font-size: 22px;
    font-weight: 800;
    color: #172554;
}

.result-description {
    font-size: 12px;
    color: #475569;
    line-height: 1.7;
    margin-top: 5px;
}

/* SUMMARY */

.summary-card {
    padding: 15px 10px;
    min-height: 93px;
    border: 1px solid #DBEAFE;
    border-radius: 14px;
    background: linear-gradient(145deg, #FFFFFF, #F8FAFF);
    text-align: center;
    box-shadow: 0 4px 12px rgba(30,64,175,0.05);
}

.summary-value {
    color: #1E3A8A;
    font-size: 22px;
    font-weight: 800;
    overflow-wrap: anywhere;
}

.summary-label {
    color: #64748B;
    font-size: 10px;
    font-weight: 700;
    margin-top: 5px;
}

/* HEALTH TIP */

.health-tip {
    padding: 16px;
    border: 1px solid #FDE68A;
    border-radius: 14px;
    background: linear-gradient(120deg, #FFFBEB, #FFF7ED);
    color: #92400E;
    font-size: 12px;
    line-height: 1.7;
    margin-top: 18px;
}

/* White Input Fields */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] input {
    background-color: #FFFFFF !important;
    color: #1E293B !important;
    border: 1px solid #CBD5E1 !important;
}

/* Input Text */
input, textarea {
    background-color: #FFFFFF !important;
    color: #1E293B !important;
    -webkit-text-fill-color: #1E293B !important;
}

/* Dropdown Text */
div[data-baseweb="select"] span {
    color: #1E293B !important;
}

/* Dropdown Menu */
ul[data-testid="stSelectboxVirtualDropdown"] {
    background-color: #FFFFFF !important;
}

li[role="option"] {
    background-color: #FFFFFF !important;
    color: #1E293B !important;
}

/* Placeholder */
input::placeholder {
    color: #94A3B8 !important;
    opacity: 1;
}

/* FOOTER */

.app-footer {
    text-align: center;
    margin-top: 45px;
    padding: 20px 10px;
    border-top: 1px solid #DBEAFE;
    color: #64748B;
    font-size: 11px;
    line-height: 1.8;
}

/* RESPONSIVE */

@media (max-width: 768px) {
    .main .block-container {
        padding: 1rem;
    }

    .hero {
        padding: 24px 20px;
    }

    .hero::after {
        font-size: 100px;
        right: 5px;
    }

    .hero-title {
        font-size: 30px;
    }

    .result-banner {
        align-items: flex-start;
        padding: 17px;
    }
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-heart">❤️</div>
        <div class="sidebar-title">HeartCare AI</div>
        <div class="sidebar-subtitle">
            Smarter Predictions for a Healthier Tomorrow
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown(
        '<div class="sidebar-heading">About System</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="sidebar-card">
        HeartCare AI uses a trained
        <b>K-Nearest Neighbors (KNN)</b>
        machine-learning model to classify heart
        disease outcomes from clinical parameters.
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="sidebar-heading">Model Information</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="sidebar-card">
        <div class="sidebar-model">
            <span>Algorithm</span><span>KNN</span>
        </div>
        <div class="sidebar-model">
            <span>Scaling</span><span>StandardScaler</span>
        </div>
        <div class="sidebar-model">
            <span>Task</span><span>Classification</span>
        </div>
        <div class="sidebar-model">
            <span>Output</span><span>Binary</span>
        </div>
        <div class="sidebar-model">
            <span>Processing</span><span>Local</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-warning">
        ⚠️ <b>Educational Use Only</b><br><br>
        This application is intended for educational
        and demonstration purposes. It is not a
        medical diagnostic system.
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# HERO SECTION
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-badge">✦ MACHINE LEARNING &nbsp; • &nbsp; HEALTHCARE</div>
    <h1 class="hero-title">
        Heart Disease <span>Prediction</span>
    </h1>
    <div class="hero-text">
        Enter clinical information to generate a classification
        using your trained KNN model. Explore the input features
        and view the model's output in one place.
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# STAT CARDS
# ============================================================

cols = st.columns(4)

stats = [
    ("🤖", "KNN", "ML Algorithm", "#DBEAFE"),
    ("📊", "11+", "Input Features", "#F3E8FF"),
    ("⚡", "Fast", "Prediction", "#FEF3C7"),
    ("🔒", "Local", "Model Processing", "#CCFBF1")
]

for col, (icon, value, label, color) in zip(cols, stats):
    with col:
        st.markdown(f"""
        <div class="stat-card" style="--stat-color:{color}">
            <div class="stat-icon">{icon}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# PATIENT INFORMATION
# ============================================================

st.markdown("""
<div class="section-header">
    <div class="section-icon">👤</div>
    <div>
        <div class="section-title">Patient Information</div>
        <div class="section-description">
            Enter the clinical parameters used by the model.
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# INPUT FORM
# ============================================================

with st.form("heart_prediction_form"):

    left, right = st.columns(2, gap="large")

    with left:
        with st.container(border=True):
            st.markdown(
                '<div class="input-heading">👤 Basic Information</div>',
                unsafe_allow_html=True
            )

            age = st.slider(
                "Age",
                min_value=18,
                max_value=100,
                value=40
            )

            sex = st.selectbox(
                "Sex",
                ["M", "F"]
            )

            chest_pain = st.selectbox(
                "Chest Pain Type",
                ["ATA", "NAP", "TA", "ASY"]
            )

        with st.container(border=True):
            st.markdown(
                '<div class="input-heading teal">🩸 Blood & Clinical Data</div>',
                unsafe_allow_html=True
            )

            resting_bp = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                min_value=80,
                max_value=200,
                value=120
            )

            cholesterol = st.number_input(
                "Cholesterol (mg/dL)",
                min_value=100,
                max_value=600,
                value=200
            )

            fasting_bs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dL",
                [0, 1],
                format_func=lambda x: "Yes (1)" if x == 1 else "No (0)"
            )

    with right:
        with st.container(border=True):
            st.markdown(
                '<div class="input-heading pink">❤️ Heart Measurements</div>',
                unsafe_allow_html=True
            )

            resting_ecg = st.selectbox(
                "Resting ECG",
                ["Normal", "ST", "LVH"]
            )

            max_hr = st.slider(
                "Maximum Heart Rate",
                min_value=60,
                max_value=220,
                value=150
            )

            exercise_angina = st.selectbox(
                "Exercise-Induced Angina",
                ["Y", "N"]
            )

        with st.container(border=True):
            st.markdown(
                '<div class="input-heading purple">📈 ECG Parameters</div>',
                unsafe_allow_html=True
            )

            oldpeak = st.slider(
                "Oldpeak (ST Depression)",
                min_value=0.0,
                max_value=6.0,
                value=1.0,
                step=0.1
            )

            st_slope = st.selectbox(
                "ST Slope",
                ["Up", "Flat", "Down"]
            )

    st.markdown("<br>", unsafe_allow_html=True)

    submitted = st.form_submit_button(
        "❤️   Generate Heart Disease Prediction   →",
        use_container_width=True
    )

# ============================================================
# PREDICTION
# ============================================================

if submitted:
    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_" + sex: 1,
        "ChestPainType_" + chest_pain: 1,
        "RestingECG_" + resting_ecg: 1,
        "ExerciseAngina_" + exercise_angina: 1,
        "ST_Slope_" + st_slope: 1
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    try:
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]

        st.session_state["prediction"] = int(prediction)
        st.session_state["patient_data"] = {
            "Age": age,
            "Blood Pressure": resting_bp,
            "Cholesterol": cholesterol,
            "Max Heart Rate": max_hr,
            "Sex": sex,
            "Chest Pain": chest_pain,
            "Oldpeak": oldpeak,
            "ST Slope": st_slope
        }

    except Exception as e:
        st.error(f"Prediction error: {e}")

# ============================================================
# DISPLAY RESULT
# ============================================================

if "prediction" in st.session_state:
    prediction = st.session_state["prediction"]
    patient_data = st.session_state["patient_data"]

    st.markdown("""
    <div class="section-header">
        <div class="section-icon">📋</div>
        <div>
            <div class="section-title">Prediction Result</div>
            <div class="section-description">
                Classification generated by the trained KNN model.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if prediction == 1:
        st.markdown("""
        <div class="result-banner result-high">
            <div class="result-icon">⚠️</div>
            <div>
                <div class="result-title">Higher Predicted Risk</div>
                <div class="result-description">
                    The model classified this input as positive
                    for heart disease. This is a model prediction,
                    not a medical diagnosis.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-banner result-low">
            <div class="result-icon">✓</div>
            <div>
                <div class="result-title">Lower Predicted Risk</div>
                <div class="result-description">
                    The model classified this input as negative
                    for heart disease. This does not rule out
                    the possibility of heart disease.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ========================================================
    # PATIENT SUMMARY
    # ========================================================

    st.markdown("""
    <div class="section-header">
        <div class="section-icon">📊</div>
        <div>
            <div class="section-title">Patient Input Summary</div>
            <div class="section-description">
                Key values submitted to the prediction system.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    summary_items = [
        ("👤", patient_data["Age"], "AGE"),
        ("🩸", patient_data["Blood Pressure"], "BLOOD PRESSURE"),
        ("❤️", patient_data["Cholesterol"], "CHOLESTEROL"),
        ("⚡", patient_data["Max Heart Rate"], "MAX HEART RATE"),
        ("👥", patient_data["Sex"], "SEX"),
        ("💗", patient_data["Chest Pain"], "CHEST PAIN"),
        ("📈", patient_data["Oldpeak"], "OLDPEAK"),
        ("〽️", patient_data["ST Slope"], "ST SLOPE")
    ]

    for start in range(0, len(summary_items), 4):
        cols = st.columns(4, gap="medium")

        for col, (icon, value, label) in zip(
            cols, summary_items[start:start + 4]
        ):
            with col:
                st.markdown(f"""
                <div class="summary-card">
                    <div>{icon}</div>
                    <div class="summary-value">{value}</div>
                    <div class="summary-label">{label}</div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("""
    <div class="health-tip">
        💡 <b>Health Reminder</b><br>
        Maintain a balanced diet, stay physically active
        and consult a qualified healthcare professional
        for medical advice or concerns.
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="app-footer">
    ❤️ <b>HeartCare AI</b> &nbsp; • &nbsp; Machine Learning Healthcare Project
    <br>
    Educational and demonstration purposes only.
    This application is not a medical diagnostic tool.
</div>
""", unsafe_allow_html=True)
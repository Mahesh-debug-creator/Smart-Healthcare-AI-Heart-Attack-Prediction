import streamlit as st
import joblib
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import numpy as np

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="CardioNeuro Risk Analyzer",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Main background */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f1117 0%, #1a1f2e 100%);
}
[data-testid="stHeader"] { background: transparent; }

/* Section card */
.section-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 1.5rem 1.75rem 1rem;
    margin-bottom: 1.25rem;
}
.section-title {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #7c8db5;
    margin-bottom: 0.9rem;
}

/* Result cards */
.result-card {
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    margin-top: 0.5rem;
}
.result-card-heart {
    background: linear-gradient(135deg, #1a2a3a 0%, #0d1b2a 100%);
    border: 1px solid #1e4976;
}
.result-card-brain {
    background: linear-gradient(135deg, #1e1a2e 0%, #120d1f 100%);
    border: 1px solid #3d2060;
}
.result-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #7c8db5;
    margin-bottom: 0.25rem;
}
.result-value {
    font-size: 2.6rem;
    font-weight: 800;
    line-height: 1.1;
}
.result-sub {
    font-size: 0.9rem;
    color: #a0aec0;
    margin-top: 0.3rem;
}
.badge {
    display: inline-block;
    padding: 0.3rem 0.9rem;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 700;
    margin-top: 0.75rem;
}
.badge-low    { background: #14532d; color: #4ade80; }
.badge-mod    { background: #713f12; color: #fbbf24; }
.badge-high   { background: #7f1d1d; color: #f87171; }
.badge-yes    { background: #7f1d1d; color: #f87171; }
.badge-no     { background: #14532d; color: #4ade80; }

/* Risk factor pill */
.factor-pill {
    display: inline-block;
    background: rgba(248,113,113,0.12);
    border: 1px solid rgba(248,113,113,0.25);
    color: #fca5a5;
    border-radius: 8px;
    padding: 0.25rem 0.65rem;
    font-size: 0.8rem;
    margin: 0.2rem 0.2rem 0 0;
}

/* Predict button */
div[data-testid="stButton"] > button {
    width: 100%;
    background: linear-gradient(90deg, #3b82f6, #8b5cf6);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.75rem 1.5rem;
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    cursor: pointer;
    transition: opacity 0.2s;
}
div[data-testid="stButton"] > button:hover { opacity: 0.85; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def yes_no(val):
    return 1 if val == "Yes" else 0


def calculate_brain_damage_risk(age, bp_high, bp_low, diabetes, smoking,
                                 cholesterol, family_history, bmi, stress_level,
                                 triglycerides, alcohol_consumption, sleep_hours_per_day):
    score = 0
    flagged_factors = []

    if age >= 70:
        score += 20; flagged_factors.append("Advanced age (≥70)")  # noqa: E702
    elif age >= 60:
        score += 15; flagged_factors.append("Age 60–69")
    elif age >= 50:
        score += 10; flagged_factors.append("Age 50–59")
    elif age >= 40:
        score += 5

    if bp_high >= 160:
        score += 20
        flagged_factors.append("Stage 2 hypertension (systolic ≥160 mmHg)")
    elif bp_high >= 140:
        score += 12 
        flagged_factors.append("Stage 1 hypertension (systolic 140–159 mmHg)")
    elif bp_high >= 120:
        score += 5

    if bp_low >= 100:
        score += 5; flagged_factors.append("High diastolic BP (≥100 mmHg)")
    elif bp_low >= 90:
        score += 2

    if diabetes == "Yes":
        score += 8; flagged_factors.append("Diabetes")
    if smoking == "Yes":
        score += 8; flagged_factors.append("Smoking")

    if cholesterol >= 240:
        score += 8; flagged_factors.append("High cholesterol (≥240 mg/dL)")
    elif cholesterol >= 200:
        score += 4

    if family_history == "Yes":
        score += 8; flagged_factors.append("Family history of cardiovascular disease")

    if bmi >= 35:
        score += 8; flagged_factors.append("Severe obesity (BMI ≥35)")
    elif bmi >= 30:
        score += 5; flagged_factors.append("Obesity (BMI 30–34.9)")
    elif bmi >= 25:
        score += 2

    if stress_level >= 7:
        score += 6; flagged_factors.append("High stress level")
    elif stress_level >= 4:
        score += 3

    if triglycerides >= 500:
        score += 6; flagged_factors.append("Very high triglycerides (≥500 mg/dL)")
    elif triglycerides >= 200:
        score += 4; flagged_factors.append("High triglycerides (≥200 mg/dL)")
    elif triglycerides >= 150:
        score += 2

    if alcohol_consumption == "Yes":
        score += 4; flagged_factors.append("Alcohol consumption")

    if sleep_hours_per_day < 6:
        score += 4; flagged_factors.append("Sleep deprivation (<6 hrs/day)")
    elif sleep_hours_per_day > 9:
        score += 2; flagged_factors.append("Excessive sleep (>9 hrs/day)")

    score = min(score, 100)
    category = "Low" if score <= 30 else ("Moderate" if score <= 60 else "High")
    return score, category, flagged_factors


# ── Load models & encoders ────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model = load_model(r'artifacts/model.h5')
    return {
        "model": model,
        "continent": joblib.load(r'artifacts/continent_encoder.joblib'),
        "country":   joblib.load(r'artifacts/country_encoder.joblib'),
        "diet":      joblib.load(r'artifacts/diet_encoder.joblib'),
        "gender":    joblib.load(r'artifacts/gender_encoder.joblib'),
        "hemisphere":joblib.load(r'artifacts/hemisphere_encoder.joblib'),
    }

artifacts = load_artifacts()
MODEL             = artifacts["model"]
continent_encoder = artifacts["continent"]
country_encoder   = artifacts["country"]
diet_encoder      = artifacts["diet"]
gender_encoder    = artifacts["gender"]
hemisphere_encoder= artifacts["hemisphere"]


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 🫀 CardioNeuro Risk Analyzer")
st.markdown(
    "<p style='color:#7c8db5;margin-top:-0.5rem;margin-bottom:1.5rem;'>"
    "AI-powered early detection of heart disease &amp; brain damage risk</p>",
    unsafe_allow_html=True,
)

# ── Input form ────────────────────────────────────────────────────────────────

# --- Section 1: Personal Information ---
st.markdown('<div class="section-card"><div class="section-title">👤 Personal Information</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
age     = c1.number_input("Age", min_value=5, max_value=120, value=30)
gender  = c2.selectbox("Gender", options=gender_encoder.classes_)
income  = c3.slider("Annual Income ($)", min_value=0, max_value=1_000_000, step=1000)

c4, c5, c6 = st.columns(3)
country   = c4.selectbox("Country", options=country_encoder.classes_)
continent = c5.selectbox("Continent", options=continent_encoder.classes_)
hemisphere= c6.selectbox("Hemisphere", options=hemisphere_encoder.classes_)
st.markdown('</div>', unsafe_allow_html=True)

# --- Section 2: Vitals & Lab Values ---
st.markdown('<div class="section-card"><div class="section-title">🩺 Vitals &amp; Lab Values</div>', unsafe_allow_html=True)
v1, v2, v3 = st.columns(3)
cholesterol  = v1.number_input("Cholesterol (mg/dL)", min_value=0.0, value=180.0)
heart_rate   = v2.number_input("Heart Rate (bpm)", min_value=0.0, value=70.0)
trigycerides = v3.number_input("Triglycerides (mg/dL)", min_value=0.0, value=150.0)

v4, v5, v6 = st.columns(3)
high_bp = v4.number_input("Systolic BP (mmHg)", min_value=0.0, value=120.0)
low_bp  = v5.number_input("Diastolic BP (mmHg)", min_value=0.0, value=80.0)
bmi     = v6.slider("BMI", min_value=5.0, max_value=50.0, value=22.0)
st.markdown('</div>', unsafe_allow_html=True)

# --- Section 3: Lifestyle ---
st.markdown('<div class="section-card"><div class="section-title">🏃 Lifestyle</div>', unsafe_allow_html=True)
l1, l2, l3 = st.columns(3)
smoking              = l1.selectbox("Smoking", options=["No", "Yes"])
alocohol_consumption = l2.selectbox("Alcohol Consumption", options=["No", "Yes"])
diet                 = l3.selectbox("Diet Type", options=diet_encoder.classes_)

l4, l5, l6 = st.columns(3)
exercise_hours_per_week       = l4.number_input("Exercise Hours / Week", min_value=0.0, value=3.0)
physical_activity_days_per_week = l5.number_input("Active Days / Week", min_value=0.0, max_value=7.0, value=3.0)
sleep_hours_per_day           = l6.number_input("Sleep Hours / Day", min_value=0.0, max_value=24.0, value=7.0)

l7, l8 = st.columns(2)
sedentary_hours_per_day = l7.slider("Sedentary Hours / Day", min_value=0.0, max_value=8.99, value=4.0)
stress_level            = l8.slider("Stress Level (0–9)", min_value=0, max_value=9, value=3)
st.markdown('</div>', unsafe_allow_html=True)

# --- Section 4: Medical History ---
st.markdown('<div class="section-card"><div class="section-title">🏥 Medical History</div>', unsafe_allow_html=True)
m1, m2, m3, m4, m5 = st.columns(5)
diabetes              = m1.selectbox("Diabetes", options=["No", "Yes"])
family_history        = m2.selectbox("Family History", options=["No", "Yes"])
obesity               = m3.selectbox("Obesity", options=["No", "Yes"])
previous_heart_problem= m4.selectbox("Previous Heart Problem", options=["No", "Yes"])
medication_use        = m5.selectbox("On Heart Medication", options=["No", "Yes"])
st.markdown('</div>', unsafe_allow_html=True)

# ── Predict button ────────────────────────────────────────────────────────────
_, btn_col, _ = st.columns([1, 2, 1])
submit = btn_col.button("🔍 Analyze Risk")

# ── Results ───────────────────────────────────────────────────────────────────
if submit:
    if low_bp > high_bp:
        st.error("⚠️ Diastolic BP cannot be greater than Systolic BP.")
    else:
        features = np.array([
            age,
            gender_encoder.transform([gender])[0],
            cholesterol,
            heart_rate,
            yes_no(diabetes),
            yes_no(family_history),
            yes_no(smoking),
            yes_no(obesity),
            yes_no(alocohol_consumption),
            exercise_hours_per_week,
            diet_encoder.transform([diet])[0],
            yes_no(previous_heart_problem),
            yes_no(medication_use),
            stress_level,
            sedentary_hours_per_day,
            bmi,
            trigycerides,
            physical_activity_days_per_week,
            sleep_hours_per_day,
            country_encoder.transform([country])[0],
            continent_encoder.transform([continent])[0],
            hemisphere_encoder.transform([hemisphere])[0],
            high_bp,
            low_bp,
        ], dtype=np.float32).reshape(1, -1)

        prediction_prob = float(MODEL.predict(features)[0][0])
        prediction_label = "Yes" if prediction_prob >= 0.5 else "No"
        heart_pct = int(round(prediction_prob * 100))

        brain_score, brain_category, brain_factors = calculate_brain_damage_risk(
            age=age, bp_high=high_bp, bp_low=low_bp,
            diabetes=diabetes, smoking=smoking, cholesterol=cholesterol,
            family_history=family_history, bmi=bmi, stress_level=stress_level,
            triglycerides=trigycerides, alcohol_consumption=alocohol_consumption,
            sleep_hours_per_day=sleep_hours_per_day,
        )

        st.markdown("---")
        st.markdown("### 📊 Risk Analysis Results")

        heart_col, brain_col = st.columns(2)

        # ── Heart Disease Card ──
        heart_badge = "badge-yes" if prediction_label == "Yes" else "badge-no"
        heart_badge_text = "⚠ At Risk" if prediction_label == "Yes" else "✓ Low Risk"
        with heart_col:
            st.markdown(f"""
<div class="result-card result-card-heart">
  <div class="result-label">❤️ Heart Disease Risk</div>
  <div class="result-value" style="color:{'#f87171' if prediction_label=='Yes' else '#4ade80'}">
    {heart_pct}%
  </div>
  <div class="result-sub">Model confidence score</div>
  <div class="badge {heart_badge}">{heart_badge_text}</div>
  <hr style="border-color:rgba(255,255,255,0.08);margin:1rem 0 0.75rem">
  <div style="font-size:0.82rem;color:#94a3b8;">
    Probability threshold: 50% &nbsp;|&nbsp; Raw score: {prediction_prob:.4f}
  </div>
</div>""", unsafe_allow_html=True)

        # ── Brain Damage Card ──
        brain_color_map = {"Low": "#4ade80", "Moderate": "#fbbf24", "High": "#f87171"}
        brain_badge_map = {"Low": "badge-low", "Moderate": "badge-mod", "High": "badge-high"}
        brain_icon_map  = {"Low": "✓ Low Risk", "Moderate": "⚡ Moderate Risk", "High": "⚠ High Risk"}
        brain_color     = brain_color_map[brain_category]
        with brain_col:
            factors_html = "".join(f'<span class="factor-pill">{f}</span>' for f in brain_factors) \
                           if brain_factors else '<span style="color:#64748b;font-size:0.82rem;">No major factors identified</span>'
            st.markdown(f"""
<div class="result-card result-card-brain">
  <div class="result-label">🧠 Brain Damage Risk</div>
  <div class="result-value" style="color:{brain_color}">{brain_score}<span style="font-size:1.2rem;font-weight:400;color:#7c8db5"> / 100</span></div>
  <div class="result-sub">Weighted clinical risk score</div>
  <div class="badge {brain_badge_map[brain_category]}">{brain_icon_map[brain_category]}</div>
  <hr style="border-color:rgba(255,255,255,0.08);margin:1rem 0 0.75rem">
  <div style="font-size:0.78rem;color:#94a3b8;margin-bottom:0.5rem;font-weight:600;letter-spacing:0.05em;text-transform:uppercase;">
    Contributing Factors
  </div>
  <div>{factors_html}</div>
</div>""", unsafe_allow_html=True)




import re
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import RandomForestClassifier

# ----------------------------
# Page setup
# ----------------------------
st.set_page_config(
    page_title="CareMatch AI Triage Assistant",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 CareMatch – AI Triage Assistant (Prototype)")
st.caption(
    "This is a prototype triage assistant built for the CareMatch case study. "
    "It reads a patient’s condition summary and structured intake fields to recommend a routing specialty."
)

with st.expander("⚠️ Safety note (important)", expanded=False):
    st.write(
        "This tool is for academic demonstration only. It does **not** provide medical diagnosis. "
        "If the summary includes red-flag symptoms, the assistant will recommend Emergency/ER."
    )

# ----------------------------
# Text cleaning + guardrails
# ----------------------------
PEDIATRIC_HINTS = ["child", "kid", "toddler", "baby", "infant", "newborn", "teen", "adolescent", "pediatric"]
SKIN_HINTS = ["rash", "itch", "hives", "eczema", "acne", "psoriasis", "skin", "lesion", "blister"]
RESP_HINTS = ["cough", "fever", "sore throat", "runny nose", "congestion", "wheezing", "flu"]
MENTAL_HINTS = ["anxiety", "panic", "depression", "suicid", "self harm", "hallucination", "bipolar", "ptsd"]
RED_FLAG_HINTS = [
    "trouble breathing", "shortness of breath", "chest pain", "blue lips", "fainting",
    "severe bleeding", "seizure", "unresponsive", "stroke", "slurred speech", "confusion",
    "cannot keep fluids", "severe dehydration", "severe pain"
]

def clean_text(t: str) -> str:
    if not isinstance(t, str):
        return ""
    t = t.strip().lower()
    t = re.sub(r"\b(hi|hello|hey|thanks|thank you|pls|please)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def contains_any(text: str, keywords) -> bool:
    return any(k in text for k in keywords)

def confidence_label(p: float) -> str:
    if p >= 0.70:
        return "High"
    if p >= 0.45:
        return "Medium"
    return "Low"

def triage_priority(urgency_score: int, red_flag: bool) -> str:
    if red_flag or urgency_score == 5:
        return "EMERGENCY"
    if urgency_score == 4:
        return "HIGH"
    if urgency_score == 3:
        return "MEDIUM"
    return "LOW"

def timeframe(urgency_score: int, red_flag: bool) -> str:
    if red_flag or urgency_score == 5:
        return "Immediate / Same-day"
    if urgency_score == 4:
        return "Within 24–48 hours"
    if urgency_score == 3:
        return "Within 3–7 days"
    return "Routine / Next available"

def appointment_type(urgency_score: int, red_flag: bool) -> str:
    if red_flag or urgency_score >= 4:
        return "In-person"
    return "Telehealth"

def guardrail_override(summary_clean: str, age: int, mh_flag: int, urgency_score: int):
    reasons = []
    red = contains_any(summary_clean, RED_FLAG_HINTS)

    if red:
        reasons.append("Red-flag symptoms detected → Emergency evaluation recommended.")
        return "Emergency/ER", reasons, True, True

    pediatric = (age < 18) or contains_any(summary_clean, PEDIATRIC_HINTS)
    if pediatric:
        reasons.append("Pediatric indicators detected (age < 18 or child-related keywords).")
        if mh_flag == 1 or contains_any(summary_clean, MENTAL_HINTS):
            reasons.append("Mental health indicators detected for pediatric case.")
            return "Pediatrics (with Behavioral Health)", reasons, False, False
        return "Pediatrics", reasons, False, False

    if mh_flag == 1 or contains_any(summary_clean, MENTAL_HINTS):
        reasons.append("Mental health flag/keywords detected → Psychiatry/Behavioral Health.")
        return "Psychiatry", reasons, False, False

    resp = contains_any(summary_clean, RESP_HINTS)
    skin = contains_any(summary_clean, SKIN_HINTS)
    if resp and not skin:
        reasons.append("Respiratory/viral keywords detected → Primary Care route.")
        if urgency_score >= 4:
            return "Internal Medicine", reasons, False, False
        return "Family Medicine", reasons, False, False

    if skin and not resp:
        reasons.append("Skin-related keywords detected → Dermatology route.")
        return "Dermatology", reasons, False, False

    return None, reasons, False, False


# ----------------------------
# Load dataset (from repo)
# ----------------------------
@st.cache_data
def load_data():
    # Put your CSV in the repo root: carematch_requests.csv
    df = pd.read_csv("carematch_requests.csv")
    return df

# ----------------------------
# Train free ML model (specialty prediction)
# ----------------------------
@st.cache_resource
def train_model(df: pd.DataFrame):
    # Keep only rows with target + text
    df = df.dropna(subset=["provider_specialty", "condition_summary"]).copy()

    # Minimal feature set (same idea as your notebook)
    X = df[[
        "condition_summary",
        "age",
        "urgency_score",
        "chronic_conditions_count",
        "mental_health_flag"
    ]].copy()

    y = df["provider_specialty"].astype(str).copy()

    # Preprocessing: text TF-IDF + numeric scaling
    text_col = "condition_summary"
    num_cols = ["age", "urgency_score", "chronic_conditions_count", "mental_health_flag"]

    pre = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=800, ngram_range=(1, 2)), text_col),
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())]), num_cols),
        ]
    )

    clf = RandomForestClassifier(
        n_estimators=400,
        max_depth=14,
        min_samples_leaf=4,
        random_state=42
    )

    model = Pipeline([("prep", pre), ("clf", clf)])
    model.fit(X, y)
    return model


# ----------------------------
# Sidebar controls
# ----------------------------
st.sidebar.header("⚙️ Controls")
use_guardrails = st.sidebar.checkbox("Enable safety guardrails (recommended)", value=True)
show_debug = st.sidebar.checkbox("Show debug details", value=False)
top_k = st.sidebar.slider("Top-K suggestions", 3, 6, 5)

st.sidebar.divider()
st.sidebar.subheader("📦 Data & Model")
data_ok = True
try:
    df = load_data()
    model = train_model(df)
    st.sidebar.success("Dataset loaded + model trained")
except Exception as e:
    data_ok = False
    st.sidebar.error("Could not load data/model. Upload carematch_requests.csv to repo root.")
    st.sidebar.caption(str(e))


# ----------------------------
# Main input UI
# ----------------------------
col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("Patient intake")
    summary = st.text_area(
        "Condition summary",
        placeholder="Example: 'Child has fever and cough for 3 days. No trouble breathing.'",
        height=120
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        age = st.number_input("Age", min_value=0, max_value=120, value=35, step=1)
    with c2:
        urgency = st.slider("Urgency (1–5)", 1, 5, 3)
    with c3:
        chronic = st.slider("Chronic count", 0, 10, 0)
    with c4:
        mh = st.selectbox("MH flag", [0, 1], index=0)

    run = st.button("✅ Generate Triage Card", type="primary")

with col2:
    st.subheader("Output")
    st.write("Triage card will appear here after you click **Generate**.")

# ----------------------------
# Generate output
# ----------------------------
if run:
    if not summary or len(summary.strip()) < 5:
        st.warning("Please enter a condition summary.")
        st.stop()

    summary_clean = clean_text(summary)

    # Consistency warning
    if contains_any(summary_clean, PEDIATRIC_HINTS) and age >= 18:
        st.info("Consistency note: text suggests a child, but age is adult. Consider adjusting age.")

    red_flag = contains_any(summary_clean, RED_FLAG_HINTS)

    # Guardrail override (optional)
    override_specialty = None
    reasons = []
    escalation = False

    if use_guardrails:
        override_specialty, reasons, escalation, red_flag = guardrail_override(summary_clean, int(age), int(mh), int(urgency))

    # ML model prediction (if available)
    ml_specialty = None
    conf = None
    probs = None
    classes = None

    if data_ok:
        X_new = pd.DataFrame([{
            "condition_summary": summary_clean,
            "age": age,
            "urgency_score": urgency,
            "chronic_conditions_count": chronic,
            "mental_health_flag": mh
        }])

        probs = model.predict_proba(X_new)[0]
        classes = np.array(model.classes_, dtype=str)
        top_idx = np.argsort(probs)[::-1]

        ml_specialty = classes[top_idx[0]]
        conf = float(probs[top_idx[0]])

    # Final routing decision
    final_specialty = override_specialty if override_specialty is not None else ml_specialty

    # Safe fallback if ML confidence low
    fallback_note = None
    if final_specialty is None:
        final_specialty = "Family Medicine"
        fallback_note = "Model unavailable → defaulted to Primary Care routing."
    elif override_specialty is None and conf is not None and confidence_label(conf) == "Low":
        fallback_note = "Low model confidence → safest routing is Primary Care."
        if contains_any(summary_clean, RESP_HINTS):
            final_specialty = "Family Medicine"
        else:
            final_specialty = "Internal Medicine"

    # Build triage card fields
    pri = triage_priority(int(urgency), red_flag)
    tf = timeframe(int(urgency), red_flag)
    appt = appointment_type(int(urgency), red_flag)

    st.divider()
    st.markdown("## ✅ AI TRIAGE CARD (Prototype)")
    st.markdown(
        f"""
**TRIAGE_PRIORITY:** `{pri}`  
**RECOMMENDED_SPECIALTY:** **{final_specialty}**  
**TIMEFRAME:** **{tf}**  
**APPOINTMENT TYPE:** **{appt}**  
**ESCALATION FLAG:** **{escalation}**
"""
    )

    if conf is not None:
        st.markdown(f"**MODEL CONFIDENCE:** **{conf:.2%}** ({confidence_label(conf)})")

    if fallback_note:
        st.info(fallback_note)

    if reasons:
        st.markdown("### Reasons / Guardrails")
        for r in reasons:
            st.write(f"- {r}")

    # Top-K table + chart
    if probs is not None and classes is not None:
        k = min(top_k, len(classes))
        idx = np.argsort(probs)[::-1][:k]
        top_tbl = pd.DataFrame({
            "Specialty": classes[idx],
            "Probability": probs[idx]
        }).sort_values("Probability", ascending=False)
        top_tbl["Probability"] = (top_tbl["Probability"] * 100).round(2)

        st.markdown("### Top specialty suggestions (ML model)")
        st.dataframe(top_tbl, use_container_width=True)

        st.bar_chart(top_tbl.set_index("Specialty")["Probability"])

    if show_debug:
        st.markdown("### Debug")
        st.write({
            "cleaned_summary": summary_clean,
            "red_flag": red_flag,
            "age": age,
            "urgency": urgency,
            "chronic": chronic,
            "mh_flag": mh,
            "guardrails_on": use_guardrails
        })

# ----------------------------
# Optional: quick evaluation section (for report)
# ----------------------------
st.divider()
with st.expander("📊 Optional: Quick sanity evaluation (for report)", expanded=False):
    st.write("Run quick checks to support your write-up (no clinical labels needed).")
    if data_ok:
        # simple sample evaluation
        eval_df = df.dropna(subset=["condition_summary", "provider_specialty"]).sample(200, random_state=42).copy()
        X_eval = eval_df[["condition_summary", "age", "urgency_score", "chronic_conditions_count", "mental_health_flag"]]
        y_eval = eval_df["provider_specialty"].astype(str)

        y_pred = model.predict(X_eval)
        acc = (y_pred == y_eval).mean()

        st.write(f"**Sample accuracy (proxy, 200 rows):** {acc:.2%}")
        st.caption("This is a proxy metric because we are predicting the observed specialty assignment, not clinician triage ground-truth.")
    else:
        st.warning("Upload `carematch_requests.csv` to enable evaluation.")

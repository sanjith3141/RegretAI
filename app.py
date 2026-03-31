import streamlit as st
import joblib
import pandas as pd

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Regret Predictor",
    layout="centered"
)

# =========================
# TRAINED RANGES
# =========================
RANGES = {
    "price": (50, 200000),
    "income": (10000, 300000),
    "savings": (0, 1000000),
    "discount": (0, 80),
    "impulsiveness": (1, 10),
    "research": (1, 10)
}

# =========================
# CLEAN STYLING
# =========================
st.markdown("""
<style>
.main-card {
    padding: 20px;
    border-radius: 12px;
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
}

.title {
    font-size: 34px;
    font-weight: 700;
    color: #111827;
}

.subtitle {
    color: #6b7280;
    margin-bottom: 20px;
}

.range-text {
    font-size: 12px;
    color: #9ca3af;
    margin-top: -10px;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================
model = joblib.load("saved_model/model.pkl")

# =========================
# HEADER
# =========================
st.markdown('<div class="title">Regret Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Make smarter purchase decisions</div>', unsafe_allow_html=True)

# =========================
# INPUT SECTION
# =========================
st.markdown('<div class="main-card">', unsafe_allow_html=True)

price = st.number_input("Price (INR)", min_value=0)
st.markdown(f"<div class='range-text'>Range: {RANGES['price'][0]} - {RANGES['price'][1]}</div>", unsafe_allow_html=True)

income = st.number_input("Monthly Income (INR)", min_value=1)
st.markdown(f"<div class='range-text'>Range: {RANGES['income'][0]} - {RANGES['income'][1]}</div>", unsafe_allow_html=True)

savings = st.number_input("Savings (INR)", min_value=0)
st.markdown(f"<div class='range-text'>Range: {RANGES['savings'][0]} - {RANGES['savings'][1]}</div>", unsafe_allow_html=True)

category = st.selectbox(
    "Category",
    ["electronics", "clothing", "grocery", "luxury", "education", "subscriptions"]
)

discount = st.slider("Discount (%)", 0, 80)

urgency_map = {"Low": 1, "Medium": 2, "High": 3}
urgency = urgency_map[st.selectbox("Urgency", list(urgency_map.keys()))]

brand = st.slider("Brand Importance", 1, 5)
peer = st.slider("Peer Influence", 1, 10)

mood_map = {"Sad": 0, "Neutral": 1, "Happy": 2}
mood = mood_map[st.selectbox("Mood", list(mood_map.keys()))]

impulsiveness = st.slider("Impulsiveness", 1, 10)
research = st.slider("Research Level (1-10)", 1, 10)

st.markdown('</div>', unsafe_allow_html=True)

# =========================
# PREDICT
# =========================
if st.button("Predict"):

    out_of_range = []

    def check_range(val, key):
        low, high = RANGES[key]
        return low <= val <= high

    if not check_range(price, "price"):
        out_of_range.append("Price")

    if not check_range(income, "income"):
        out_of_range.append("Income")

    if not check_range(savings, "savings"):
        out_of_range.append("Savings")

    if not check_range(impulsiveness, "impulsiveness"):
        out_of_range.append("Impulsiveness")

    if not check_range(research, "research"):
        out_of_range.append("Research")

    if out_of_range:
        st.warning(f"Inputs outside trained range: {', '.join(out_of_range)}")

    input_data = pd.DataFrame([{
        "price": price,
        "income": income,
        "savings": savings,
        "category": category,
        "discount": discount,
        "urgency": urgency,
        "brand": brand,
        "peer_influence": peer,
        "mood": mood,
        "impulsiveness": impulsiveness,
        "research": research
    }])

    input_data["price_income_ratio"] = input_data["price"] / input_data["income"]
    input_data["price_savings_ratio"] = input_data["price"] / (input_data["savings"] + 1000)

    prob = model.predict_proba(input_data)[0][1]

    # =========================
    # RESULT SECTION
    # =========================
    st.markdown('<div class="main-card">', unsafe_allow_html=True)

    st.subheader(f"Regret Probability: {round(prob*100,2)}%")

    if prob < 0.3:
        st.success("Low Risk")
    elif prob < 0.6:
        st.warning("Medium Risk")
    else:
        st.error("High Risk")

    ratio = price / income

    if price > savings:
        st.error("Exceeds your savings")

    if ratio > 0.5:
        st.error("More than 50 percent of your income")
    elif ratio > 0.3:
        st.warning("Significant expense relative to income")

    if impulsiveness > 7 and research < 4:
        st.warning("High impulsiveness with low research")

    if out_of_range:
        st.info("Prediction may be less reliable due to out-of-range inputs.")

    st.markdown('</div>', unsafe_allow_html=True)

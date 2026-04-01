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

.section-label {
    font-size: 14px;
    font-weight: 600;
    color: #111827;
    margin-bottom: 12px;
    display: block;
}

.selection-display {
    padding: 12px 16px;
    background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
    color: white;
    border-radius: 8px;
    font-weight: 600;
    text-align: center;
    margin-bottom: 16px;
    border: 2px solid #1d4ed8;
    box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
}

.selection-display.empty {
    background-color: #f9fafb;
    color: #9ca3af;
    border-color: #d1d5db;
    box-shadow: none;
}

/* Result Section Styles */
.result-header {
    text-align: center;
    margin-bottom: 30px;
    padding-bottom: 20px;
    border-bottom: 2px solid #f0f0f0;
}

.probability-display {
    font-size: 56px;
    font-weight: 800;
    color: #111827;
    text-align: center;
    margin-bottom: 15px;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}

.risk-badge {
    display: inline-block;
    padding: 12px 28px;
    border-radius: 25px;
    font-weight: 700;
    font-size: 16px;
    text-align: center;
    margin-bottom: 20px;
}

.risk-low {
    background: linear-gradient(135deg, #dcfce7 0%, #bbf7d0 100%);
    color: #166534;
    border: 2px solid #16a34a;
    box-shadow: 0 4px 6px rgba(22, 163, 74, 0.1);
}

.risk-medium {
    background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
    color: #92400e;
    border: 2px solid #f59e0b;
    box-shadow: 0 4px 6px rgba(245, 158, 11, 0.1);
}

.risk-high {
    background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
    color: #991b1b;
    border: 2px solid #dc2626;
    box-shadow: 0 4px 6px rgba(220, 38, 38, 0.1);
}

.metrics-container {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin: 25px 0;
}

.metric-card {
    background: linear-gradient(135deg, #f9fafb 0%, #f3f4f6 100%);
    padding: 18px;
    border-radius: 12px;
    text-align: center;
    border-left: 5px solid #3b82f6;
    transition: all 0.3s ease;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
}

.metric-value {
    font-size: 28px;
    font-weight: 800;
    color: #1f2937;
    font-family: 'Courier New', monospace;
}

.metric-label {
    font-size: 11px;
    color: #6b7280;
    margin-top: 8px;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 600;
}

.metric-label-container {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    flex-wrap: wrap;
}

.info-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 18px;
    height: 18px;
    border-radius: 50%;
    background-color: #3b82f6;
    color: white;
    font-size: 12px;
    font-weight: 700;
    cursor: help;
    transition: all 0.2s ease;
    flex-shrink: 0;
}

.info-icon:hover {
    background-color: #2563eb;
    transform: scale(1.1);
}

.tooltip {
    position: relative;
    display: inline-block;
}

.tooltip .tooltiptext {
    visibility: hidden;
    width: 220px;
    background-color: #1f2937;
    color: #fff;
    text-align: center;
    border-radius: 8px;
    padding: 12px;
    position: absolute;
    z-index: 1;
    bottom: 130%;
    left: 50%;
    margin-left: -110px;
    opacity: 0;
    transition: opacity 0.3s;
    font-size: 12px;
    line-height: 1.5;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    border: 1px solid #3b82f6;
}

.tooltip .tooltiptext::after {
    content: "";
    position: absolute;
    top: 100%;
    left: 50%;
    margin-left: -5px;
    border-width: 5px;
    border-style: solid;
    border-color: #1f2937 transparent transparent transparent;
}

.tooltip:hover .tooltiptext {
    visibility: visible;
    opacity: 1;
}

.insights-section {
    margin-top: 30px;
    padding-top: 20px;
    border-top: 2px solid #f0f0f0;
}

.insights-title {
    font-size: 14px;
    font-weight: 700;
    color: #111827;
    margin-bottom: 16px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    display: flex;
    align-items: center;
    gap: 8px;
}

.insight-item {
    margin-bottom: 12px;
    padding: 12px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 500;
}

.insight-success {
    background-color: #f0fdf4;
    color: #166534;
    border-left: 4px solid #16a34a;
}

.insight-warning {
    background-color: #fffbeb;
    color: #92400e;
    border-left: 4px solid #f59e0b;
}

.insight-error {
    background-color: #fef2f2;
    color: #991b1b;
    border-left: 4px solid #dc2626;
}

.recommendation-box {
    background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
    border-left: 5px solid #0ea5e9;
    padding: 16px;
    border-radius: 8px;
    margin-top: 20px;
    font-size: 13px;
    color: #0c4a6e;
    font-weight: 500;
    line-height: 1.6;
}

.divider {
    height: 1px;
    background: linear-gradient(to right, transparent, #e5e7eb, transparent);
    margin: 20px 0;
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

# Initialize session state
if 'category' not in st.session_state:
    st.session_state.category = None
if 'urgency' not in st.session_state:
    st.session_state.urgency = None
if 'mood' not in st.session_state:
    st.session_state.mood = None

# Category Selection
st.markdown('<label class="section-label">Category</label>', unsafe_allow_html=True)
category_options = ["Electronics", "Clothing", "Grocery", "Luxury", "Education", "Subscriptions"]
category_cols = st.columns(6)

for idx, option in enumerate(category_options):
    with category_cols[idx]:
        if st.button(option, key=f"cat_{option}", use_container_width=True):
            st.session_state.category = option.lower()

# Display selected category
if st.session_state.category:
    st.markdown(f'<div class="selection-display">✓ Selected: {st.session_state.category.capitalize()}</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="selection-display empty">Select a category</div>', unsafe_allow_html=True)

category = st.session_state.category

discount = st.slider("Discount (%)", 0, 80)

# Urgency Selection
st.markdown('<label class="section-label">Urgency</label>', unsafe_allow_html=True)
urgency_options = ["Low", "Medium", "High"]
urgency_map = {"Low": 1, "Medium": 2, "High": 3}
urgency_cols = st.columns(3)

for idx, option in enumerate(urgency_options):
    with urgency_cols[idx]:
        if st.button(option, key=f"urg_{option}", use_container_width=True):
            st.session_state.urgency = option

# Display selected urgency
if st.session_state.urgency:
    st.markdown(f'<div class="selection-display">✓ Selected: {st.session_state.urgency}</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="selection-display empty">Select urgency level</div>', unsafe_allow_html=True)

urgency = urgency_map.get(st.session_state.urgency, None) if st.session_state.urgency else None

brand = st.slider("Brand Importance", 1, 5)
peer = st.slider("Peer Influence", 1, 10)

# Mood Selection
st.markdown('<label class="section-label">Mood</label>', unsafe_allow_html=True)
mood_options = ["Sad", "Neutral", "Happy"]
mood_map = {"Sad": 0, "Neutral": 1, "Happy": 2}
mood_cols = st.columns(3)

for idx, option in enumerate(mood_options):
    with mood_cols[idx]:
        if st.button(option, key=f"mood_{option}", use_container_width=True):
            st.session_state.mood = option

# Display selected mood
if st.session_state.mood:
    st.markdown(f'<div class="selection-display">✓ Selected: {st.session_state.mood}</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="selection-display empty">Select your mood</div>', unsafe_allow_html=True)

mood = mood_map.get(st.session_state.mood, None) if st.session_state.mood else None

impulsiveness = st.slider("Impulsiveness", 1, 10)
research = st.slider("Research Level (1-10)", 1, 10)

st.markdown('</div>', unsafe_allow_html=True)

# =========================
# PREDICT
# =========================
if st.button("Predict", use_container_width=True):

    # Validate selections
    if category is None:
        st.error("❌ Please select a category")
        st.stop()
    
    if urgency is None:
        st.error("❌ Please select urgency level")
        st.stop()
    
    if mood is None:
        st.error("❌ Please select a mood")
        st.stop()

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

    # Main probability display
    prob_percentage = round(prob * 100, 2)

    if prob < 0.3:
        risk_level = "🟢 Low Risk"
        risk_class = "risk-low"
    elif prob < 0.6:
        risk_level = "🟡 Medium Risk"
        risk_class = "risk-medium"
    else:
        risk_level = "🔴 High Risk"
        risk_class = "risk-high"

    st.markdown(f"""
    <div class="result-header">
        <div class="probability-display">{prob_percentage}%</div>
        <div class="risk-badge {risk_class}">{risk_level}</div>
    </div>
    """, unsafe_allow_html=True)

    # Financial metrics
    ratio = price / income
    price_to_savings_ratio = (price / savings * 100) if savings > 0 else 100

    st.markdown(f"""
    <div class="metrics-container">
        <div class="metric-card">
            <div class="metric-value">₹{price:,.0f}</div>
            <div class="metric-label">Price</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{ratio * 100:.1f}%</div>
            <div class="metric-label">
                <div class="metric-label-container">
                    Income Ratio
                    <span class="tooltip">
                        <span class="info-icon">?</span>
                        <span class="tooltiptext">This shows what % of your monthly income this purchase costs. Example: If you earn ₹1,00,000 and item costs ₹30,000, ratio is 30%. Lower is better!</span>
                    </span>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="metrics-container">
        <div class="metric-card">
            <div class="metric-value">{price_to_savings_ratio:.1f}%</div>
            <div class="metric-label">
                <div class="metric-label-container">
                    Savings Impact
                    <span class="tooltip">
                        <span class="info-icon">?</span>
                        <span class="tooltiptext">Shows what % of your total savings this purchase would consume. Example: If you have ₹2,00,000 saved and item costs ₹50,000, impact is 25%. Lower is safer!</span>
                    </span>
                </div>
            </div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{research}/10</div>
            <div class="metric-label">Research Level</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Key insights section
    st.markdown('<div class="insights-section">', unsafe_allow_html=True)
    st.markdown('<div class="insights-title">📊 Key Analysis</div>', unsafe_allow_html=True)

    insights_displayed = False

    # Check all conditions and display insights
    if price > savings:
        st.markdown(
            '<div class="insight-item insight-error">⚠️ <strong>Savings Alert:</strong> Purchase price exceeds current savings</div>',
            unsafe_allow_html=True
        )
        insights_displayed = True

    if ratio > 0.5:
        st.markdown(
            '<div class="insight-item insight-error">⚠️ <strong>Income Warning:</strong> More than 50% of monthly income</div>',
            unsafe_allow_html=True
        )
        insights_displayed = True
    elif ratio > 0.3:
        st.markdown(
            '<div class="insight-item insight-warning">⚠️ <strong>Income Caution:</strong> 30-50% of monthly income</div>',
            unsafe_allow_html=True
        )
        insights_displayed = True
    else:
        st.markdown(
            '<div class="insight-item insight-success">✓ <strong>Income Ratio:</strong> Reasonable relative to income</div>',
            unsafe_allow_html=True
        )
        insights_displayed = True

    if impulsiveness > 7 and research < 4:
        st.markdown(
            '<div class="insight-item insight-warning">⚠️ <strong>Behavior Risk:</strong> High impulsiveness with limited research</div>',
            unsafe_allow_html=True
        )
        insights_displayed = True
    elif impulsiveness <= 4 and research >= 7:
        st.markdown(
            '<div class="insight-item insight-success">✓ <strong>Decision Quality:</strong> Low impulsiveness with thorough research</div>',
            unsafe_allow_html=True
        )
        insights_displayed = True

    if discount >= 50:
        st.markdown(
            '<div class="insight-item insight-warning">⚠️ <strong>Sales Pressure:</strong> Large discount may trigger impulsive buying</div>',
            unsafe_allow_html=True
        )
        insights_displayed = True

    if out_of_range:
        st.markdown(
            f'<div class="insight-item insight-warning">ℹ️ <strong>Model Reliability:</strong> Prediction based on {", ".join(out_of_range)} outside training range</div>',
            unsafe_allow_html=True
        )
        insights_displayed = True

    if not insights_displayed:
        st.markdown(
            '<div class="insight-item insight-success">✓ <strong>Overall:</strong> No major financial red flags detected</div>',
            unsafe_allow_html=True
        )

    st.markdown('</div>', unsafe_allow_html=True)

    # Recommendation section
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    if prob < 0.3:
        recommendation = "💡 This purchase looks safe! Your financial metrics and decision-making approach suggest low regret risk. Consider proceeding if it aligns with your priorities."
    elif prob < 0.6:
        recommendation = "💡 Proceed with caution. Take time to research more, compare alternatives, and ensure this aligns with your budget. Sleep on it if possible."
    else:
        recommendation = "💡 We recommend reconsidering. The regret probability is high. Revisit your decision, explore cheaper alternatives, or postpone until you're more certain."

    st.markdown(f'<div class="recommendation-box">{recommendation}</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

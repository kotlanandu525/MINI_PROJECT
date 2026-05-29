import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.model_logic import HeartStrokeModel
import os

# --- Page Configuration ---
st.set_page_config(
    page_title="Heart AI Dashboard",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background-color: #0f172a;
        color: #f8fafc;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    }
    
    /* Custom Card */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        border-color: #8b5cf6;
        transform: translateY(-2px);
    }
    
    h1, h2, h3 {
        color: #f8fafc !important;
    }
    
    .stButton>button {
        background: linear-gradient(90deg, #8b5cf6 0%, #d946ef 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 10px 24px;
        width: 100%;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        opacity: 0.9;
        box-shadow: 0 0 20px rgba(139, 92, 246, 0.4);
    }
    
    /* Result Styling */
    .result-high {
        color: #ef4444;
        font-weight: 800;
        font-size: 2rem;
    }
    
    .result-low {
        color: #10b981;
        font-weight: 800;
        font-size: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# --- Initialization ---
@st.cache_resource
def load_model():
    model = HeartStrokeModel(data_path="data/heart.csv")
    accuracy = model.load_and_train()
    return model, accuracy

try:
    model, accuracy = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# --- Sidebar Inputs ---
st.sidebar.header("📝 Patient Vitals")
st.sidebar.markdown("Enter patient data below to check stroke probability.")

with st.sidebar:
    age = st.slider("Age", 0, 100, 45)
    sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Male" if x == 1 else "Female")
    cp = st.selectbox("Chest Pain Type (0-3)", options=[0, 1, 2, 3])
    trestbps = st.number_input("Resting Blood Pressure", 80, 200, 120)
    chol = st.number_input("Serum Cholesterol (mg/dl)", 100, 600, 200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 (1=Yes, 0=No)", [0, 1])
    restecg = st.selectbox("Resting ECG (0-2)", [0, 1, 2])
    thalach = st.number_input("Max Heart Rate", 60, 220, 150)
    exang = st.selectbox("Exercise Induced Angina (1=Yes, 0=No)", [0, 1])
    oldpeak = st.slider("ST Depression", 0.0, 6.0, 1.0, 0.1)
    slope = st.selectbox("Slope (0-2)", [0, 1, 2])
    ca = st.selectbox("Major Vessels (0-4)", [0, 1, 2, 3, 4])
    thal = st.selectbox("Thalassemia (0-3)", [0, 1, 2, 3])

# --- Main Dashboard ---
col1, col2 = st.columns([2, 1])

with col1:
    st.title("💜 Heart AI Insight")
    st.markdown("### Advanced Stroke Risk Prediction & Data Analytics")
    
    # Hero/Result Section
    input_data = {
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol,
        'fbs': fbs, 'restecg': restecg, 'thalach': thalach, 'exang': exang,
        'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
    }
    
    prediction = model.predict(input_data)
    
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    res_col1, res_col2 = st.columns(2)
    with res_col1:
        st.markdown(f"#### Risk Level: <span class='result-{'high' if prediction['prediction'] == 1 else 'low'}'>{prediction['risk_level']}</span>", unsafe_allow_html=True)
        st.write(f"Model Confidence: **{prediction['probability']*100:.2f}%**")
    
    with res_col2:
        # Gauge chart for probability
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prediction['probability'] * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Risk Score", 'font': {'size': 18, 'color': 'white'}},
            gauge = {
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white"},
                'bar': {'color': "#8b5cf6"},
                'bgcolor': "rgba(0,0,0,0)",
                'borderwidth': 2,
                'bordercolor': "rgba(255,255,255,0.1)",
                'steps': [
                    {'range': [0, 30], 'color': 'rgba(16, 185, 129, 0.3)'},
                    {'range': [30, 70], 'color': 'rgba(245, 158, 11, 0.3)'},
                    {'range': [70, 100], 'color': 'rgba(239, 68, 68, 0.3)'}
                ],
            },
            number = {'font': {'color': 'white', 'size': 32}}
        ))
        fig.update_layout(height=200, margin=dict(l=20, r=20, t=50, b=0), paper_bgcolor='rgba(0,0,0,0)', font={'color': "white"})
        st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Comparisons Section
    st.markdown("---")
    st.markdown("### 📊 How You Compare")
    stats = model.get_dataset_stats()
    
    # Feature comparison chart
    features_to_compare = ['age', 'trestbps', 'chol', 'thalach']
    user_vals = [input_data[f] for f in features_to_compare]
    high_risk_avgs = [stats['averages']['high_risk'][f] for f in features_to_compare]
    low_risk_avgs = [stats['averages']['low_risk'][f] for f in features_to_compare]
    
    fig_compare = go.Figure()
    fig_compare.add_trace(go.Bar(name='User Input', x=features_to_compare, y=user_vals, marker_color='#8b5cf6'))
    fig_compare.add_trace(go.Bar(name='Avg High Risk', x=features_to_compare, y=high_risk_avgs, marker_color='#ef4444'))
    fig_compare.add_trace(go.Bar(name='Avg Low Risk', x=features_to_compare, y=low_risk_avgs, marker_color='#10b981'))
    
    fig_compare.update_layout(
        barmode='group',
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=30, b=20)
    )
    st.plotly_chart(fig_compare, use_container_width=True)

with col2:
    st.markdown("### 🔍 Model Intelligence")
    
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.markdown(f"**Training Accuracy**")
    st.markdown(f"<h2 style='margin:0;'>{accuracy*100:.1f}%</h2>", unsafe_allow_html=True)
    st.markdown("Random Forest Classifier")
    st.markdown('</div><br>', unsafe_allow_html=True)
    
    # Feature Importance
    st.write("#### Feature Importance")
    importance_df = model.get_feature_importance().head(10)
    fig_imp = px.bar(
        importance_df, 
        y='Feature', 
        x='Importance', 
        orientation='h',
        template='plotly_dark',
        color='Importance',
        color_continuous_scale='Purples'
    )
    fig_imp.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        coloraxis_showscale=False,
        margin=dict(l=0, r=0, t=0, b=0),
        height=400
    )
    st.plotly_chart(fig_imp, use_container_width=True)
    
    # Dataset proportions
    st.write("#### Dataset Context")
    prop_data = pd.DataFrame({
        'Status': ['High Risk', 'Low Risk'],
        'Count': [stats['positive_cases'], stats['negative_cases']]
    })
    fig_pie = px.pie(prop_data, values='Count', names='Status', hole=0.4, color_discrete_sequence=['#ef4444', '#10b981'])
    fig_pie.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=0, b=0),
        height=250,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_pie, use_container_width=True)

# --- Footer ---
st.markdown("---")
st.markdown("<div style='text-align: center; color: #64748b;'>Built with 💜 for clinical AI research • Dataset: Heart Disease UCI</div>", unsafe_allow_html=True)

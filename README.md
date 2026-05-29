<div align="center">
  <h1>🧠 Heart Stroke Prediction AIML Project</h1>
  <p><strong>A professional machine learning workspace for heart stroke risk analysis and prediction.</strong></p>

  <!-- Badges -->
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" />
</div>

<br />

## 🌟 Project Overview
This project is a dedicated **AI/ML application** focused on clinical data analysis and stroke risk prediction. It departs from traditional full-stack architectures to prioritize data science, model evaluation, and research. Using a `RandomForestClassifier`, the system analyzes 13 critical physiological features to estimate stroke probability with high precision.

---

## 📁 Project Architecture
Organized for data science research and production-ready inference:

```text
AIML_PROJECT/
├── app.py                # Premium Streamlit Interface (UI)
├── src/
│   └── model_logic.py    # Core ML Pipeline (Training, Scaling, Inference)
├── data/
│   └── heart.csv         # Clinical Dataset
├── notebooks/
│   └── EDA_and_Training.ipynb  # Exploratory Data Analysis & Research
├── requirements.txt      # Unified environment dependencies
└── README.md             # Project roadmap
```

---

## 🧠 Machine Learning Pipeline

### 1. Data Processing
- **Standardization**: All numerical clinical features are scaled using `StandardScaler` to ensure the model isn't biased towards larger magnitude units.
- **Validation**: Strict train-test splitting (80/20) with random state consistency for reproducible results.

### 2. Model: Random Forest Classifier
- **Architecture**: Ensemble of 200 Decision Trees.
- **Metrics**: High accuracy coupled with real-time probability estimates.
- **Feature Importance**: Dynamic weighting of patient features (e.g., `ca`, `cp`, `thalach`) to explain model decisions.

### 3. Research Workspace (`notebooks/`)
The included Jupyter Notebook provides a deep dive into:
- Correlation matrices and heatmaps.
- Confusion Matrix for performance validation.
- Visual breakdown of feature distributions between high and low-risk groups.

---

## ✨ Interface Features
The **Streamlit Dashboard** (`app.py`) provides a premium glassmorphism interface:
- **Interactive Vitals**: Live input sidebar for any patient profile.
- **Risk Gauge**: Real-time probability visualization with a glass-styled dial.
- **Comparative Analytics**: Multi-bar charts comparing patient input against dataset averages for both risk groups.
- **Model Stats**: Instant look at training accuracy and global feature importance.

---

## 🚀 Installation & Usage

### 1. Setup Environment
```bash
# Install required AIML libraries
pip install -r requirements.txt
```

### 2. Run Research Notebooks
Open `notebooks/EDA_and_Training.ipynb` in VS Code or Jupyter Lab to see the analytical research.

### 3. Start Inference Dashboard
```bash
# Launch the premium UI
streamlit run app.py
```

---
<div align="center">
  <i>Developed for proactive health monitoring and AIML clinical research.</i>
</div>

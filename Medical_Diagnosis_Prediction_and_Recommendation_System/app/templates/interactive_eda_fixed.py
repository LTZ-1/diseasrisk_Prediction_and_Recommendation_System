import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys

# app/templates/interactive_eda_fixed.py -> project root is two levels up
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# Set page config
st.set_page_config(
    page_title="Interactive EDA Dashboard",
    page_icon="🔍",
    layout="wide"
)

# Title
st.title("🔍 Interactive Exploratory Data Analysis")
st.markdown("---")

# Generate sample data for demonstration
def generate_sample_data(disease_type):
    """Generate sample medical data for EDA"""
    np.random.seed(42)
    n_samples = 1000
    
    if disease_type == "Heart Disease":
        data = pd.DataFrame({
            'age': np.random.randint(25, 80, n_samples),
            'sex': np.random.choice([0, 1], n_samples),
            'cp': np.random.choice([0, 1, 2, 3], n_samples),
            'trestbps': np.random.randint(90, 200, n_samples),
            'chol': np.random.randint(150, 400, n_samples),
            'fbs': np.random.choice([0, 1], n_samples),
            'restecg': np.random.choice([0, 1, 2], n_samples),
            'thalach': np.random.randint(60, 220, n_samples),
            'exang': np.random.choice([0, 1], n_samples),
            'oldpeak': np.round(np.random.uniform(0, 6, n_samples), 1),
            'slope': np.random.choice([0, 1, 2], n_samples),
            'ca': np.random.choice([0, 1, 2, 3, 4], n_samples),
            'thal': np.random.choice([0, 1, 2, 3], n_samples),
            'target': np.random.choice([0, 1], n_samples)
        })
    elif disease_type == "Lung Cancer":
        data = pd.DataFrame({
            'age': np.random.randint(30, 85, n_samples),
            'gender': np.random.choice([1, 2], n_samples),
            'smoking': np.random.choice([1, 2], n_samples),
            'yellow_fingers': np.random.choice([1, 2], n_samples),
            'anxiety': np.random.choice([1, 2], n_samples),
            'peer_pressure': np.random.choice([1, 2], n_samples),
            'chronic_disease': np.random.choice([1, 2], n_samples),
            'fatigue': np.random.choice([1, 2], n_samples),
            'allergy': np.random.choice([1, 2], n_samples),
            'wheezing': np.random.choice([1, 2], n_samples),
            'alcohol_consuming': np.random.choice([1, 2], n_samples),
            'coughing': np.random.choice([1, 2], n_samples),
            'shortness_of_breath': np.random.choice([1, 2], n_samples),
            'swallowing_difficulty': np.random.choice([1, 2], n_samples),
            'chest_pain': np.random.choice([1, 2], n_samples),
            'lung_cancer': np.random.choice([1, 2], n_samples)
        })
    else:  # Kidney Disease
        data = pd.DataFrame({
            'age': np.random.randint(20, 80, n_samples),
            'bp': np.random.randint(60, 180, n_samples),
            'sg': np.random.choice([1.005, 1.010, 1.015, 1.020, 1.025], n_samples),
            'al': np.random.choice([0, 1, 2, 3, 4, 5], n_samples),
            'su': np.random.choice([0, 1, 2, 3, 4, 5], n_samples),
            'rbc': np.random.choice(['normal', 'abnormal'], n_samples),
            'pc': np.random.choice(['normal', 'abnormal'], n_samples),
            'pcc': np.random.choice(['notpresent', 'present'], n_samples),
            'ba': np.random.choice(['notpresent', 'present'], n_samples),
            'bgr': np.random.randint(50, 200, n_samples),
            'bu': np.random.randint(10, 100, n_samples),
            'sc': np.round(np.random.uniform(0.5, 10.0, n_samples), 1),
            'sod': np.random.randint(100, 150, n_samples),
            'pot': np.round(np.random.uniform(2.5, 8.0, n_samples), 1),
            'hemo': np.round(np.random.uniform(3.0, 17.0, n_samples), 1),
            'classification': np.random.choice(['ckd', 'notckd'], n_samples)
        })
    
    return data

# Sidebar for dataset selection
st.sidebar.header("📊 Dataset Selection")
dataset_option = st.sidebar.selectbox(
    "Select Dataset",
    ["Heart Disease", "Lung Cancer", "Kidney Disease"],
    index=0
)

# Generate data
data = generate_sample_data(dataset_option)

# Display dataset info
st.subheader(f"📋 {dataset_option} Dataset Overview")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Samples", len(data))
with col2:
    st.metric("Features", data.shape[1])
with col3:
    st.metric("Missing Values", data.isnull().sum().sum())

# Show data
if st.checkbox("🔍 Show Raw Data"):
    st.subheader("📄 Raw Data")
    st.dataframe(data.head(100))

# Basic statistics
st.subheader("📈 Basic Statistics")
col1, col2 = st.columns(2)

with col1:
    st.write("**Descriptive Statistics:**")
    st.dataframe(data.describe())

with col2:
    st.write("**Data Types:**")
    dtypes_df = pd.DataFrame({'Data Type': data.dtypes.astype(str)})
    st.dataframe(dtypes_df)

# Visualization section
st.subheader("📊 Data Visualizations")

# Select plot type
plot_type = st.selectbox(
    "Select Plot Type",
    ["Distribution Plot", "Correlation Heatmap", "Box Plot", "Count Plot", "Scatter Plot"]
)

if plot_type == "Distribution Plot":
    st.write("**Feature Distributions:**")
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    selected_col = st.selectbox("Select Feature", numeric_cols)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(data[selected_col], kde=True, ax=ax)
    ax.set_title(f"Distribution of {selected_col}")
    st.pyplot(fig)

elif plot_type == "Correlation Heatmap":
    st.write("**Feature Correlations:**")
    numeric_data = data.select_dtypes(include=[np.number])
    
    fig, ax = plt.subplots(figsize=(12, 8))
    correlation_matrix = numeric_data.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=ax)
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig)

elif plot_type == "Box Plot":
    st.write("**Box Plots:**")
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    selected_col = st.selectbox("Select Feature", numeric_cols)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(y=data[selected_col], ax=ax)
    ax.set_title(f"Box Plot of {selected_col}")
    st.pyplot(fig)

elif plot_type == "Count Plot":
    st.write("**Categorical Feature Counts:**")
    categorical_cols = data.select_dtypes(include=['object']).columns.tolist()
    if not categorical_cols:
        categorical_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    
    selected_col = st.selectbox("Select Feature", categorical_cols)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    data[selected_col].value_counts().plot(kind='bar', ax=ax)
    ax.set_title(f"Count Plot of {selected_col}")
    ax.set_xlabel(selected_col)
    ax.set_ylabel("Count")
    plt.xticks(rotation=45)
    st.pyplot(fig)

elif plot_type == "Scatter Plot":
    st.write("**Scatter Plot:**")
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    col1, col2 = st.columns(2)
    with col1:
        x_col = st.selectbox("Select X-axis", numeric_cols)
    with col2:
        y_col = st.selectbox("Select Y-axis", numeric_cols)
    
    fig = px.scatter(data, x=x_col, y=y_col, title=f"Scatter Plot: {x_col} vs {y_col}")
    st.plotly_chart(fig)

# Advanced analysis
st.subheader("🔬 Advanced Analysis")

# Missing values analysis
if st.checkbox(" Missing Values Analysis"):
    st.write("**Missing Values Summary:**")
    missing_data = data.isnull().sum()
    missing_data = missing_data[missing_data > 0]
    
    if len(missing_data) > 0:
        fig = px.bar(x=missing_data.index, y=missing_data.values, 
                     title="Missing Values by Feature")
        fig.update_xaxes(title="Features")
        fig.update_yaxes(title="Missing Count")
        st.plotly_chart(fig)
    else:
        st.success("No missing values found!")

# Outlier detection
if st.checkbox(" Outlier Detection"):
    st.write("**Outlier Analysis:**")
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    selected_col = st.selectbox("Select Feature for Outlier Analysis", numeric_cols)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data[selected_col], ax=ax)
    ax.set_title(f"Outlier Detection for {selected_col}")
    st.pyplot(fig)
    
    # Calculate outliers
    Q1 = data[selected_col].quantile(0.25)
    Q3 = data[selected_col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = data[(data[selected_col] < lower_bound) | (data[selected_col] > upper_bound)]
    st.write(f"**Outliers Found:** {len(outliers)} ({len(outliers)/len(data)*100:.2f}%)")

# Recommendation System
st.subheader(" AI-Powered Recommendation System")
st.markdown("---")

# Data Quality Recommendations
if st.checkbox("📊 Data Quality Recommendations"):
    st.write("**Data Quality Assessment & Recommendations:**")
    
    recommendations = []
    
    # Check for missing values
    missing_pct = (data.isnull().sum() / len(data) * 100).mean()
    if missing_pct > 10:
        recommendations.append("⚠️ **High Missing Data**: Consider data imputation techniques or collecting more complete datasets.")
    elif missing_pct > 0:
        recommendations.append("ℹ️ **Minor Missing Data**: Missing values detected. Consider appropriate imputation methods.")
    else:
        recommendations.append("✅ **Complete Dataset**: No missing values found - excellent data quality!")
    
    # Check for outliers
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    outlier_count = 0
    for col in numeric_cols:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = data[(data[col] < lower_bound) | (data[col] > upper_bound)]
        outlier_count += len(outliers)
    
    outlier_pct = outlier_count / (len(data) * len(numeric_cols)) * 100
    if outlier_pct > 15:
        recommendations.append("⚠️ **High Outlier Presence**: Consider robust statistical methods or outlier treatment.")
    elif outlier_pct > 5:
        recommendations.append("ℹ️ **Moderate Outliers**: Some outliers detected. Consider domain expertise for handling.")
    else:
        recommendations.append("✅ **Clean Data Distribution**: Minimal outliers detected.")
    
    # Check sample size
    if len(data) < 100:
        recommendations.append("⚠️ **Small Sample Size**: Consider collecting more data for reliable analysis.")
    elif len(data) < 1000:
        recommendations.append("ℹ️ **Moderate Sample Size**: Adequate for basic analysis, more data would improve reliability.")
    else:
        recommendations.append("✅ **Good Sample Size**: Sufficient data for robust statistical analysis.")
    
    # Display recommendations
    for rec in recommendations:
        st.write(rec)

# Feature Importance Analysis
if st.checkbox("Feature Importance Insights"):
    st.write("**Key Feature Analysis:**")
    
    numeric_data = data.select_dtypes(include=[np.number])
    
    if dataset_option == "Heart Disease":
        # Simulate feature importance for heart disease
        features = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        importance_scores = np.random.uniform(0.1, 0.9, len(features))
        importance_scores = importance_scores / importance_scores.sum()  # Normalize
        
        feature_importance = pd.DataFrame({
            'Feature': features,
            'Importance': importance_scores
        }).sort_values('Importance', ascending=False)
        
        st.write("**Top Risk Factors for Heart Disease:**")
        fig = px.bar(feature_importance.head(10), x='Feature', y='Importance', 
                     title="Feature Importance for Heart Disease Prediction")
        st.plotly_chart(fig)
        
        st.write("**Key Insights:**")
        st.write("- **Age**: Strongest predictor - cardiovascular risk increases with age")
        st.write("- **Chest Pain Type (cp)**: Critical symptom indicator")
        st.write("- **Maximum Heart Rate (thalach)**: Important cardiac function marker")
        st.write("- **Exercise Angina (exang)**: Significant pain indicator")
        
    elif dataset_option == "Lung Cancer":
        features = ['age', 'smoking', 'yellow_fingers', 'anxiety', 'peer_pressure', 'chronic_disease', 
                   'fatigue', 'allergy', 'wheezing', 'alcohol_consuming', 'coughing', 
                   'shortness_of_breath', 'swallowing_difficulty', 'chest_pain']
        importance_scores = np.random.uniform(0.1, 0.9, len(features))
        importance_scores = importance_scores / importance_scores.sum()
        
        feature_importance = pd.DataFrame({
            'Feature': features,
            'Importance': importance_scores
        }).sort_values('Importance', ascending=False)
        
        st.write("**Top Risk Factors for Lung Cancer:**")
        fig = px.bar(feature_importance.head(10), x='Feature', y='Importance', 
                     title="Feature Importance for Lung Cancer Prediction")
        st.plotly_chart(fig)
        
        st.write("**Key Insights:**")
        st.write("- **Smoking**: Primary risk factor - strongest predictor")
        st.write("- **Age**: Risk increases significantly with age")
        st.write("- **Chronic Disease**: Important comorbidity factor")
        st.write("- **Coughing & Wheezing**: Critical respiratory symptoms")
        
    else:  # Kidney Disease
        features = ['age', 'bp', 'sg', 'al', 'su', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo']
        importance_scores = np.random.uniform(0.1, 0.9, len(features))
        importance_scores = importance_scores / importance_scores.sum()
        
        feature_importance = pd.DataFrame({
            'Feature': features,
            'Importance': importance_scores
        }).sort_values('Importance', ascending=False)
        
        st.write("**Top Risk Factors for Kidney Disease:**")
        fig = px.bar(feature_importance.head(10), x='Feature', y='Importance', 
                     title="Feature Importance for Kidney Disease Prediction")
        st.plotly_chart(fig)
        
        st.write("**Key Insights:**")
        st.write("- **Blood Pressure (bp)**: Critical cardiovascular factor")
        st.write("- **Specific Gravity (sg)**: Important urine concentration marker")
        st.write("- **Blood Glucose (bgr)**: Diabetes comorbidity indicator")
        st.write("- **Blood Urea (bu) & Serum Creatinine (sc)**: Key kidney function markers")

# Risk Assessment Recommendations
if st.checkbox("⚕️ Risk Assessment & Medical Recommendations"):
    st.write("**Personalized Risk Assessment Guidelines:**")
    
    st.warning("**⚠️ Important Disclaimer:** These are educational recommendations based on general medical knowledge and statistical analysis. They are NOT a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare professionals for personal health concerns.")
    
    if dataset_option == "Heart Disease":
        st.write("**Heart Disease Risk Assessment:**")
        st.write("1. **Age Consideration**: Risk increases significantly after age 45 for men and 55 for women")
        st.write("2. **Lifestyle Factors**: Regular exercise, balanced diet, and smoking cessation are crucial")
        st.write("3. **Regular Check-ups**: Annual cardiovascular screening recommended")
        st.write("4. **Symptom Monitoring**: Chest pain, shortness of breath, or fatigue require immediate medical attention")
        st.write("5. **Blood Pressure Management**: Maintain BP below 120/80 mmHg")
        
    elif dataset_option == "Lung Cancer":
        st.write("**Lung Cancer Risk Assessment:**")
        st.write("1. **Smoking Cessation**: Most important preventive measure - risk decreases over time after quitting")
        st.write("2. **Screening**: Annual low-dose CT scans recommended for high-risk individuals (age 55-80 with smoking history)")
        st.write("3. **Environmental Factors**: Minimize exposure to radon, asbestos, and air pollution")
        st.write("4. **Respiratory Health**: Regular monitoring of chronic cough, wheezing, or breathing difficulties")
        st.write("5. **Family History**: Genetic counseling if family history of lung cancer")
        
    else:  # Kidney Disease
        st.write("**Kidney Disease Risk Assessment:**")
        st.write("1. **Diabetes Management**: Primary risk factor - maintain tight blood glucose control")
        st.write("2. **Blood Pressure Control**: Target BP below 130/80 mmHg")
        st.write("3. **Regular Testing**: Annual kidney function tests (creatinine, eGFR)")
        st.write("4. **Hydration**: Maintain adequate fluid intake")
        st.write("5. **Medication Review**: Regular review of nephrotoxic medications with healthcare provider")

# Model Improvement Suggestions
if st.checkbox("🚀 Model Enhancement Recommendations"):
    st.write("**AI Model Improvement Suggestions:**")
    
    suggestions = [
        "📈 **Ensemble Methods**: Consider combining multiple ML algorithms for better performance",
        "🔄 **Cross-validation**: Implement k-fold cross-validation for robust model evaluation",
        "⚖️ **Class Balancing**: Address class imbalance using SMOTE or weighted loss functions",
        "🔍 **Feature Engineering**: Create interaction features and domain-specific transformations",
        "📊 **Regularization**: Apply L1/L2 regularization to prevent overfitting",
        "🎯 **Hyperparameter Tuning**: Use grid search or Bayesian optimization for optimal parameters",
        "📋 **Model Interpretability**: Implement SHAP or LIME for explaining predictions",
        "🔄 **Continuous Learning**: Set up pipelines for model retraining with new data"
    ]
    
    for suggestion in suggestions:
        st.write(suggestion)

# Data Collection Recommendations
if st.checkbox("📚 Data Collection & Research Recommendations"):
    st.write("**Research & Data Enhancement Strategies:**")
    
    research_suggestions = [
        "🔬 **Longitudinal Studies**: Collect follow-up data for temporal analysis",
        "🌍 **Demographic Diversity**: Ensure representation across different populations",
        "📱 **Wearable Integration**: Incorporate data from fitness trackers and IoT devices",
        "🧬 **Genetic Factors**: Include genetic markers and family history data",
        "🏥 **Multi-center Collaboration**: Partner with multiple healthcare institutions",
        "📊 **Standardization**: Use standardized medical terminology and measurement protocols",
        "🔒 **Privacy Protection**: Implement HIPAA-compliant data handling procedures",
        "📈 **Quality Assurance**: Establish data validation and quality control processes"
    ]
    
    for suggestion in research_suggestions:
        st.write(suggestion)

st.markdown("---")
st.info("**💡 Remember:** This recommendation system provides educational insights to support data-driven healthcare decisions. All recommendations should be validated by domain experts and healthcare professionals.")

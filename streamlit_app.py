"""
Streamlit Web App for Breast Cancer Analysis
Interactive web interface for breast cancer classification and visualization
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Breast Cancer Analysis",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #e91e63;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #673ab7;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and cache the breast cancer dataset"""
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target
    df['diagnosis'] = df['target'].map({0: 'malignant', 1: 'benign'})
    return df, cancer.feature_names

@st.cache_resource
def train_models(X_train, y_train):
    """Train and cache machine learning models"""
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='rbf', random_state=42, probability=True),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
    }
    
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
    
    return trained_models

def main():
    # Load data
    df, feature_names = load_data()
    
    # Main header
    st.markdown('<h1 class="main-header">🎗️ Breast Cancer Analysis Dashboard</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.markdown('<h2 class="sub-header">Navigation</h2>', unsafe_allow_html=True)
    page = st.sidebar.selectbox("Choose a page:", [
        "Dataset Overview", 
        "Exploratory Analysis", 
        "Model Training & Evaluation",
        "Prediction Tool",
        "Interactive Visualizations"
    ])
    
    # Dataset Overview Page
    if page == "Dataset Overview":
        st.markdown('<h2 class="sub-header">Dataset Overview</h2>', unsafe_allow_html=True)
        
        # Basic statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Samples", len(df))
        with col2:
            st.metric("Features", len(feature_names))
        with col3:
            benign_count = len(df[df['diagnosis'] == 'benign'])
            st.metric("Benign Cases", benign_count)
        with col4:
            malignant_count = len(df[df['diagnosis'] == 'malignant'])
            st.metric("Malignant Cases", malignant_count)
        
        # Data preview
        st.subheader("Data Preview")
        st.dataframe(df.head(10))
        
        # Feature information
        st.subheader("Feature Information")
        st.write(f"The dataset contains {len(feature_names)} features computed from a digitized image of a fine needle aspirate (FNA) of a breast mass.")
        
        with st.expander("View All Features"):
            st.write(feature_names.tolist())
        
        # Target distribution
        st.subheader("Target Distribution")
        fig, ax = plt.subplots(figsize=(8, 6))
        df['diagnosis'].value_counts().plot(kind='bar', color=['green', 'red'], ax=ax)
        ax.set_title('Distribution of Diagnosis')
        ax.set_xlabel('Diagnosis')
        ax.set_ylabel('Count')
        ax.tick_params(axis='x', rotation=0)
        st.pyplot(fig)
        
        # Basic statistics
        st.subheader("Statistical Summary")
        st.dataframe(df.describe())
    
    # Exploratory Analysis Page
    elif page == "Exploratory Analysis":
        st.markdown('<h2 class="sub-header">Exploratory Data Analysis</h2>', unsafe_allow_html=True)
        
        # Feature selection for visualization
        st.subheader("Feature Correlation Analysis")
        
        # Correlation heatmap
        fig, ax = plt.subplots(figsize=(15, 10))
        correlation_matrix = df.drop(['target', 'diagnosis'], axis=1).corr()
        sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', center=0, ax=ax)
        ax.set_title('Feature Correlation Matrix')
        st.pyplot(fig)
        
        # Feature distributions
        st.subheader("Feature Distributions by Diagnosis")
        
        selected_features = st.multiselect(
            "Select features to visualize:",
            feature_names.tolist(),
            default=['mean radius', 'mean texture', 'mean perimeter', 'mean area']
        )
        
        if selected_features:
            n_features = len(selected_features)
            n_cols = 2
            n_rows = (n_features + n_cols - 1) // n_cols
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
            if n_features == 1:
                axes = [axes]
            elif n_rows == 1:
                axes = axes.reshape(1, -1)
            
            for i, feature in enumerate(selected_features):
                row, col = i // n_cols, i % n_cols
                if n_rows == 1:
                    ax = axes[col]
                else:
                    ax = axes[row, col]
                
                sns.histplot(data=df, x=feature, hue='diagnosis', kde=True, ax=ax)
                ax.set_title(f'{feature} Distribution')
            
            # Hide empty subplots
            for i in range(n_features, n_rows * n_cols):
                row, col = i // n_cols, i % n_cols
                if n_rows == 1:
                    if col < len(axes):
                        axes[col].set_visible(False)
                else:
                    axes[row, col].set_visible(False)
            
            plt.tight_layout()
            st.pyplot(fig)
        
        # Pair plots
        st.subheader("Pair Plot Analysis")
        pair_features = st.multiselect(
            "Select features for pair plot (max 4):",
            feature_names.tolist(),
            default=['mean radius', 'mean texture', 'mean perimeter', 'mean area']
        )
        
        if len(pair_features) > 0 and len(pair_features) <= 4:
            fig = px.scatter_matrix(
                df, 
                dimensions=pair_features,
                color='diagnosis',
                color_discrete_map={'benign': 'green', 'malignant': 'red'}
            )
            fig.update_layout(height=800)
            st.plotly_chart(fig, use_container_width=True)
    
    # Model Training & Evaluation Page
    elif page == "Model Training & Evaluation":
        st.markdown('<h2 class="sub-header">Model Training & Evaluation</h2>', unsafe_allow_html=True)
        
        # Data preparation
        X = df.drop(['target', 'diagnosis'], axis=1)
        y = df['target']
        
        # Feature selection
        st.subheader("Feature Selection")
        n_features = st.slider("Number of features to select:", 5, 30, 10)
        
        from sklearn.feature_selection import SelectKBest, f_classif
        selector = SelectKBest(score_func=f_classif, k=n_features)
        X_selected = selector.fit_transform(X, y)
        selected_feature_names = X.columns[selector.get_support()]
        
        st.write(f"Selected {len(selected_feature_names)} best features:")
        st.write(selected_feature_names.tolist())
        
        # Split and scale data
        X_train, X_test, y_train, y_test = train_test_split(
            pd.DataFrame(X_selected, columns=selected_feature_names), 
            y, test_size=0.2, random_state=42, stratify=y
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train models
        st.subheader("Model Training")
        models = train_models(X_train_scaled, y_train)
        
        # Model evaluation
        st.subheader("Model Performance")
        
        results = {}
        for name, model in models.items():
            y_pred = model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            results[name] = {'accuracy': accuracy, 'predictions': y_pred}
        
        # Display results
        results_df = pd.DataFrame({
            'Model': list(results.keys()),
            'Accuracy': [results[model]['accuracy'] for model in results.keys()]
        })
        
        st.dataframe(results_df)
        
        # Visualization of results
        fig, ax = plt.subplots(figsize=(10, 6))
        results_df.plot(x='Model', y='Accuracy', kind='bar', ax=ax, color='skyblue')
        ax.set_title('Model Accuracy Comparison')
        ax.set_ylabel('Accuracy')
        ax.tick_params(axis='x', rotation=45)
        ax.set_ylim(0, 1)
        st.pyplot(fig)
        
        # Confusion matrices
        st.subheader("Confusion Matrices")
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Confusion Matrices', fontsize=16)
        
        for i, (name, result) in enumerate(results.items()):
            cm = confusion_matrix(y_test, result['predictions'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
            axes[i].set_title(f'{name}')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Feature importance for Random Forest
        if 'Random Forest' in models:
            st.subheader("Feature Importance (Random Forest)")
            rf_model = models['Random Forest']
            feature_importance = pd.DataFrame({
                'feature': selected_feature_names,
                'importance': rf_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.barplot(data=feature_importance.head(10), x='importance', y='feature', ax=ax)
            ax.set_title('Top 10 Feature Importance')
            st.pyplot(fig)
            
            with st.expander("View All Feature Importances"):
                st.dataframe(feature_importance)
    
    # Prediction Tool Page
    elif page == "Prediction Tool":
        st.markdown('<h2 class="sub-header">Breast Cancer Prediction Tool</h2>', unsafe_allow_html=True)
        
        st.write("Enter the values for the following features to predict breast cancer diagnosis:")
        
        # Load and train model
        X = df.drop(['target', 'diagnosis'], axis=1)
        y = df['target']
        
        # Use top 10 features
        from sklearn.feature_selection import SelectKBest, f_classif
        selector = SelectKBest(score_func=f_classif, k=10)
        X_selected = selector.fit_transform(X, y)
        selected_feature_names = X.columns[selector.get_support()]
        
        X_train, X_test, y_train, y_test = train_test_split(
            pd.DataFrame(X_selected, columns=selected_feature_names), 
            y, test_size=0.2, random_state=42, stratify=y
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X_train_scaled, y_train)
        
        # Input fields
        st.subheader("Input Feature Values")
        
        input_data = {}
        for feature in selected_feature_names:
            min_val = float(df[feature].min())
            max_val = float(df[feature].max())
            mean_val = float(df[feature].mean())
            
            input_data[feature] = st.number_input(
                feature,
                min_value=min_val,
                max_value=max_val,
                value=mean_val,
                step=0.01
            )
        
        # Prediction
        if st.button("Predict Diagnosis"):
            # Prepare input data
            input_df = pd.DataFrame([input_data])
            input_scaled = scaler.transform(input_df)
            
            # Make prediction
            prediction = rf_model.predict(input_scaled)[0]
            probability = rf_model.predict_proba(input_scaled)[0]
            
            # Display results
            st.subheader("Prediction Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == 1:
                    st.success(f"**Predicted Diagnosis: Benign**")
                else:
                    st.error(f"**Predicted Diagnosis: Malignant**")
            
            with col2:
                st.metric("Confidence", f"{max(probability):.2%}")
            
            # Probability breakdown
            st.subheader("Probability Breakdown")
            prob_df = pd.DataFrame({
                'Diagnosis': ['Benign', 'Malignant'],
                'Probability': [probability[1], probability[0]]
            })
            
            fig = px.bar(prob_df, x='Diagnosis', y='Probability', 
                        color='Diagnosis',
                        color_discrete_map={'Benign': 'green', 'Malignant': 'red'})
            fig.update_layout(yaxis_range=[0, 1])
            st.plotly_chart(fig, use_container_width=True)
    
    # Interactive Visualizations Page
    elif page == "Interactive Visualizations":
        st.markdown('<h2 class="sub-header">Interactive Visualizations</h2>', unsafe_allow_html=True)
        
        # 3D Scatter Plot
        st.subheader("3D Feature Visualization")
        
        features_3d = st.multiselect(
            "Select 3 features for 3D visualization:",
            feature_names.tolist(),
            default=['mean radius', 'mean texture', 'mean perimeter']
        )
        
        if len(features_3d) == 3:
            fig = px.scatter_3d(
                df, 
                x=features_3d[0], 
                y=features_3d[1], 
                z=features_3d[2],
                color='diagnosis',
                color_discrete_map={'benign': 'green', 'malignant': 'red'},
                title=f'3D Visualization: {features_3d[0]} vs {features_3d[1]} vs {features_3d[2]}'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Interactive scatter plot
        st.subheader("Interactive Feature Comparison")
        
        x_feature = st.selectbox("Select X-axis feature:", feature_names.tolist())
        y_feature = st.selectbox("Select Y-axis feature:", feature_names.tolist())
        
        fig = px.scatter(
            df, 
            x=x_feature, 
            y=y_feature,
            color='diagnosis',
            color_discrete_map={'benign': 'green', 'malignant': 'red'},
            title=f'{x_feature} vs {y_feature}',
            hover_data=['diagnosis']
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Distribution plots
        st.subheader("Interactive Distribution Analysis")
        
        dist_feature = st.selectbox("Select feature for distribution analysis:", 
                                   feature_names.tolist())
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Histogram', 'Box Plot'),
            specs=[[{"type": "histogram"}, {"type": "box"}]]
        )
        
        # Histogram
        fig.add_trace(
            go.Histogram(
                x=df[dist_feature],
                nbinsx=30,
                name='Distribution',
                marker_color='skyblue'
            ),
            row=1, col=1
        )
        
        # Box plot
        fig.add_trace(
            go.Box(
                x=df['diagnosis'],
                y=df[dist_feature],
                name='Box Plot',
                marker_color='lightgreen'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title_text=f'Distribution Analysis of {dist_feature}',
            showlegend=False,
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()

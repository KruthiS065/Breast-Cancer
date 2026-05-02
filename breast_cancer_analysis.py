"""
Breast Cancer Analysis Project
Comprehensive analysis of breast cancer dataset with ML models and visualization
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.feature_selection import SelectKBest, f_classif
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class BreastCancerAnalyzer:
    def __init__(self):
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.feature_importance = None
        
    def load_data(self):
        """Load and prepare the breast cancer dataset"""
        print("Loading breast cancer dataset...")
        cancer = load_breast_cancer()
        
        # Create DataFrame
        self.data = pd.DataFrame(cancer.data, columns=cancer.feature_names)
        self.data['target'] = cancer.target
        
        # Add target names
        self.data['diagnosis'] = self.data['target'].map({
            0: 'malignant', 1: 'benign'
        })
        
        print(f"Dataset shape: {self.data.shape}")
        print(f"Features: {len(cancer.feature_names)}")
        print(f"Target distribution:")
        print(self.data['diagnosis'].value_counts())
        
        return self.data
    
    def explore_data(self):
        """Perform exploratory data analysis"""
        print("\n=== Exploratory Data Analysis ===")
        
        # Basic statistics
        print("\nBasic Statistics:")
        print(self.data.describe())
        
        # Missing values
        print(f"\nMissing values: {self.data.isnull().sum().sum()}")
        
        # Correlation matrix
        plt.figure(figsize=(15, 10))
        correlation_matrix = self.data.drop(['target', 'diagnosis'], axis=1).corr()
        sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', center=0)
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Distribution of target
        plt.figure(figsize=(8, 6))
        self.data['diagnosis'].value_counts().plot(kind='bar', color=['red', 'green'])
        plt.title('Distribution of Diagnosis')
        plt.xlabel('Diagnosis')
        plt.ylabel('Count')
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig('diagnosis_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Feature distributions by diagnosis
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Key Feature Distributions by Diagnosis', fontsize=16)
        
        key_features = ['mean radius', 'mean texture', 'mean perimeter', 
                       'mean area', 'mean smoothness', 'mean concavity']
        
        for i, feature in enumerate(key_features):
            row, col = i // 3, i % 3
            sns.histplot(data=self.data, x=feature, hue='diagnosis', 
                        kde=True, ax=axes[row, col])
            axes[row, col].set_title(feature)
        
        plt.tight_layout()
        plt.savefig('feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def preprocess_data(self):
        """Preprocess the data for modeling"""
        print("\n=== Data Preprocessing ===")
        
        # Separate features and target
        X = self.data.drop(['target', 'diagnosis'], axis=1)
        y = self.data['target']
        
        # Feature selection
        selector = SelectKBest(score_func=f_classif, k=10)
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()]
        
        print(f"Selected {len(selected_features)} best features:")
        for feature in selected_features:
            print(f"- {feature}")
        
        # Create DataFrame with selected features
        X_selected_df = pd.DataFrame(X_selected, columns=selected_features)
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_selected_df, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale the features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"Training set shape: {self.X_train.shape}")
        print(f"Test set shape: {self.X_test.shape}")
        
        return selected_features
    
    def train_models(self):
        """Train multiple machine learning models"""
        print("\n=== Model Training ===")
        
        # Initialize models
        self.models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(kernel='rbf', random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
        }
        
        # Train and evaluate each model
        results = {}
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Train the model
            model.fit(self.X_train_scaled, self.y_train)
            
            # Make predictions
            y_pred = model.predict(self.X_test_scaled)
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, cv=5)
            
            results[name] = {
                'accuracy': accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred
            }
            
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Cross-validation score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Store feature importance for Random Forest
        if 'Random Forest' in self.models:
            rf_model = self.models['Random Forest']
            feature_importance = pd.DataFrame({
                'feature': self.X_train.columns,
                'importance': rf_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            self.feature_importance = feature_importance
            
            # Plot feature importance
            plt.figure(figsize=(10, 8))
            sns.barplot(data=feature_importance.head(10), x='importance', y='feature')
            plt.title('Top 10 Feature Importance (Random Forest)')
            plt.xlabel('Importance')
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        return results
    
    def evaluate_models(self, results):
        """Evaluate and compare model performance"""
        print("\n=== Model Evaluation ===")
        
        # Create comparison table
        comparison_df = pd.DataFrame({
            'Model': list(results.keys()),
            'Accuracy': [results[model]['accuracy'] for model in results.keys()],
            'CV Mean': [results[model]['cv_mean'] for model in results.keys()],
            'CV Std': [results[model]['cv_std'] for model in results.keys()]
        })
        
        print("\nModel Comparison:")
        print(comparison_df.to_string(index=False))
        
        # Plot model comparison
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Accuracy comparison
        comparison_df.plot(x='Model', y='Accuracy', kind='bar', ax=ax1, color='skyblue')
        ax1.set_title('Model Accuracy Comparison')
        ax1.set_ylabel('Accuracy')
        ax1.tick_params(axis='x', rotation=45)
        
        # Cross-validation comparison
        comparison_df.plot(x='Model', y='CV Mean', kind='bar', ax=ax2, color='lightgreen', yerr='CV Std')
        ax2.set_title('Cross-Validation Scores')
        ax2.set_ylabel('CV Score')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Confusion matrices
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Confusion Matrices', fontsize=16)
        
        for i, (name, result) in enumerate(results.items()):
            cm = confusion_matrix(self.y_test, result['predictions'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
            axes[i].set_title(f'{name}')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Detailed classification reports
        for name, result in results.items():
            print(f"\n{name} Classification Report:")
            print(classification_report(self.y_test, result['predictions'], 
                                     target_names=['malignant', 'benign']))
    
    def create_interactive_dashboard(self):
        """Create interactive visualizations using Plotly"""
        print("\n=== Creating Interactive Dashboard ===")
        
        # Interactive feature comparison
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Mean Radius vs Texture', 'Mean Perimeter vs Area',
                          'Mean Smoothness Distribution', 'Diagnosis Distribution'),
            specs=[[{"type": "scatter"}, {"type": "scatter"}],
                   [{"type": "histogram"}, {"type": "pie"}]]
        )
        
        # Scatter plots
        fig.add_trace(
            go.Scatter(
                x=self.data[self.data['diagnosis'] == 'benign']['mean radius'],
                y=self.data[self.data['diagnosis'] == 'benign']['mean texture'],
                mode='markers',
                name='Benign',
                marker=dict(color='green', size=6)
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=self.data[self.data['diagnosis'] == 'malignant']['mean radius'],
                y=self.data[self.data['diagnosis'] == 'malignant']['mean texture'],
                mode='markers',
                name='Malignant',
                marker=dict(color='red', size=6)
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=self.data[self.data['diagnosis'] == 'benign']['mean perimeter'],
                y=self.data[self.data['diagnosis'] == 'benign']['mean area'],
                mode='markers',
                name='Benign',
                marker=dict(color='green', size=6),
                showlegend=False
            ),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(
                x=self.data[self.data['diagnosis'] == 'malignant']['mean perimeter'],
                y=self.data[self.data['diagnosis'] == 'malignant']['mean area'],
                mode='markers',
                name='Malignant',
                marker=dict(color='red', size=6),
                showlegend=False
            ),
            row=1, col=2
        )
        
        # Histogram
        fig.add_trace(
            go.Histogram(
                x=self.data['mean smoothness'],
                nbinsx=30,
                name='Smoothness',
                marker_color='skyblue'
            ),
            row=2, col=1
        )
        
        # Pie chart
        diagnosis_counts = self.data['diagnosis'].value_counts()
        fig.add_trace(
            go.Pie(
                labels=diagnosis_counts.index,
                values=diagnosis_counts.values,
                name="Diagnosis"
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            title_text="Breast Cancer Analysis Interactive Dashboard",
            showlegend=True,
            height=800
        )
        
        fig.write_html('interactive_dashboard.html')
        fig.show()
        
        print("Interactive dashboard saved as 'interactive_dashboard.html'")
    
    def run_complete_analysis(self):
        """Run the complete breast cancer analysis pipeline"""
        print("🎗️  Starting Breast Cancer Analysis...")
        print("=" * 50)
        
        # Load and explore data
        self.load_data()
        self.explore_data()
        
        # Preprocess data
        selected_features = self.preprocess_data()
        
        # Train models
        results = self.train_models()
        
        # Evaluate models
        self.evaluate_models(results)
        
        # Create interactive dashboard
        self.create_interactive_dashboard()
        
        print("\n" + "=" * 50)
        print("🎗️  Breast Cancer Analysis Complete!")
        print("=" * 50)
        
        # Find best model
        best_model = max(results.keys(), key=lambda x: results[x]['accuracy'])
        print(f"\n🏆 Best performing model: {best_model}")
        print(f"   Accuracy: {results[best_model]['accuracy']:.4f}")
        
        return results, selected_features

# Main execution
if __name__ == "__main__":
    analyzer = BreastCancerAnalyzer()
    results, features = analyzer.run_complete_analysis()

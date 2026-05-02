# Breast Cancer Analysis Project 🎗️

A comprehensive machine learning project for breast cancer classification using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.

## 📋 Project Overview

This project provides a complete pipeline for breast cancer analysis including:
- Data exploration and visualization
- Feature selection and preprocessing
- Multiple machine learning models (Random Forest, SVM, Logistic Regression)
- Model evaluation and comparison
- Interactive web dashboard
- Prediction tool for new cases

## 🚀 Features

### 📊 Data Analysis
- Exploratory data analysis with statistical summaries
- Correlation analysis and feature distributions
- Interactive visualizations using Plotly and Matplotlib
- Feature importance analysis

### 🤖 Machine Learning Models
- **Random Forest Classifier** - Ensemble method with feature importance
- **Support Vector Machine (SVM)** - RBF kernel for non-linear classification
- **Logistic Regression** - Linear baseline model
- Cross-validation and hyperparameter optimization
- Comprehensive model evaluation metrics

### 🎯 Interactive Dashboard
- **Streamlit Web App** - User-friendly interface
- Real-time predictions
- Interactive visualizations
- Feature comparison tools
- Model performance comparison

## 📁 Project Structure

```
breast-cancer-analysis/
├── breast_cancer_analysis.py    # Main analysis script
├── streamlit_app.py            # Interactive web dashboard
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── generated_plots/            # Output visualizations (auto-created)
    ├── correlation_matrix.png
    ├── diagnosis_distribution.png
    ├── feature_distributions.png
    ├── feature_importance.png
    ├── model_comparison.png
    ├── confusion_matrices.png
    └── interactive_dashboard.html
```

## 🛠️ Installation

1. **Clone or download the project files**

2. **Install required packages:**
```bash
pip install -r requirements.txt
```

3. **Verify installation:**
```bash
python -c "import pandas, numpy, sklearn, matplotlib, seaborn, plotly, streamlit; print('All packages installed successfully!')"
```

## 🎮 Usage

### 1. Run Complete Analysis (Python Script)
```bash
python breast_cancer_analysis.py
```

This will:
- Load and explore the breast cancer dataset
- Perform feature selection and preprocessing
- Train multiple ML models
- Generate comprehensive visualizations
- Create an interactive HTML dashboard
- Display model comparison results

### 2. Launch Interactive Web Dashboard
```bash
streamlit run streamlit_app.py
```

This opens a web interface with:
- **Dataset Overview**: Data statistics and preview
- **Exploratory Analysis**: Interactive plots and correlations
- **Model Training & Evaluation**: Train models and compare performance
- **Prediction Tool**: Input features to get predictions
- **Interactive Visualizations**: 3D plots and dynamic charts

## 📊 Dataset Information

The project uses the **Wisconsin Diagnostic Breast Cancer (WDBC)** dataset:

- **Samples**: 569 instances
- **Features**: 30 real-valued features computed from digitized images
- **Target**: Binary classification (malignant/benign)
- **Source**: UCI Machine Learning Repository

### Feature Categories:
1. **Radius**: Mean of distances from center to points on perimeter
2. **Texture**: Standard deviation of gray-scale values
3. **Perimeter**: Perimeter of the tumor
4. **Area**: Area of the tumor
5. **Smoothness**: Local variation in radius lengths
6. **Compactness**: Perimeter² / area - 1.0
7. **Concavity**: Severity of concave portions of contour
8. **Concave Points**: Number of concave portions of contour
9. **Symmetry**: Symmetry of the tumor
10. **Fractal Dimension**: Coastline approximation - 1

Each feature is computed for three measurements:
- **Mean**: Average value
- **Standard Error**: Standard error of measurement
- **Worst**: Largest value (mean of three largest values)

## 🎯 Model Performance

Typical accuracy scores achieved:
- **Random Forest**: ~96-98%
- **SVM**: ~95-97%
- **Logistic Regression**: ~94-96%

*Note: Actual performance may vary slightly due to random splits and feature selection.*

## 📈 Key Insights

1. **Feature Importance**: Radius, perimeter, and area features are most predictive
2. **Correlation**: Strong correlations exist between size-related features
3. **Model Comparison**: Random Forest typically performs best with feature importance
4. **Class Balance**: Dataset is slightly imbalanced (357 benign, 212 malignant)

## 🔧 Customization

### Adding New Models
```python
# In breast_cancer_analysis.py, add to train_models() method:
self.models['New_Model'] = YourClassifier(parameters)
```

### Custom Feature Selection
```python
# Modify the preprocess_data() method to use different feature selection:
from sklearn.feature_selection import RFE
selector = RFE(estimator=RandomForestClassifier(), n_features_to_select=15)
```

### New Visualizations
```python
# Add custom plots in explore_data() or create_interactive_dashboard()
```

## 🐛 Troubleshooting

### Common Issues:

1. **Import Errors**: Ensure all packages are installed correctly
2. **Display Issues**: For matplotlib plots, ensure `%matplotlib inline` in notebooks
3. **Memory Issues**: Dataset is small, but reduce features if needed
4. **Streamlit Issues**: Update to latest version if dashboard doesn't load

### Solutions:
```bash
# Update packages
pip install --upgrade streamlit plotly

# Clear cache
streamlit cache clear

# Check installation
pip list | grep -E "(pandas|numpy|sklearn|matplotlib|seaborn|plotly|streamlit)"
```

## 📚 References

1. **WDBC Dataset**: [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic))
2. **Scikit-learn Documentation**: [Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)
3. **Streamlit Documentation**: [Getting Started](https://docs.streamlit.io/en/stable/getting_started.html)

## 🤝 Contributing

Feel free to:
- Report issues or bugs
- Suggest improvements
- Add new features
- Improve documentation

## 📄 License

This project is for educational and research purposes. The dataset is publicly available for academic use.

## 🎯 Future Enhancements

1. **Deep Learning Models**: Neural networks for comparison
2. **Cross-Validation**: More robust evaluation techniques
3. **Hyperparameter Tuning**: Grid search and Bayesian optimization
4. **Deployment**: Cloud deployment options
5. **Real-time Integration**: API endpoints for predictions

---

**Made with ❤️ for Breast Cancer Awareness and Research**

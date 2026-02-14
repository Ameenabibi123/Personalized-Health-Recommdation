# 🏥 Personalized Healthcare Recommendations using Machine Learning

## 📋 Project Overview

This project implements a complete end-to-end machine learning pipeline for predicting blood donation behavior and providing personalized healthcare recommendations. The system analyzes donor history data to predict future donation likelihood and provides tailored health advice.

## 🎯 Problem Statement

The healthcare industry faces challenges in maintaining adequate blood supply and encouraging regular donations. This project addresses the need for personalized healthcare recommendations based on individual donation patterns to improve donor retention and promote healthy donation habits.

## 🏗️ Project Structure

```
Personalized Health Recommendations/
├── data/
│   └── blood.csv                    # Blood donation dataset
├── src/
│   └── healthcare_model.py          # Main ML pipeline script
├── outputs/
│   └── plots/                       # Generated visualizations
│       ├── recency_distribution.png
│       ├── frequency_monetary_scatter.png
│       ├── correlation_heatmap.png
│       ├── class_distribution_pie.png
│       └── features_by_class_boxplot.png
├── requirements.txt                 # Python dependencies
└── README.md                       # Project documentation
```

## 📊 Dataset Description

The dataset contains blood donation records with the following features:

- **Recency**: Months since last donation (medical importance: indicates donation frequency and health habits)
- **Frequency**: Total number of donations (shows commitment to blood donation)
- **Monetary**: Total blood donated in c.c. (represents total contribution to healthcare)
- **Time**: Months since first donation (indicates long-term donation behavior)
- **Class**: Whether donated in March 2007 (target variable: 1=yes, 0=no)

## 🚀 Quick Start

### Prerequisites
- Python 3.7+
- pip package manager

### Installation

1. **Clone or download the project**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the complete pipeline:**
   ```bash
   python src/healthcare_model.py
   ```

## 📈 Methodology

### 1. Data Preprocessing
- Handle missing values using appropriate imputation techniques
- Scale numerical features using StandardScaler
- Prepare data for machine learning algorithms

### 2. Feature Engineering
- **Donation_Intensity**: Average donations per month
- **Avg_Donation_Amount**: Average blood volume per donation
- **Recency_Score**: Score based on how recent the last donation was

### 3. Machine Learning Model
- **Algorithm**: Random Forest Classifier
- **Why Random Forest?**
  - Handles both numerical and categorical features well
  - Reduces overfitting through ensemble learning
  - Provides feature importance rankings
  - Robust to outliers and missing values

### 4. Model Evaluation
- **Accuracy**: Overall correctness of predictions
- **Precision**: Of predicted donors, how many actually donated
- **Recall**: Of actual donors, how many were correctly identified
- **F1-Score**: Balance between precision and recall

## 📊 Visualizations Generated

The project generates 5 comprehensive visualizations:

1. **Recency Distribution Chart**: Shows distribution of months since last donation
2. **Frequency vs Monetary Scatter Plot**: Relationship between donation frequency and volume
3. **Correlation Heatmap**: Feature correlations and relationships
4. **Class Distribution Pie Chart**: Proportion of donors vs non-donors
5. **Features by Class Boxplots**: Feature distributions across donation classes

## 💊 Healthcare Recommendation System

The system provides personalized recommendations based on:

- **Prediction Results**: Likelihood of future donation
- **Donation History**: Recency, frequency, and volume patterns
- **Health Benefits**: Educational information about donation advantages

### Example Recommendations:

- **Regular Donors**: "Excellent! You're a regular donor. Continue your healthy habit!"
- **Irregular Donors**: "It's been over a year since your last donation. Consider scheduling a donation to maintain healthy iron levels."
- **New Donors**: "Building a regular donation habit can improve your health markers."

## 🏆 Results Summary

- **Model Accuracy**: ~76% (varies with random seed)
- **Key Features**: Recency, Frequency, Time
- **Health Impact**: Promotes regular blood donation for cardiovascular health

## 🔬 Technical Details

### Dependencies
```
pandas==2.0.3
numpy==1.24.3
matplotlib==3.7.2
seaborn==0.12.2
scikit-learn==1.3.0
```

### Model Parameters
- **n_estimators**: 100
- **max_depth**: 10
- **random_state**: 42
- **class_weight**: balanced

## 🎓 Academic Project Features

- ✅ Complete end-to-end ML pipeline
- ✅ Proper data preprocessing and feature engineering
- ✅ Comprehensive model evaluation
- ✅ Professional visualizations
- ✅ Healthcare recommendation system
- ✅ Clean, well-documented code
- ✅ Academic-standard documentation

## 🚀 Future Enhancements

1. **Web Deployment**: Flask/Django web application
2. **Additional Models**: Compare with SVM, Neural Networks
3. **Real-time Predictions**: API endpoints for live recommendations
4. **Extended Features**: Include demographic data, health metrics
5. **Mobile App**: Cross-platform application for donors

## 📝 License

This project is developed for educational purposes as part of academic coursework.

## 👥 Contributors

- **Developer**: ML Beginner Project
- **Dataset Source**: UCI Machine Learning Repository (Blood Transfusion Service Center)

## 📞 Support

For questions or improvements, please refer to the code documentation or create an issue in the repository.

---

**🏥 Remember: Regular blood donation saves lives and improves your health! 🩸**

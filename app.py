"""
Flask Backend for Personalized Healthcare Recommendations

This Flask application provides API endpoints for the healthcare recommendation system.
It loads the trained ML model and provides predictions based on user input.

Author: ML Beginner Project
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

app = Flask(__name__)

# Global variables for model and scaler
model = None
scaler = None
feature_cols = ['Recency', 'Frequency', 'Monetary', 'Time', 'Donation_Intensity', 'Avg_Donation_Amount', 'Recency_Score']

def load_model_and_scaler():
    """
    Load the trained model and scaler.
    For this demo, we'll train the model on first run if not saved.
    """
    global model, scaler
    
    # Train the model (in production, load from saved file)
    data_path = os.path.join('data', 'blood.csv')
    df = pd.read_csv(data_path)
    
    # Handle missing values
    if df.isnull().sum().sum() > 0:
        df = df.fillna(df.mean())
    
    # Scale features
    scaler = StandardScaler()
    features_to_scale = ['Recency', 'Frequency', 'Monetary', 'Time']
    df_scaled = df.copy()
    df_scaled[features_to_scale] = scaler.fit_transform(df[features_to_scale])
    
    # Feature engineering
    df_scaled['Donation_Intensity'] = df_scaled['Frequency'] / (df_scaled['Time'] + 1)
    df_scaled['Avg_Donation_Amount'] = df_scaled['Monetary'] / (df_scaled['Frequency'] + 1)
    df_scaled['Recency_Score'] = 1 / (df_scaled['Recency'] + 1)
    
    # Train model
    X = df_scaled[feature_cols]
    y = df_scaled['Class']
    
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight='balanced'
    )
    model.fit(X, y)
    
    return model, scaler

# Initialize model on startup
model, scaler = load_model_and_scaler()

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint for making predictions.
    
    Expected JSON input:
    {
        "Recency": number,
        "Frequency": number,
        "Monetary": number,
        "Time": number
    }
    
    Returns:
    {
        "prediction": "Likely to donate" or "Unlikely to donate",
        "confidence": "XX.X%",
        "recommendation": "...",
        "health_benefits": [...]
    }
    """
    try:
        # Get input data
        data = request.get_json()
        
        # Extract features
        recency = float(data.get('Recency', 0))
        frequency = float(data.get('Frequency', 0))
        monetary = float(data.get('Monetary', 0))
        time = float(data.get('Time', 0))
        
        # Create input DataFrame
        input_df = pd.DataFrame([{
            'Recency': recency,
            'Frequency': frequency,
            'Monetary': monetary,
            'Time': time
        }])
        
        # Scale features
        features_to_scale = ['Recency', 'Frequency', 'Monetary', 'Time']
        input_scaled = input_df.copy()
        input_scaled[features_to_scale] = scaler.transform(input_df[features_to_scale])
        
        # Feature engineering
        input_scaled['Donation_Intensity'] = input_scaled['Frequency'] / (input_scaled['Time'] + 1)
        input_scaled['Avg_Donation_Amount'] = input_scaled['Monetary'] / (input_scaled['Frequency'] + 1)
        input_scaled['Recency_Score'] = 1 / (input_scaled['Recency'] + 1)
        
        # Ensure correct column order
        input_scaled = input_scaled[feature_cols]
        
        # Get prediction
        prediction_proba = model.predict_proba(input_scaled)[0]
        prediction = model.predict(input_scaled)[0]
        
        # Generate recommendation based on prediction and features
        if prediction == 1:
            if recency <= 3:
                recommendation = "Excellent! You're a regular donor. Continue your healthy habit!"
            elif recency <= 6:
                recommendation = "Good donation pattern! Consider donating again soon to maintain your healthy routine."
            else:
                recommendation = "You're likely to donate again. Regular blood donation supports your cardiovascular health."
        else:
            if recency > 12:
                recommendation = "It's been over a year since your last donation. Consider scheduling a donation to maintain healthy iron levels and support the community."
            elif frequency < 5:
                recommendation = "Building a regular donation habit can improve your health markers. Start with more frequent donations."
            else:
                recommendation = "Your donation history is positive. Focus on maintaining regular donations for optimal health benefits."
        
        confidence = max(prediction_proba) * 100
        
        return jsonify({
            'prediction': 'Likely to donate' if prediction == 1 else 'Unlikely to donate',
            'confidence': f"{confidence:.1f}%",
            'recommendation': recommendation,
            'health_benefits': [
                "Regular blood donation can reduce risk of heart disease",
                "Helps maintain healthy iron levels",
                "Provides free health screening",
                "Supports community health needs"
            ]
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model-info', methods=['GET'])
def model_info():
    """API endpoint to get model information"""
    return jsonify({
        'model_type': 'Random Forest Classifier',
        'features': feature_cols,
        'n_estimators': 100,
        'max_depth': 10
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)

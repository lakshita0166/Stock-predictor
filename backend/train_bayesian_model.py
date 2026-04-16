import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from bayesian_model import create_bayesian_lstm, train_bayesian_model, BayesianPredictor
import joblib
import os
import tensorflow as tf

def prepare_bayesian_training_data():
    """Prepare training data for Bayesian LSTM model"""
    from train_hybrid_model import fetch_global_training_data, prepare_features_with_returns
    
    print("📊 Preparing Bayesian training data...")
    stock_data = fetch_global_training_data(period="2y")
    
    if len(stock_data) < 5:
        print("❌ Insufficient data for training")
        return None

    X, y, markets = prepare_features_with_returns(stock_data)
    if len(X) == 0:
        print("❌ No valid sequences created")
        return None

    print(f"📦 Bayesian Dataset: {X.shape}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Use only returns & volatility
    X_lstm = X[:, :, :2]
    X_train_lstm, X_test_lstm = X_lstm[:len(X_train)], X_lstm[len(X_train):]

    # Scale features
    feature_scaler = StandardScaler()
    X_train_scaled = feature_scaler.fit_transform(X_train_lstm.reshape(-1, 2)).reshape(X_train_lstm.shape)
    X_test_scaled = feature_scaler.transform(X_test_lstm.reshape(-1, 2)).reshape(X_test_lstm.shape)

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_scaler


def main():
    print("🚀 Starting Bayesian LSTM model training...")
    data = prepare_bayesian_training_data()
    if data is None:
        print("❌ Failed to prepare training data")
        return
    
    X_train, X_test, y_train, y_test, feature_scaler = data
    print(f"✅ Data Ready: X_train={X_train.shape}, y_train={y_train.shape}")

    model, history = train_bayesian_model(X_train, y_train, X_test, y_test, epochs=50)

    os.makedirs('saved_models', exist_ok=True)
    model.save('saved_models/bayesian_model.keras')
    joblib.dump(feature_scaler, 'saved_models/bayesian_feature_scaler.gz')
    print("✅ Model trained and saved successfully!")

    # Test prediction
    print("🧪 Testing Bayesian prediction...")
    try:
        predictor = BayesianPredictor(model)
        sample_input = X_test[:1]
        mean_pred, std_pred, samples = predictor.predict_with_uncertainty(sample_input)
        print(f"Prediction Mean: {mean_pred[0][0]:.6f}, StdDev: {std_pred[0][0]:.6f}")
    except Exception as e:
        print(f"⚠️ Prediction test failed: {e}")


if __name__ == '__main__':
    main()

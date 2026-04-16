# backend/train_hybrid_model.py - FINAL OPTIMIZED VERSION WITH MLFLOW
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib
import os
import sys
import mlflow
import mlflow.tensorflow
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from transformer_model import create_hybrid_transformer_lstm
from mlflow_utils import MLflowManager  # ADDED: Import MLflowManager

def create_proper_lstm_model(sequence_length=60, feature_dim=2):
    """Create optimized LSTM model"""
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(sequence_length, feature_dim)),
        Dropout(0.3),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    return model

def fetch_global_training_data(period="2y"):
    """Fetch training data from US and Indian markets"""
    print("🌍 Fetching global training data...")
    
    # Reduced set for better training stability
    us_tickers = [
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA',     # Tech giants
        'JPM', 'JNJ', 'WMT', 'NVDA', 'META'          # Diverse sectors
    ]
    
    indian_tickers = [
        'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS',      # Large caps
        'INFY.NS', 'ICICIBANK.NS', 'LT.NS',          # Banking & IT
        'MARUTI.NS', 'HINDUNILVR.NS'                 # Auto, Consumer
    ]
    
    all_tickers = us_tickers + indian_tickers
    all_data = {}
    successful_tickers = []
    
    for ticker in all_tickers:
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period=period)
            
            if len(hist) > 200:
                hist = calculate_technical_indicators(hist)
                all_data[ticker] = hist
                successful_tickers.append(ticker)
                print(f"✅ {ticker}: {len(hist)} days")
            else:
                print(f"⚠️ {ticker}: Only {len(hist)} days (skipping)")
                
        except Exception as e:
            print(f"❌ Error fetching {ticker}: {e}")
    
    print(f"\n📊 Successfully fetched {len(successful_tickers)} stocks")
    return all_data

def calculate_technical_indicators(df):
    """Calculate optimized technical indicators"""
    if 'Close' not in df.columns:
        df['Close'] = df['close']
    if 'Volume' not in df.columns:
        df['Volume'] = df['volume'] if 'volume' in df.columns else 0
    
    # Price-based features
    df['returns'] = df['Close'].pct_change()
    df['volatility_20d'] = df['returns'].rolling(window=20).std()
    df['momentum_20d'] = df['Close'] / df['Close'].shift(20) - 1
    
    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp1 = df['Close'].ewm(span=12).mean()
    exp2 = df['Close'].ewm(span=26).mean()
    df['macd'] = exp1 - exp2
    
    # Volume features
    df['volume_sma_20'] = df['Volume'].rolling(window=20).mean()
    df['volume_ratio'] = df['Volume'] / df['volume_sma_20']
    
    # Price position relative to recent range
    df['price_position'] = (df['Close'] - df['Close'].rolling(20).min()) / \
                          (df['Close'].rolling(20).max() - df['Close'].rolling(20).min())
    
    return df

def prepare_features_with_returns(data_dict, sequence_length=60):
    """Use percentage returns for better model performance"""
    all_sequences = []
    all_targets = []
    all_markets = []
    
    # Selected features that work well with returns
    feature_columns = ['returns', 'volatility_20d', 'rsi', 'macd', 'volume_ratio', 'price_position']
    
    for ticker, data in data_dict.items():
        data_clean = data[feature_columns].dropna()
        
        if len(data_clean) < sequence_length + 1:
            continue
            
        market_type = 'indian' if '.NS' in ticker else 'us'
        
        for i in range(sequence_length, len(data_clean)):
            sequence = data_clean.iloc[i-sequence_length:i].values
            target = data_clean['returns'].iloc[i]  # Predict next day return
            
            all_sequences.append(sequence)
            all_targets.append(target)
            all_markets.append(market_type)
    
    print(f"\n📦 Returns-based Dataset:")
    print(f"   Total sequences: {len(all_sequences)}")
    print(f"   Feature shape: {np.array(all_sequences).shape if all_sequences else 'Empty'}")
    
    return np.array(all_sequences), np.array(all_targets), np.array(all_markets)

def debug_scaling(scaler, data, name):
    """Debug scaling transformations"""
    print(f"\n🔍 {name} Scaling Debug:")
    print(f"   Data range: [{data.min():.4f}, {data.max():.4f}]")
    if hasattr(scaler, 'scale_'):
        print(f"   Scaler scale: {scaler.scale_[0]:.4f}")
    if hasattr(scaler, 'min_'):
        print(f"   Scaler min: {scaler.min_[0]:.4f}")

def analyze_market_performance(model, X_test, y_test, markets_test, scaler, model_name, is_returns=False):
    """Analyze model performance with proper scaling"""
    predictions_scaled = model.predict(X_test, verbose=0)
    
    if is_returns:
        # For returns: predictions are already in return format
        predictions = predictions_scaled.flatten()
        # Convert returns to price change for MAE calculation
        price_predictions = predictions * 100  # Convert to percentage
        price_actuals = y_test * 100
        
        mae = np.mean(np.abs(price_predictions - price_actuals))
        print(f"\n🌍 {model_name} Performance (Returns):")
        print(f"   MAE: {mae:.2f}%")
        
        # Market-specific performance - FIXED: Ensure we always return numbers, not None
        us_mask = markets_test == 'us'
        indian_mask = markets_test == 'indian'
        
        us_mae = np.mean(np.abs(price_predictions[us_mask] - price_actuals[us_mask])) if any(us_mask) else 0.0
        indian_mae = np.mean(np.abs(price_predictions[indian_mask] - price_actuals[indian_mask])) if any(indian_mask) else 0.0
        
        if any(us_mask):
            print(f"   US Stocks MAE: {us_mae:.2f}%")
        if any(indian_mask):
            print(f"   Indian Stocks MAE: {indian_mae:.2f}%")
        
        return {
            'overall_mae': mae,
            'us_mae': us_mae,
            'indian_mae': indian_mae
        }
    else:
        # For price prediction (original approach)
        predictions = scaler.inverse_transform(predictions_scaled.reshape(-1, 1)).flatten()
        
        from sklearn.metrics import mean_absolute_error
        mae = mean_absolute_error(y_test, predictions)
        
        print(f"\n🌍 {model_name} Performance (Price):")
        print(f"   MAE: ${mae:.2f}")
        
        return {'overall_mae': mae}

def train_and_compare_models():
    print("🚀 Training Transformer vs LSTM with Optimized Pipeline...")
    
    # Initialize MLflow Manager
    mlflow_manager = MLflowManager("StockPredict_Optimized")
    run_name = f"transformer_vs_lstm_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    try:
        mlflow_manager.start_run(run_name=run_name, tags={
            "model_type": "comparison",
            "prediction_type": "returns",
            "markets": "global",
            "framework": "tensorflow"
        })
        
        # Step 1: Fetch training data
        stock_data = fetch_global_training_data()
        
        if len(stock_data) < 5:
            print("❌ Insufficient data fetched.")
            mlflow_manager.log_model_params({"status": "failed", "reason": "insufficient_data"})
            return None, None, None
        
        # Step 2: Prepare features using RETURNS (better approach)
        print("🔄 Preparing features with returns prediction...")
        X, y, markets = prepare_features_with_returns(stock_data)
        
        if len(X) == 0:
            print("❌ No valid sequences created.")
            mlflow_manager.log_model_params({"status": "failed", "reason": "no_valid_sequences"})
            return None, None, None
        
        print(f"📦 Dataset: {X.shape}")
        
        # Log dataset info to MLflow
        mlflow_manager.log_model_params({
            "total_stocks": len(stock_data),
            "total_sequences": len(X),
            "dataset_shape": f"{X.shape}",
            "prediction_type": "returns",
            "transformer_features": X.shape[2],
            "lstm_features": 2,
            "sequence_length": 60,
            "us_stocks": len([t for t in stock_data.keys() if '.NS' not in t]),
            "indian_stocks": len([t for t in stock_data.keys() if '.NS' in t]),
            "training_period": "2y"
        })
        
        # Step 3: Split data
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        markets_train, markets_test = markets[:split_idx], markets[split_idx:]
        
        # Log split info
        mlflow_manager.log_model_params({
            "train_sequences": len(X_train),
            "test_sequences": len(X_test),
            "train_test_split": "80/20"
        })
        
        # Step 4: Scale features only (targets are already returns)
        feature_scaler = StandardScaler()
        X_train_reshaped = X_train.reshape(-1, X_train.shape[-1])
        X_train_scaled = feature_scaler.fit_transform(X_train_reshaped).reshape(X_train.shape)
        X_test_reshaped = X_test.reshape(-1, X_test.shape[-1])
        X_test_scaled = feature_scaler.transform(X_test_reshaped).reshape(X_test.shape)
        
        debug_scaling(feature_scaler, X_train_reshaped, "Features")
        
        # Step 5: Prepare LSTM data (use first 2 features: returns + volatility)
        X_lstm = X[:, :, :2]  # Use returns and volatility for LSTM
        X_train_lstm, X_test_lstm = X_lstm[:split_idx], X_lstm[split_idx:]
        
        lstm_feature_scaler = StandardScaler()
        X_train_lstm_reshaped = X_train_lstm.reshape(-1, X_train_lstm.shape[-1])
        X_train_lstm_scaled = lstm_feature_scaler.fit_transform(X_train_lstm_reshaped).reshape(X_train_lstm.shape)
        X_test_lstm_reshaped = X_test_lstm.reshape(-1, X_test_lstm.shape[-1])
        X_test_lstm_scaled = lstm_feature_scaler.transform(X_test_lstm_reshaped).reshape(X_test_lstm.shape)
        
        # Step 6: Train Transformer
        print("🤖 Training Transformer Model...")
        transformer_model = create_hybrid_transformer_lstm(
            sequence_length=60, 
            feature_dim=X_train.shape[2]
        )
        
        transformer_model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        # Log transformer architecture
        mlflow_manager.log_model_params({
            "transformer_sequence_length": 60,
            "transformer_feature_dim": X_train.shape[2],
            "transformer_optimizer": "Adam",
            "transformer_learning_rate": 0.001
        })
        
        transformer_history = transformer_model.fit(
            X_train_scaled, y_train,
            validation_data=(X_test_scaled, y_test),
            epochs=30,  # Reduced for faster iteration
            batch_size=32,
            callbacks=[
                EarlyStopping(patience=8, restore_best_weights=True),
                ReduceLROnPlateau(factor=0.5, patience=5)
            ],
            verbose=1
        )
        
        # Log transformer training history
        if transformer_history and transformer_history.history:
            final_train_loss = transformer_history.history['loss'][-1]
            final_val_loss = transformer_history.history.get('val_loss', [0])[-1]
            mlflow_manager.log_model_metrics({
                "transformer_final_train_loss": final_train_loss,
                "transformer_final_val_loss": final_val_loss,
                "transformer_epochs_trained": len(transformer_history.history['loss'])
            })
        
        # Step 7: Train LSTM
        print("🧠 Training LSTM Model...")
        lstm_model = create_proper_lstm_model(sequence_length=60, feature_dim=2)
        
        lstm_model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        # Log LSTM architecture
        mlflow_manager.log_model_params({
            "lstm_sequence_length": 60,
            "lstm_feature_dim": 2,
            "lstm_units_layer1": 64,
            "lstm_units_layer2": 32,
            "lstm_dense_units": 16,
            "lstm_dropout_rate": 0.3,
            "lstm_optimizer": "Adam",
            "lstm_learning_rate": 0.001
        })
        
        lstm_history = lstm_model.fit(
            X_train_lstm_scaled, y_train,
            validation_data=(X_test_lstm_scaled, y_test),
            epochs=30,
            batch_size=32,
            callbacks=[EarlyStopping(patience=8, restore_best_weights=True)],
            verbose=1
        )
        
        # Log LSTM training history
        if lstm_history and lstm_history.history:
            final_train_loss = lstm_history.history['loss'][-1]
            final_val_loss = lstm_history.history.get('val_loss', [0])[-1]
            mlflow_manager.log_model_metrics({
                "lstm_final_train_loss": final_train_loss,
                "lstm_final_val_loss": final_val_loss,
                "lstm_epochs_trained": len(lstm_history.history['loss'])
            })
        
        # Step 8: Compare performance
        print("\n📊 Model Comparison Results:")
        
        transformer_perf = analyze_market_performance(
            transformer_model, X_test_scaled, y_test, markets_test, 
            None, "Transformer", is_returns=True
        )
        
        lstm_perf = analyze_market_performance(
            lstm_model, X_test_lstm_scaled, y_test, markets_test,
            None, "LSTM", is_returns=True
        )
        
        improvement = ((lstm_perf['overall_mae'] - transformer_perf['overall_mae']) / 
                      lstm_perf['overall_mae']) * 100
        
        print(f"\n🎯 Overall Improvement: {improvement:.1f}%")
        
        # Step 9: Log results to MLflow - FIXED: Ensure all metrics are numbers, not None
        mlflow_manager.log_model_metrics({
            "transformer_mae_percent": transformer_perf['overall_mae'],
            "lstm_mae_percent": lstm_perf['overall_mae'],
            "improvement_percent": improvement,
            "transformer_us_mae": transformer_perf.get('us_mae', 0.0),
            "transformer_indian_mae": transformer_perf.get('indian_mae', 0.0),
            "lstm_us_mae": lstm_perf.get('us_mae', 0.0),
            "lstm_indian_mae": lstm_perf.get('indian_mae', 0.0)
        })
        
        # Save models locally
        os.makedirs('saved_models', exist_ok=True)
        transformer_model.save('saved_models/transformer_returns.keras')
        lstm_model.save('saved_models/lstm_returns.keras')
        joblib.dump(feature_scaler, 'saved_models/feature_scaler.gz')
        joblib.dump(lstm_feature_scaler, 'saved_models/lstm_feature_scaler.gz')
        
        # Log models to MLflow
        print("📦 Logging models to MLflow...")
        mlflow_manager.log_tensorflow_model(transformer_model, "transformer_returns")
        mlflow_manager.log_tensorflow_model(lstm_model, "lstm_returns")
        mlflow_manager.log_sklearn_model(feature_scaler, "feature_scaler")
        mlflow_manager.log_sklearn_model(lstm_feature_scaler, "lstm_feature_scaler")
        
        # Log entire saved_models directory as artifacts
        mlflow_manager.log_artifacts("saved_models", "model_files")
        
        print(f"\n💾 Models saved locally and logged to MLflow")
        
        # Interpretation and winner determination
        print(f"\n📈 Performance Interpretation:")
        print(f"   MAE represents average prediction error in percentage terms")
        print(f"   e.g., {transformer_perf['overall_mae']:.1f}% MAE = ±{transformer_perf['overall_mae']:.1f}% error")
        
        if improvement > 5:
            print("🚀 TRANSFORMER SIGNIFICANTLY BETTER!")
            winner = "transformer"
            winner_margin = improvement
        elif improvement > 0:
            print("✅ Transformer slightly better")
            winner = "transformer"
            winner_margin = improvement
        elif improvement > -5:
            print("🤝 Models are comparable")
            winner = "comparable"
            winner_margin = improvement
        else:
            print("🎯 LSTM performs better")
            winner = "lstm"
            winner_margin = improvement
        
        # Log winner information
        mlflow_manager.log_model_metrics({
            "winner_margin": winner_margin
        })
        
        mlflow_manager.log_model_params({
            "winner": winner,
            "recommended_model": "lstm" if winner == "lstm" else "transformer",
            "training_status": "completed"
        })
        
        print(f"\n✅ Training completed successfully!")
        print(f"📊 Results logged to MLflow experiment: StockPredict_Optimized")
        print(f"🏆 Recommended model: {'LSTM' if winner == 'lstm' else 'Transformer'}")
        
        return transformer_model, lstm_model, improvement
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        # FIXED: Use params for string status, not metrics
        mlflow_manager.log_model_params({
            "training_status": "failed",
            "error": str(e)
        })
        return None, None, None
        
    finally:
        # Ensure run is properly ended
        mlflow_manager.end_run()
        print("🔚 MLflow run completed")

if __name__ == '__main__':
    print("🎯 Starting Hybrid Model Training with MLflow Tracking...")
    transformer_model, lstm_model, improvement = train_and_compare_models()
    
    if transformer_model and lstm_model:
        print(f"\n🎉 Training successful! Improvement: {improvement:.1f}%")
        print("📈 View results in MLflow UI: mlflow ui")
    else:
        print("\n💥 Training failed. Check logs for details.")
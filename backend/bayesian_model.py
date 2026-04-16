import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np

tfd = tfp.distributions


# ============================================================
# 🎯 BAYESIAN LSTM MODEL
# ============================================================
class BayesianLSTMModel(tf.keras.Model):
    """Bayesian LSTM model that predicts mean (loc) and uncertainty (scale)"""
    
    def __init__(self, sequence_length=60, feature_dim=2):
        super(BayesianLSTMModel, self).__init__()
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        
        self.lstm1 = tf.keras.layers.LSTM(
            32, return_sequences=True,
            kernel_regularizer=tf.keras.regularizers.l2(0.01)
        )
        self.dropout1 = tf.keras.layers.Dropout(0.3)
        self.lstm2 = tf.keras.layers.LSTM(
            16, return_sequences=False,
            kernel_regularizer=tf.keras.regularizers.l2(0.01)
        )
        self.dropout2 = tf.keras.layers.Dropout(0.2)
        
        # Output: mean and scale (variance)
        self.dense_loc = tf.keras.layers.Dense(1, name='loc')
        self.dense_scale = tf.keras.layers.Dense(1, activation='softplus', name='scale')

    def call(self, inputs, training=False):
        x = self.lstm1(inputs)
        x = self.dropout1(x, training=training)
        x = self.lstm2(x)
        x = self.dropout2(x, training=training)
        
        loc = self.dense_loc(x)
        scale = self.dense_scale(x) + 1e-6  # ensure positive
        
        # Combine both outputs into one tensor for compatibility with custom loss
        return tf.concat([loc, scale], axis=1)


# ============================================================
# 🧮 NEGATIVE LOG LIKELIHOOD LOSS
# ============================================================
def negative_log_likelihood(y_true, y_pred):
    """Compute negative log-likelihood for Gaussian output"""
    loc = y_pred[:, :1]
    scale = y_pred[:, 1:] + 1e-6
    dist = tfd.Normal(loc=loc, scale=scale)
    return -tf.reduce_mean(dist.log_prob(y_true))


# ============================================================
# 🧠 MODEL CREATION & TRAINING
# ============================================================
def create_bayesian_lstm(sequence_length=60, feature_dim=2):
    """Factory for Bayesian LSTM"""
    return BayesianLSTMModel(sequence_length, feature_dim)


def train_bayesian_model(X_train, y_train, X_val=None, y_val=None, epochs=50):
    """Train Bayesian LSTM with uncertainty modeling"""
    print("🎲 Training Bayesian LSTM model...")

    model = create_bayesian_lstm(
        sequence_length=X_train.shape[1],
        feature_dim=X_train.shape[2]
    )

    # Ensure weights are built
    _ = model(tf.zeros((1, X_train.shape[1], X_train.shape[2])))

    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=negative_log_likelihood
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val) if (X_val is not None and y_val is not None) else None,
        epochs=epochs,
        batch_size=32,
        verbose=1,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                patience=15, restore_best_weights=True,
                monitor='val_loss' if y_val is not None else 'loss'
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                patience=8, factor=0.5, min_lr=1e-6
            )
        ]
    )

    return model, history


# ============================================================
# 🔮 BAYESIAN PREDICTOR (UNCERTAINTY SAMPLING)
# ============================================================
class BayesianPredictor:
    def __init__(self, model=None, num_samples=50):
        self.model = model
        self.num_samples = num_samples

    def predict_with_uncertainty(self, X):
        """Monte Carlo dropout-based uncertainty estimation"""
        if self.model is None:
            print("⚠️ Bayesian model not loaded, using fallback uncertainty")
            dummy_pred = np.array([[0.0]])
            return dummy_pred, np.array([[0.02]]), np.random.normal(0, 0.02, (self.num_samples, 1))
        
        try:
            predictions = []
            for _ in range(self.num_samples):
                y_pred = self.model(X, training=True)
                loc = y_pred[:, :1]
                predictions.append(loc.numpy())

            predictions = np.array(predictions)
            mean_pred = predictions.mean(axis=0)
            std_pred = predictions.std(axis=0)
            return mean_pred, std_pred, predictions

        except Exception as e:
            print(f"❌ Bayesian prediction error: {e}")
            dummy_pred = np.array([[0.0]])
            return dummy_pred, np.array([[0.05]]), np.random.normal(0, 0.05, (self.num_samples, 1))

    def load_model(self, model_path):
        """Load pre-trained Bayesian model"""
        try:
            self.model = tf.keras.models.load_model(
                model_path,
                custom_objects={
                    'BayesianLSTMModel': BayesianLSTMModel,
                    'negative_log_likelihood': negative_log_likelihood
                },
                compile=False
            )
            print(f"✅ Bayesian model loaded from {model_path}")
            return True
        except Exception as e:
            print(f"❌ Failed to load Bayesian model: {e}")
            return False

# backend/transformer_model.py
import tensorflow as tf
from tensorflow.keras.layers import (
    Layer, Dense, Dropout, LayerNormalization, MultiHeadAttention, 
    Input, GlobalAveragePooling1D, Conv1D
)
from tensorflow.keras.models import Model
import numpy as np

class PositionalEncoding(Layer):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.d_model = d_model
        self.max_len = max_len
        
    def get_angles(self, position, i):
        angles = 1 / tf.pow(10000., (2 * (i // 2)) / tf.cast(self.d_model, tf.float32))
        return position * angles

    def call(self, inputs):
        seq_len = tf.shape(inputs)[1]
        position = tf.range(seq_len, dtype=tf.float32)[:, tf.newaxis]
        i = tf.range(self.d_model, dtype=tf.float32)[tf.newaxis, :]
        angle_rads = self.get_angles(position, i)
        
        # apply sin to even indices, cos to odd
        sin_mask = tf.cast(tf.range(self.d_model) % 2, tf.float32)
        cos_mask = 1 - sin_mask
        
        pos_encoding = (tf.math.sin(angle_rads) * sin_mask + 
                       tf.math.cos(angle_rads) * cos_mask)
        pos_encoding = pos_encoding[tf.newaxis, :, :]
        
        return inputs + pos_encoding

class TransformerEncoder(Layer):
    def __init__(self, d_model, num_heads, dff, dropout_rate=0.1):
        super(TransformerEncoder, self).__init__()
        self.mha = MultiHeadAttention(num_heads=num_heads, key_dim=d_model)
        self.ffn = tf.keras.Sequential([
            Dense(dff, activation='relu'),
            Dense(d_model)
        ])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(dropout_rate)
        self.dropout2 = Dropout(dropout_rate)
        
    def call(self, inputs, training=False):
        attn_output = self.mha(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

def create_transformer_model(sequence_length=60, feature_dim=5, d_model=64, 
                           num_heads=4, num_layers=3, dff=128, dropout_rate=0.1):
    """Create Transformer-based time series prediction model"""
    
    # Inputs
    price_input = Input(shape=(sequence_length, 1), name='price_input')
    tech_input = Input(shape=(sequence_length, feature_dim-1), name='tech_input')
    sentiment_input = Input(shape=(5,), name='sentiment_input')  # Multi-day sentiment
    
    # Combine price and technical features
    combined_features = tf.keras.layers.Concatenate(axis=-1)([price_input, tech_input])
    
    # Initial projection
    x = Dense(d_model)(combined_features)
    x = PositionalEncoding(d_model)(x)
    x = Dropout(dropout_rate)(x)
    
    # Transformer encoder layers
    for _ in range(num_layers):
        x = TransformerEncoder(d_model, num_heads, dff, dropout_rate)(x)
    
    # Global pooling and dense layers
    x = GlobalAveragePooling1D()(x)
    
    # Add sentiment features
    sentiment_dense = Dense(16, activation='relu')(sentiment_input)
    x = tf.keras.layers.Concatenate()([x, sentiment_dense])
    
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    
    # Multi-output: price prediction + uncertainty
    price_output = Dense(1, name='price_prediction')(x)
    uncertainty_output = Dense(1, activation='softplus', name='uncertainty')(x)
    
    model = Model(
        inputs=[price_input, tech_input, sentiment_input],
        outputs=[price_output, uncertainty_output]
    )
    
    return model

def create_hybrid_transformer_lstm(sequence_length=60, feature_dim=5):
    """Hybrid model combining Transformer and LSTM"""
    
    inputs = Input(shape=(sequence_length, feature_dim))
    
    # Transformer branch
    x1 = Dense(64)(inputs)
    x1 = PositionalEncoding(64)(x1)
    x1 = TransformerEncoder(64, 4, 128)(x1)
    x1 = GlobalAveragePooling1D()(x1)
    
    # LSTM branch  
    x2 = tf.keras.layers.LSTM(64, return_sequences=True)(inputs)
    x2 = tf.keras.layers.LSTM(32)(x2)
    
    # Combine
    combined = tf.keras.layers.Concatenate()([x1, x2])
    x = Dense(64, activation='relu')(combined)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    
    outputs = Dense(1)(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model
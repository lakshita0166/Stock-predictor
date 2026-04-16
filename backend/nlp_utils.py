# backend/nlp_utils.py - UPDATED
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import nltk
import spacy
from keras.models import Sequential, load_model
from keras.layers import Embedding, SpatialDropout1D, LSTM, Bidirectional, Dense
import joblib
import os
import re
from nltk.sentiment import SentimentIntensityAnalyzer
import requests
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Download required NLTK data
try:
    nltk.data.find('vader_lexicon')
    nltk.data.find('punkt')
except:
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('punkt', quiet=True)

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("⚠️ spaCy model not found. Using basic tokenizer.")
    nlp = None

# Initialize sentiment analyzers
sia = SentimentIntensityAnalyzer()

# Financial BERT setup
_finbert_tokenizer = None
_finbert_model = None

def initialize_finbert():
    """Initialize Financial BERT model"""
    global _finbert_tokenizer, _finbert_model
    try:
        _finbert_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        _finbert_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
        print("✅ Financial BERT model loaded successfully")
    except Exception as e:
        print(f"⚠️ Could not load Financial BERT: {e}")
        _finbert_tokenizer = None
        _finbert_model = None

def get_sentiment_finbert(text):
    """Get sentiment using Financial BERT"""
    if _finbert_tokenizer is None or _finbert_model is None:
        return get_sentiment_fallback(text)
    
    try:
        # Tokenize and predict
        inputs = _finbert_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        outputs = _finbert_model(**inputs)
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # Convert to score between -1 and 1
        positive = predictions[0][2].item()  # positive class
        negative = predictions[0][0].item()  # negative class
        score = positive - negative
        
        return float(score)
        
    except Exception as e:
        print(f"Error in FinBERT sentiment: {e}")
        return get_sentiment_fallback(text)

def get_sentiment_fallback(text):
    """Fallback sentiment analysis using VADER"""
    if not text or not isinstance(text, str):
        return 0.0
    
    try:
        # Clean the text
        text = re.sub(r'http\S+', '', text)
        text = re.sub(r'[^\w\s]', '', text)
        text = text.strip()
        
        if len(text) < 3:
            return 0.0
            
        # VADER sentiment
        vader_scores = sia.polarity_scores(text)
        sentiment_score = vader_scores['compound']
        
        return float(sentiment_score)
        
    except Exception as e:
        print(f"Error in fallback sentiment analysis: {e}")
        return 0.0

def get_sentiment(sentence):
    """
    Main sentiment analysis function with Financial BERT fallback to VADER
    """
    # Try Financial BERT first
    if _finbert_model is not None:
        return get_sentiment_finbert(sentence)
    else:
        return get_sentiment_fallback(sentence)

# Initialize models
initialize_finbert()

# For testing
if __name__ == '__main__':
    test_texts = [
        "Apple reported strong earnings with 20% revenue growth",
        "The company faces regulatory challenges and declining sales",
        "Stable quarter with no major surprises expected"
    ]
    
    for text in test_texts:
        score = get_sentiment(text)
        method = "FinBERT" if _finbert_model else "VADER"
        print(f"Text: {text}")
        print(f"Sentiment ({method}): {score:.2f}")
        print("-" * 50)
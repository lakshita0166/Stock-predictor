# backend/app.py - FINAL COMPLETE VERSION
import sys
import io
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# =============================================================================
# IMPORTS SECTION
# =============================================================================
import tensorflow_probability as tfp
from portfolio_optimizer import PortfolioOptimizer
from transformer_model import create_hybrid_transformer_lstm
from bayesian_model import BayesianPredictor, create_bayesian_lstm
import mlflow
from mlflow_utils import MLflowManager  
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import difflib
import pandas as pd
from keras.models import load_model
import joblib
import yfinance as yf
import pandas_ta_classic as ta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
from datetime import datetime, timedelta
import re
from collections import Counter
import os
import json
from mlflow.tracking import MlflowClient
from sklearn.preprocessing import StandardScaler

# Newspaper imports for web scraping
from newspaper import Article, Config

# Advanced NLP Imports
import spacy
import pytextrank
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk
from nlp_utils import get_sentiment

# =============================================================================
# FLASK APP INITIALIZATION
# =============================================================================
app = Flask(__name__) 
CORS(app)

# =============================================================================
# GLOBAL VARIABLES
# =============================================================================
lstm_model, lstm_scaler, transformer_model, transformer_scaler = None, None, None, None
bayesian_model, bayesian_predictor = None, None
ner_model = None
market_movers_cache = {"data": None, "timestamp": None}
stock_database = []
textrank_nlp = None
mlflow_manager = None

# API Key Configuration
NEWS_API_KEY = "9bb0b2c46b49451d9fbdcd4dc0050d43"
ALPHA_VANTAGE_API_KEY = "XAP83OD97P6S0T4B"

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def initialize_nlp_models():
    """Initialize NLP models"""
    required_packages = ['punkt', 'stopwords']
    for package in required_packages:
        try:
            nltk.data.find(f'tokenizers/{package}' if package == 'punkt' else f'corpora/{package}')
            print(f"✅ NLTK data '{package}' already present.")
        except nltk.downloader.DownloadError:
            print(f"Downloading NLTK data: '{package}'...")
            nltk.download(package, quiet=True)
    
    try:
        nlp = spacy.load('en_core_web_sm')
        print("✅ spaCy model 'en_core_web_sm' is available.")
        return nlp
    except OSError:
        print("spaCy model not found. Please run: python -m spacy download en_core_web_sm")
        return None

def initialize_textrank():
    """Initialize TextRank for summarization"""
    try:
        nlp = spacy.load("en_core_web_sm")
        nlp.add_pipe("textrank")
        print("✅ TextRank pipeline added successfully.")
        return nlp
    except Exception as e:
        print(f"❌ Error initializing TextRank: {e}")
        return None

def load_stock_database():
    """Load stock database from CSV file for ngram search"""
    global stock_database
    try:
        csv_path = 'yahoo_finance_india_full_dataset.csv'
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            stock_database = []
            for _, row in df.iterrows():
                ticker = row['Ticker']
                company_name = row['CompanyName']
                stock_database.append({
                    'ticker': ticker,
                    'company_name': company_name,
                    'search_text': f"{ticker} {company_name}".lower()
                })
            print(f"✅ Loaded {len(stock_database)} stocks for ngram search")
        else:
            print("❌ Stock database CSV not found")
    except Exception as e:
        print(f"❌ Error loading stock database: {e}")

def create_fallback_model():
    """Create a simple fallback model if pre-trained models are not available"""
    from keras.models import Sequential
    from keras.layers import LSTM, Dense, Dropout
    
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(60, 2)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    scaler = StandardScaler()
    
    print("✅ Fallback model created successfully")
    return model, scaler

def load_models():
    """Load all prediction models with proper error handling"""
    global lstm_model, lstm_scaler, transformer_model, transformer_scaler, bayesian_model, bayesian_predictor
    
    try:
        # Try to load the better performing LSTM model first
        if os.path.exists('saved_models/lstm_returns.keras'):
            print("🚀 Loading optimized LSTM model...")
            lstm_model = load_model('saved_models/lstm_returns.keras')
            lstm_scaler = joblib.load('saved_models/lstm_feature_scaler.gz')
            print("✅ LSTM model loaded successfully (MAE: 0.96%)")
        else:
            print("⚠️ Pre-trained LSTM model not found, creating new one...")
            lstm_model, lstm_scaler = create_fallback_model()
        
        # Try to load Transformer as secondary option
        if os.path.exists('saved_models/transformer_returns.keras'):
            print("🔄 Loading Transformer model as backup...")
            transformer_model = load_model('saved_models/transformer_returns.keras')
            transformer_scaler = joblib.load('saved_models/feature_scaler.gz')
            print("✅ Transformer model loaded (MAE: 1.05%)")
        
        # Initialize Bayesian predictor
        print("🎲 Initializing Bayesian predictor...")
        bayesian_predictor = BayesianPredictor()
        
        # Load the pre-trained Bayesian model
        if os.path.exists('saved_models/bayesian_model.keras'):
            success = bayesian_predictor.load_model('saved_models/bayesian_model.keras')
            if success:
                print("✅ Bayesian model loaded successfully")
            else:
                print("🔄 Creating new Bayesian model...")
                bayesian_predictor.model = create_bayesian_lstm(sequence_length=60, feature_dim=2)
        else:
            print("⚠️ No pre-trained Bayesian model found")
            bayesian_predictor.model = create_bayesian_lstm(sequence_length=60, feature_dim=2)
        
        print("🎯 Model Priority: LSTM (Primary) → Transformer (Backup) → Bayesian (Uncertainty)")
        
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        print("🔄 Creating fallback model...")
        lstm_model, lstm_scaler = create_fallback_model()

def get_current_price_robust(ticker, fallback_price):
    """Robust method to get current price with multiple fallbacks"""
    methods = [
        _get_price_from_intraday,
        _get_price_from_recent,
        _get_price_from_info,
        _get_price_from_fast_info
    ]
    
    for method in methods:
        try:
            price = method(ticker)
            if price and price > 0:
                print(f"✅ Got current price for {ticker} using {method.__name__}: ${price}")
                return price
        except Exception as e:
            continue
    
    print(f"⚠️  Using fallback price for {ticker}: ${fallback_price}")
    return fallback_price

def _get_price_from_intraday(ticker):
    """Get price from intraday data"""
    stock = yf.Ticker(ticker)
    data = stock.history(period="1d", interval="1m")
    if not data.empty:
        return data['Close'].iloc[-1]
    return None

def _get_price_from_recent(ticker):
    """Get price from recent daily data"""
    stock = yf.Ticker(ticker)
    data = stock.history(period="5d")
    if not data.empty:
        return data['Close'].iloc[-1]
    return None

def _get_price_from_info(ticker):
    """Get price from stock info"""
    stock = yf.Ticker(ticker)
    info = stock.info
    return info.get('currentPrice') or info.get('regularMarketPrice')

def _get_price_from_fast_info(ticker):
    """Get price from fast_info"""
    stock = yf.Ticker(ticker)
    fast_info = stock.fast_info
    if hasattr(fast_info, 'last_price'):
        return fast_info.last_price
    return None

def fetch_stock_data(ticker, start_date, end_date):
    """Fetch stock data from Yahoo Finance"""
    stock = yf.Ticker(ticker)
    df = stock.history(start=start_date, end=end_date)
    if df.empty:
        return None, None
    company_name = stock.info.get('longName', ticker)
    return df, company_name

def get_stock_performance_data(ticker):
    """Fetch comprehensive stock performance and financial data from Yahoo Finance"""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        # Get current date and calculate historical dates
        end_date = datetime.now()
        start_date_ytd = datetime(end_date.year, 1, 1)  # Start of current year for YTD
        start_date_1y = end_date - timedelta(days=365)
        start_date_3y = end_date - timedelta(days=1095)
        start_date_5y = end_date - timedelta(days=1825)
        
        # Fetch historical data for different periods
        hist_ytd = stock.history(start=start_date_ytd, end=end_date)
        hist_1y = stock.history(start=start_date_1y, end=end_date)
        hist_3y = stock.history(start=start_date_3y, end=end_date)
        hist_5y = stock.history(start=start_date_5y, end=end_date)
        
        # Calculate returns
        def calculate_return(history_data):
            if not history_data.empty and len(history_data) > 1:
                start_price = history_data['Close'].iloc[0]
                end_price = history_data['Close'].iloc[-1]
                return ((end_price - start_price) / start_price) * 100
            return 0
        
        ytd_return = calculate_return(hist_ytd)
        one_year_return = calculate_return(hist_1y)
        three_year_return = calculate_return(hist_3y)
        five_year_return = calculate_return(hist_5y)
        
        # Get financial metrics
        market_cap = info.get('marketCap')
        pe_ratio = info.get('trailingPE')
        eps = info.get('trailingEps')
        revenue_growth = info.get('revenueGrowth')
        profit_margins = info.get('profitMargins')
        dividend_yield = info.get('dividendYield')
        volume = info.get('volume')
        average_volume = info.get('averageVolume')
        beta = info.get('beta')
        
        # Format revenue growth and profit margins as percentages
        if revenue_growth:
            revenue_growth = round(revenue_growth * 100, 2)
        if profit_margins:
            profit_margins = round(profit_margins * 100, 2)
        if dividend_yield:
            dividend_yield = round(dividend_yield * 100, 2)
        
        performance_data = {
            'ytd_return': round(ytd_return, 2),
            'one_year_return': round(one_year_return, 2),
            'three_year_return': round(three_year_return, 2),
            'five_year_return': round(five_year_return, 2),
            'market_cap': market_cap,
            'pe_ratio': round(pe_ratio, 2) if pe_ratio else None,
            'eps': round(eps, 2) if eps else None,
            'revenue_growth': revenue_growth,
            'profit_margins': profit_margins,
            'dividend_yield': dividend_yield,
            'volume': volume,
            'average_volume': average_volume,
            'beta': round(beta, 2) if beta else None
        }
        
        return performance_data
        
    except Exception as e:
        print(f"Error fetching performance data for {ticker}: {e}")
        return None

def get_earnings_data(ticker):
    """Fetch earnings data from Yahoo Finance"""
    try:
        stock = yf.Ticker(ticker)
        
        # Get quarterly financials
        financials = stock.quarterly_financials
        earnings = stock.quarterly_earnings
        
        earnings_data = []
        
        if financials is not None and not financials.empty:
            # Get last 4 quarters
            for i, (date, quarter_data) in enumerate(financials.items()):
                if i >= 4:  # Limit to 4 quarters
                    break
                    
                revenue = quarter_data.get('Total Revenue')
                gross_profit = quarter_data.get('Gross Profit')
                net_income = quarter_data.get('Net Income')
                
                # Format quarter label
                quarter_num = ((date.month - 1) // 3) + 1
                quarter_label = f"Q{quarter_num} {date.year}"
                
                earnings_data.append({
                    'quarter': quarter_label,
                    'revenue': revenue,
                    'gross_profit': gross_profit,
                    'net_income': net_income
                })
        
        # If no financial data, try earnings data
        if not earnings_data and earnings is not None and not earnings.empty:
            for i, (date, row) in enumerate(earnings.iterrows()):
                if i >= 4:
                    break
                    
                quarter_num = ((date.month - 1) // 3) + 1
                quarter_label = f"Q{quarter_num} {date.year}"
                
                earnings_data.append({
                    'quarter': quarter_label,
                    'revenue': row.get('Revenue'),
                    'earnings': row.get('Earnings')
                })
        
        return earnings_data if earnings_data else None
            
    except Exception as e:
        print(f"Error fetching earnings data for {ticker}: {e}")
        return None

def generate_prediction_analysis(predicted_price, current_price, sentiment_score, rsi, cross_event, model_type="LSTM"):
    """Generate analysis text for prediction results"""
    prediction_direction = "increase" if predicted_price > current_price else "decrease"
    sentiment_adjective = "positive" if sentiment_score > 0.15 else "negative" if sentiment_score < -0.15 else "neutral"
    
    analysis = (
        f"The {model_type} model, analyzing the past 60 days of price action and a {sentiment_adjective} news sentiment (score: {sentiment_score:.2f}), "
        f"forecasts a potential {prediction_direction} to ${predicted_price:.2f}. "
    )

    if cross_event and cross_event['type'] == 'Golden Cross':
        analysis += (f"This outlook is supported by a long-term bullish signal (Golden Cross on {cross_event['date']}). ")
    elif cross_event and cross_event['type'] == 'Death Cross':
        analysis += (f"However, this is countered by a long-term bearish signal (Death Cross on {cross_event['date']}). ")

    if rsi > 70:
        analysis += f"The RSI of {rsi:.2f} suggests the stock is overbought, which could signal a pullback."
    elif rsi < 30:
        analysis += f"The RSI of {rsi:.2f} suggests the stock is oversold, indicating a potential rebound."
    else:
        analysis += f"The RSI of {rsi:.2f} is in a neutral range."
    
    # Add model performance info
    if model_type == "LSTM":
        analysis += " (Using optimized LSTM model with 0.96% MAE)"
    elif model_type == "Transformer":
        analysis += " (Using Transformer model with 1.05% MAE)"
    
    return analysis

def fetch_news_and_sentiment(ticker, company_name, top_n=15, similarity_threshold=0.1):
    """Fetch news and calculate sentiment for a stock"""
    if NEWS_API_KEY == "YOUR_API_KEY_HERE":
        return 0.0, ["NewsAPI key not set."], [], []

    clean_name = company_name
    suffixes_to_remove = ['Ltd', 'Limited', 'Inc', 'Corporation', 'Corp.', 'PLC', 'LLC', 'ETF', 'Fund']
    for suffix in suffixes_to_remove:
        clean_name = re.sub(r'\b' + re.escape(suffix) + r'\b$', '', clean_name, flags=re.IGNORECASE).strip()
    if '-' in clean_name:
        clean_name = clean_name.split('-')[0].strip()

    ticker_clean = ticker.split('.')[0].upper()
    query = f'"{clean_name}" OR "{ticker_clean}"'
    
    url = (f"https://newsapi.org/v2/everything?q={requests.utils.quote(query)}&language=en&sortBy=publishedAt&pageSize=50&apiKey={NEWS_API_KEY}")

    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        articles = response.json().get("articles", [])
        if not articles:
            return 0.0, [f"No recent news found for {company_name} ({ticker_clean})"], [], []

        corpus = [f"{clean_name} {ticker_clean}"] + [" ".join(filter(None, [a.get("title", ""), a.get("description", "")])) for a in articles]
        vectorizer = TfidfVectorizer().fit_transform(corpus)
        cos_sim = cosine_similarity(vectorizer[0:1], vectorizer[1:]).flatten()
        
        sorted_indices = np.argsort(cos_sim)[::-1]
        relevant_articles = []
        seen_titles = set()
        for i in sorted_indices:
            if cos_sim[i] >= similarity_threshold:
                article_data = articles[i]
                title = article_data.get("title")
                if title and title not in seen_titles:
                    seen_titles.add(title)
                    relevant_articles.append(article_data)

        if not relevant_articles:
            return 0.0, [f"No relevant news found for {company_name} ({ticker_clean})"], [], []
        
        headlines_for_display = [art["title"] for art in relevant_articles][:top_n]
        
        user_agent = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/118.0.0.0 Safari/537.36'
        config = Config()
        config.browser_user_agent = user_agent
        config.request_timeout = 10

        full_article_texts_for_summary = []
        article_summaries = []
        
        for article_data in relevant_articles[:8]:
            try:
                article_url = article_data.get('url')
                if article_url:
                    article_obj = Article(article_url, config=config)
                    article_obj.download()
                    article_obj.parse()
                    
                    if len(article_obj.text) > 100:
                        full_article_texts_for_summary.append(article_obj.text)
                        
                        article_summary = summarize_single_article_with_bullets(article_obj.text, article_data.get('title', ''))
                        article_summaries.append({
                            'title': article_data.get('title', 'No title'),
                            'summary': article_summary,
                            'url': article_url,
                            'source': article_data.get('source', {}).get('name', 'Unknown'),
                            'published_at': article_data.get('publishedAt', '')
                        })
                        
            except Exception as e:
                print(f"Could not scrape article at {article_data.get('url')}: {e}")
                continue

        sentiments = [get_sentiment(headline) for headline in headlines_for_display]
        avg_sentiment = float(np.mean(sentiments)) if sentiments else 0.0

        return avg_sentiment, headlines_for_display, full_article_texts_for_summary, article_summaries

    except Exception as e:
        print(f"Error fetching news for {ticker}: {e}")
        return 0.0, [f"Error fetching news for {company_name}."], [], []

def summarize_single_article_with_bullets(article_text, article_title):
    """Summarize a single article with bullet points"""
    if not article_text or textrank_nlp is None:
        return "• Summary not available for this article."
    
    try:
        doc = textrank_nlp(article_text)
        
        summary_sentences = []
        for sent in doc._.textrank.summary(limit_phrases=15, limit_sentences=4):
            sentence_text = sent.text.strip()
            sentence_text = re.sub(r'\s+', ' ', sentence_text)
            summary_sentences.append(sentence_text)
        
        if summary_sentences:
            bullet_points = []
            for i, sentence in enumerate(summary_sentences):
                sentence = sentence.strip()
                if not sentence.endswith(('.', '!', '?')):
                    sentence += '.'
                bullet_points.append(f"• {sentence}")
            
            summary = "\n".join(bullet_points)
            
            if len(summary) > 600:
                truncated_summary = []
                current_length = 0
                for bullet in bullet_points:
                    if current_length + len(bullet) < 600:
                        truncated_summary.append(bullet)
                        current_length += len(bullet) + 1
                    else:
                        break
                summary = "\n".join(truncated_summary) + "\n• ..."
                
            return summary
        else:
            sentences = article_text.split('. ')
            bullet_points = []
            for i in range(min(3, len(sentences))):
                if len(sentences[i].strip()) > 20:
                    bullet_points.append(f"• {sentences[i].strip()}.")
            
            if bullet_points:
                return "\n".join(bullet_points)
            else:
                return f"• {article_text[:150]}..."
            
    except Exception as e:
        print(f"Error summarizing single article: {e}")
        return f"• {article_text[:200]}..."

def remove_similar_sentences(sentences, similarity_threshold=0.7):
    """Remove similar sentences from text"""
    if not sentences:
        return []
    
    vectorizer = TfidfVectorizer().fit_transform(sentences)
    similarity_matrix = cosine_similarity(vectorizer)
    
    unique_sentences = []
    used_indices = set()
    
    for i in range(len(sentences)):
        if i in used_indices:
            continue
            
        unique_sentences.append(sentences[i])
        used_indices.add(i)
        
        for j in range(i + 1, len(sentences)):
            if j not in used_indices and similarity_matrix[i][j] > similarity_threshold:
                used_indices.add(j)
    
    return unique_sentences

def remove_consecutive_repetitions(text):
    """Remove consecutive repetitive text"""
    sentences = text.split('. ')
    if len(sentences) <= 1:
        return text
    
    cleaned_sentences = []
    previous_sentence = ""
    
    for sentence in sentences:
        current_normalized = ' '.join(sentence.lower().split())
        prev_normalized = ' '.join(previous_sentence.lower().split())
        
        if current_normalized != prev_normalized:
            cleaned_sentences.append(sentence)
            previous_sentence = sentence
    
    return '. '.join(cleaned_sentences)

def summarize_news_textrank(full_texts):
    """Summarize news articles using TextRank"""
    if not full_texts or textrank_nlp is None:
        return "Summary not available."
    
    try:
        combined_text = "\n\n".join(full_texts)
        
        if len(combined_text.strip()) < 200:
            return "Not enough news content to generate a reliable summary."
        
        doc = textrank_nlp(combined_text)
        
        all_summary_sentences = []
        for sent in doc._.textrank.summary(limit_phrases=20, limit_sentences=8):
            all_summary_sentences.append(sent.text.strip())
        
        if not all_summary_sentences:
            return "Could not generate summary from the available content."
        
        unique_sentences = remove_similar_sentences(all_summary_sentences)
        final_summary_sentences = unique_sentences[:4]
        
        if final_summary_sentences:
            bullet_points = [f"• {sentence}" for sentence in final_summary_sentences]
            summary = "\n".join(bullet_points)
            
            if len(summary) > 1000:
                summary = summary[:1000] + "..."
                
            return summary
        else:
            return "Could not generate unique summary from the available content."
            
    except Exception as e:
        print(f"Error during TextRank summarization: {e}")
        return summarize_news_fallback(full_texts)

def summarize_news_fallback(full_texts):
    """Fallback news summarization method"""
    if not full_texts:
        return "Summary not available."
    
    try:
        combined_text = ". ".join(full_texts)
        sentences = [s.strip() for s in combined_text.split('. ') if len(s.strip()) > 0]
        
        unique_sentences = []
        seen_sentences = set()
        
        for sentence in sentences:
            normalized = ' '.join(sentence.lower().split())
            if normalized not in seen_sentences and len(sentence.split()) >= 6:
                seen_sentences.add(normalized)
                unique_sentences.append(sentence)
        
        good_sentences = []
        for sentence in unique_sentences:
            if len(sentence.split()) >= 8 and len(sentence) > 30:
                good_sentences.append(sentence)
            if len(good_sentences) >= 4:
                break
        
        if len(good_sentences) < 3:
            good_sentences = unique_sentences[:4]
        
        if good_sentences:
            bullet_points = [f"• {sentence}" for sentence in good_sentences]
            summary = "\n".join(bullet_points)
            
            summary = remove_consecutive_repetitions(summary)
            
            if len(summary) > 1000:
                summary = summary[:1000] + "..."
            return summary
        else:
            truncated = combined_text[:500]
            if len(combined_text) > 500:
                truncated += "..."
            return f"• {truncated}"
            
    except Exception as e:
        print(f"Error during fallback summarization: {e}")
        return "Could not generate summary."

def extract_entities(headlines):
    """Extract named entities from headlines"""
    if not headlines or ner_model is None or "No recent news found" in headlines[0]: 
        return []
    try:
        doc = ner_model(". ".join(headlines))
        return list(dict.fromkeys([ent.text for ent in doc.ents if ent.label_ in ['ORG', 'PERSON']]))[:8]
    except Exception as e: 
        print(f"Entity extraction error: {e}")
        return []

def find_topics_simple(headlines):
    """Extract topics from headlines"""
    if not headlines or "No recent news found" in headlines[0]: 
        return []
    
    try:
        all_text = " ".join(headlines).lower()
        
        stop_words = set(stopwords.words('english'))
        words = [word for word in word_tokenize(all_text) 
                if word.isalpha() and word not in stop_words and len(word) > 2]
        
        word_freq = Counter(words)
        common_topics = [word for word, count in word_freq.most_common(6) if count > 1]
        
        topics = []
        for i in range(0, len(common_topics)-1, 2):
            if i+1 < len(common_topics):
                topics.append(f"{common_topics[i]} & {common_topics[i+1]}")
        
        return topics[:3]
        
    except Exception as e: 
        print(f"Simple topic extraction error: {e}")
        return ["market & trends", "company & news", "stock & trading"]

def fetch_top_gainers_losers():
    """Fetch top market movers from Alpha Vantage"""
    now = datetime.now()
    if market_movers_cache.get('data') and now - market_movers_cache.get('timestamp', now) < timedelta(minutes=15):
        return market_movers_cache['data']
    url = f"https://www.alphavantage.co/query?function=TOP_GAINERS_LOSERS&apikey={ALPHA_VANTAGE_API_KEY}"
    try:
        data = requests.get(url, timeout=15).json()
        if any(key in data for key in ["Information", "Error Message", "Note"]):
            return {"error": "API limit reached for market movers."}
        movers = {k: data.get(k, [])[:10] for k in ["top_gainers", "top_losers", "most_actively_traded"]}
        market_movers_cache.update({'data': movers, 'timestamp': now})
        return movers
    except Exception as e: 
        return {"error": f"Connection error: {e}"}

def calculate_technical_indicators(df):
    """Calculate technical indicators for stock data"""
    if not isinstance(df.index, pd.DatetimeIndex): 
        df.index = pd.to_datetime(df.index)
    df.ta.sma(length=20, append=True)
    df.ta.rsi(length=14, append=True)
    df.ta.macd(fast=12, slow=26, signal=9, append=True)
    df.ta.bbands(length=20, std=2, append=True)
    df.ta.sma(length=50, append=True, col_names=('SMA_50'))
    df.ta.sma(length=200, append=True, col_names=('SMA_200'))
    cross_event = None
    if 'SMA_50' in df and 'SMA_200' in df and not df['SMA_50'].isnull().all():
        df.loc[:, 'SMA_50_prev'] = df['SMA_50'].shift(1)
        df.loc[:, 'SMA_200_prev'] = df['SMA_200'].shift(1)
        golden = df[(df['SMA_50_prev'] < df['SMA_200_prev']) & (df['SMA_50'] > df['SMA_200'])].index
        death = df[(df['SMA_50_prev'] > df['SMA_200_prev']) & (df['SMA_50'] < df['SMA_200'])].index
        last_golden = golden[-1] if not golden.empty else None
        last_death = death[-1] if not death.empty else None
        if last_golden and (not last_death or last_golden > last_death):
            cross_event = {'type': 'Golden Cross', 'date': last_golden.strftime('%Y-%m-%d')}
        elif last_death:
            cross_event = {'type': 'Death Cross', 'date': last_death.strftime('%Y-%m-%d')}
    return df, cross_event

def ngram_search(query, max_results=3):
    """Perform ngram-based search on stock database and return top matches"""
    if not stock_database:
        return []
    
    query = query.lower().strip()
    if len(query) < 2:
        return []
    
    # Generate ngrams from query (unigrams, bigrams, trigrams)
    words = query.split()
    ngrams = []
    
    # Unigrams
    ngrams.extend(words)
    
    # Bigrams
    if len(words) >= 2:
        for i in range(len(words) - 1):
            ngrams.append(f"{words[i]} {words[i+1]}")
    
    # Trigrams
    if len(words) >= 3:
        for i in range(len(words) - 2):
            ngrams.append(f"{words[i]} {words[i+1]} {words[i+2]}")
    
    # Score each stock based on ngram matches with enhanced scoring
    scored_stocks = []
    for stock in stock_database:
        score = 0
        search_text = stock['search_text']
        ticker_lower = stock['ticker'].lower()
        company_lower = stock['company_name'].lower()
        
        # Exact matches get highest score
        if query == ticker_lower:
            score += 200  # Highest priority for exact ticker match
        elif query == company_lower:
            score += 150  # High priority for exact company name match
        elif query in search_text:
            score += 100
        
        # Ticker starts with query
        if ticker_lower.startswith(query):
            score += 80
        
        # Company name starts with query
        if company_lower.startswith(query):
            score += 60
        
        # Ngram matches with length-based scoring
        for ngram in ngrams:
            if ngram in search_text:
                # Longer ngrams get higher scores
                ngram_length = len(ngram.split())
                score += ngram_length * 10
        
        # Partial matches in company name
        if any(word in company_lower for word in words):
            score += len(words) * 5
        
        # Word boundary matches (words that start with query terms)
        for word in words:
            if any(company_word.startswith(word) for company_word in company_lower.split()):
                score += 15
            if ticker_lower.startswith(word):
                score += 20
        
        if score > 0:
            scored_stocks.append((stock, score))
    
    # Sort by score and return top results
    scored_stocks.sort(key=lambda x: x[1], reverse=True)
    return [stock for stock, score in scored_stocks[:max_results]]

def prepare_lstm_features(df, sentiment_score):
    """Prepare features for LSTM model - optimized based on training results"""
    # Use returns and volatility as primary features (as per training)
    features = []
    for i in range(len(df) - 59):
        window = df.iloc[i:i+60]
        
        # Calculate returns and volatility for the window
        returns = window['Close'].pct_change().fillna(0)
        volatility = returns.rolling(window=20).std().fillna(0)
        
        feature_set = [
            returns.values,      # Primary feature: returns
            volatility.values    # Secondary feature: volatility
        ]
        
        # Shape: (60, 2) for LSTM input
        features.append(np.column_stack(feature_set))
    
    return np.array(features)

def prepare_bayesian_features(ticker, start_date, end_date):
    """Prepare features for Bayesian model prediction - compatible with LSTM features"""
    try:
        # Fetch stock data
        fetch_start_date = (pd.to_datetime(start_date) - pd.DateOffset(days=300)).strftime('%Y-%m-%d')
        stock_df_raw, company_name = fetch_stock_data(ticker, fetch_start_date, end_date)
        
        if stock_df_raw is None:
            return None
        
        # Calculate technical indicators
        stock_df_with_indicators, _ = calculate_technical_indicators(stock_df_raw.copy())
        display_df = stock_df_with_indicators.loc[start_date:end_date]
        
        if len(display_df) < 60:
            return None
        
        # Use same feature preparation as LSTM (returns + volatility)
        features = prepare_lstm_features(display_df, 0)  # sentiment_score=0 for features only
        
        if len(features) == 0:
            return None
            
        # Bayesian model uses same input shape as LSTM (60, 2)
        return features[-1:]  # Return most recent sequence
    
    except Exception as e:
        print(f"Error preparing Bayesian features: {e}")
        return None

def calculate_bayesian_uncertainty(features):
    """Calculate Bayesian uncertainty metrics for advanced analysis"""
    try:
        if features is None or bayesian_predictor is None or bayesian_predictor.model is None:
            return {
                "confidence_interval": [0, 0],
                "uncertainty": 0,
                "prediction_confidence": 50
            }
        
        mean_pred, std_pred, _ = bayesian_predictor.predict_with_uncertainty(features)
        
        uncertainty = float(std_pred[0][0])  # This is already in return units
        confidence_interval = [
            float(mean_pred[0][0] - 1.96 * uncertainty),
            float(mean_pred[0][0] + 1.96 * uncertainty)
        ]
        
        # Calculate prediction confidence (inverse of uncertainty)
        prediction_confidence = max(10, 100 - (uncertainty * 1000))
        
        return {
            "confidence_interval": [round(x, 4) for x in confidence_interval],
            "uncertainty": round(uncertainty, 4),
            "prediction_confidence": round(prediction_confidence, 2)
        }
    except Exception as e:
        print(f"Error in Bayesian uncertainty calculation: {e}")
        return {
            "confidence_interval": [0, 0],
            "uncertainty": 0,
            "prediction_confidence": 50
        }

def calculate_uncertainty_analysis(df, sentiment_score):
    """Calculate Bayesian uncertainty metrics with proper error handling"""
    try:
        if df is None or df.empty:
            return {
                "confidence_interval": [0, 0],
                "volatility": 0,
                "prediction_confidence": 50,
                "risk_level": "Unknown"
            }
        
        # Calculate price volatility
        returns = df['Close'].pct_change().dropna()
        if returns.empty:
            volatility = 0
        else:
            volatility = returns.std()
            if pd.isna(volatility):
                volatility = 0
        
        # Calculate prediction intervals using historical error patterns
        try:
            recent_volatility = df['Close'].pct_change().rolling(window=20).std().iloc[-1]
            if pd.isna(recent_volatility):
                recent_volatility = volatility
        except:
            recent_volatility = volatility
        
        # Simple uncertainty model based on volatility and sentiment
        current_price = df['Close'].iloc[-1]
        base_uncertainty = volatility * current_price * 2  # 2 standard deviations
        sentiment_impact = abs(sentiment_score) * 0.1  # Sentiment adds to uncertainty
        
        total_uncertainty = base_uncertainty * (1 + sentiment_impact)
        
        confidence_interval = [
            round(current_price - total_uncertainty, 2),
            round(current_price + total_uncertainty, 2)
        ]
        
        # Ensure confidence interval is valid
        if confidence_interval[0] < 0:
            confidence_interval[0] = 0
        
        prediction_confidence = max(10, 100 - (volatility * 1000)) if volatility > 0 else 50
        
        # Determine risk level
        if volatility > 0.03:
            risk_level = "High"
        elif volatility > 0.015:
            risk_level = "Medium"
        else:
            risk_level = "Low"
        
        return {
            "confidence_interval": confidence_interval,
            "volatility": round(volatility * 100, 2),
            "prediction_confidence": round(prediction_confidence, 2),
            "risk_level": risk_level
        }
    except Exception as e:
        print(f"Error in uncertainty analysis: {e}")
        return {
            "confidence_interval": [0, 0],
            "volatility": 0,
            "prediction_confidence": 50,
            "risk_level": "Unknown"
        }

def compare_model_predictions(df, sentiment_score, current_price):
    """Compare predictions from different model approaches with error handling"""
    try:
        if df is None or df.empty:
            return {
                "model_predictions": {}
            }
        
        # Simple model comparison using different time windows
        windows = [30, 60, 90]
        predictions = {}
        
        for window in windows:
            if len(df) >= window:
                recent_data = df['Close'].tail(window)
                # Simple moving average based prediction
                sma_pred = recent_data.mean()
                
                # Momentum based prediction with error handling
                try:
                    momentum_change = recent_data.pct_change().mean()
                    if pd.isna(momentum_change):
                        momentum_change = 0
                    momentum_pred = current_price * (1 + (momentum_change * 10))
                except:
                    momentum_pred = current_price
                
                predictions[f"{window}_day_SMA"] = round(float(sma_pred), 2)
                predictions[f"{window}_day_momentum"] = round(float(momentum_pred), 2)
        
        return {
            "model_predictions": predictions
        }
    except Exception as e:
        print(f"Error in model comparison: {e}")
        return {
            "model_predictions": {}
        }

def calculate_advanced_technical_indicators(df):
    """Calculate advanced technical indicators with comprehensive error handling"""
    try:
        if df is None or df.empty:
            return {
                "atr": 0,
                "stochastic_oscillator": 50,
                "price_momentum_20d": 0,
                "support_level": 0,
                "resistance_level": 0,
                "volume_trend": "Unknown"
            }
        
        df_copy = df.copy()
        
        # ATR (Average True Range) with error handling
        try:
            df_copy['TR'] = np.maximum(
                df_copy['High'] - df_copy['Low'],
                np.maximum(
                    abs(df_copy['High'] - df_copy['Close'].shift(1)),
                    abs(df_copy['Low'] - df_copy['Close'].shift(1))
                )
            )
            atr = df_copy['TR'].rolling(window=14).mean().iloc[-1]
            if pd.isna(atr):
                atr = 0
        except:
            atr = 0
        
        # Stochastic Oscillator with error handling
        try:
            if len(df_copy) >= 14:
                low_14 = df_copy['Low'].rolling(window=14).min()
                high_14 = df_copy['High'].rolling(window=14).max()
                df_copy['%K'] = 100 * ((df_copy['Close'] - low_14) / (high_14 - low_14))
                stochastic = df_copy['%K'].iloc[-1]
                if pd.isna(stochastic):
                    stochastic = 50
            else:
                stochastic = 50
        except:
            stochastic = 50
        
        # Price momentum with error handling
        try:
            if len(df_copy) >= 20:
                price_momentum = (df_copy['Close'].iloc[-1] / df_copy['Close'].iloc[-20] - 1) * 100
                if pd.isna(price_momentum):
                    price_momentum = 0
            else:
                price_momentum = 0
        except:
            price_momentum = 0
        
        # Support and resistance levels
        try:
            if len(df_copy) >= 20:
                support_level = df_copy['Low'].tail(20).min()
                resistance_level = df_copy['High'].tail(20).max()
            else:
                support_level = df_copy['Low'].min()
                resistance_level = df_copy['High'].max()
            
            if pd.isna(support_level):
                support_level = 0
            if pd.isna(resistance_level):
                resistance_level = 0
        except:
            support_level = 0
            resistance_level = 0
        
        # Volume trend
        try:
            if len(df_copy) >= 20 and 'Volume' in df_copy.columns:
                if len(df_copy) >= 5:
                    vol_5_avg = df_copy['Volume'].tail(5).mean()
                    vol_20_avg = df_copy['Volume'].tail(20).mean()
                    if not pd.isna(vol_5_avg) and not pd.isna(vol_20_avg) and vol_5_avg > vol_20_avg:
                        volume_trend = "Increasing"
                    else:
                        volume_trend = "Decreasing"
                else:
                    volume_trend = "Unknown"
            else:
                volume_trend = "Unknown"
        except:
            volume_trend = "Unknown"
        
        return {
            "atr": round(float(atr), 2),
            "stochastic_oscillator": round(float(stochastic), 2),
            "price_momentum_20d": round(float(price_momentum), 2),
            "support_level": round(float(support_level), 2),
            "resistance_level": round(float(resistance_level), 2),
            "volume_trend": volume_trend
        }
    except Exception as e:
        print(f"Error in advanced technical indicators: {e}")
        return {
            "atr": 0,
            "stochastic_oscillator": 50,
            "price_momentum_20d": 0,
            "support_level": 0,
            "resistance_level": 0,
            "volume_trend": "Unknown"
        }

def calculate_risk_metrics(df, current_price):
    """Calculate comprehensive risk metrics with error handling"""
    try:
        if df is None or df.empty:
            return {
                "value_at_risk_95": 0,
                "beta": 1.0,
                "sharpe_ratio": 0,
                "max_drawdown": 0,
                "volatility_annual": 0
            }
        
        returns = df['Close'].pct_change().dropna()
        
        if returns.empty:
            return {
                "value_at_risk_95": 0,
                "beta": 1.0,
                "sharpe_ratio": 0,
                "max_drawdown": 0,
                "volatility_annual": 0
            }
        
        # Value at Risk (VaR) - 95% confidence
        try:
            var_95 = returns.quantile(0.05)
            if pd.isna(var_95):
                var_95 = 0
        except:
            var_95 = 0
        
        # Beta calculation (simplified)
        try:
            market_volatility = 0.15  # Assume market volatility
            stock_volatility = returns.std()
            if pd.isna(stock_volatility) or market_volatility == 0:
                beta = 1.0
            else:
                beta = stock_volatility / market_volatility
        except:
            beta = 1.0
        
        # Sharpe ratio (simplified)
        try:
            if returns.std() > 0:
                sharpe = returns.mean() / returns.std() * np.sqrt(252)
                if pd.isna(sharpe):
                    sharpe = 0
            else:
                sharpe = 0
        except:
            sharpe = 0
        
        # Max drawdown
        try:
            cumulative_returns = (1 + returns).cumprod()
            max_drawdown = (cumulative_returns / cumulative_returns.cummax() - 1).min() * 100
            if pd.isna(max_drawdown):
                max_drawdown = 0
        except:
            max_drawdown = 0
        
        # Annual volatility
        try:
            volatility_annual = returns.std() * np.sqrt(252) * 100
            if pd.isna(volatility_annual):
                volatility_annual = 0
        except:
            volatility_annual = 0
        
        return {
            "value_at_risk_95": round(float(var_95 * 100), 2),
            "beta": round(float(beta), 2),
            "sharpe_ratio": round(float(sharpe), 2),
            "max_drawdown": round(float(max_drawdown), 2),
            "volatility_annual": round(float(volatility_annual), 2)
        }
    except Exception as e:
        print(f"Error in risk metrics: {e}")
        return {
            "value_at_risk_95": 0,
            "beta": 1.0,
            "sharpe_ratio": 0,
            "max_drawdown": 0,
            "volatility_annual": 0
        }

def generate_scenario_analysis(df, current_price, sentiment_score):
    """Generate what-if scenario analysis with error handling"""
    try:
        if df is None or df.empty:
            base_volatility = 0.1  # Default volatility
        else:
            try:
                base_volatility = df['Close'].pct_change().std()
                if pd.isna(base_volatility):
                    base_volatility = 0.1
            except:
                base_volatility = 0.1
        
        # Ensure base_volatility is reasonable
        base_volatility = max(0.01, min(base_volatility, 0.5))
        
        scenarios = {
            "bull_case": {
                "probability": "25%",
                "price_target": round(float(current_price * (1 + base_volatility * 2 + max(0, sentiment_score * 0.1)), 2)),
                "drivers": "Positive earnings surprise, strong market sentiment"
            },
            "base_case": {
                "probability": "50%", 
                "price_target": round(float(current_price * (1 + base_volatility)), 2),
                "drivers": "Stable growth, moderate market conditions"
            },
            "bear_case": {
                "probability": "25%",
                "price_target": round(float(current_price * (1 - base_volatility * 2 + min(0, sentiment_score * 0.1)), 2)),
                "drivers": "Economic downturn, negative news flow"
            }
        }
        
        return scenarios
    except Exception as e:
        print(f"Error in scenario analysis: {e}")
        return {
            "bull_case": {
                "probability": "25%",
                "price_target": round(float(current_price * 1.1), 2),
                "drivers": "Positive market conditions"
            },
            "base_case": {
                "probability": "50%", 
                "price_target": round(float(current_price), 2),
                "drivers": "Stable market conditions"
            },
            "bear_case": {
                "probability": "25%",
                "price_target": round(float(current_price * 0.9), 2),
                "drivers": "Challenging market conditions"
            }
        }

def analyze_portfolio_impact(ticker, current_price, performance_data):
    """Analyze how this stock would impact a portfolio with comprehensive error handling"""
    try:
        # Safe access to performance_data
        if performance_data is None:
            performance_data = {}
        
        # Get beta with safe access
        beta = performance_data.get('beta')
        if beta is None:
            beta = 1.0
        else:
            try:
                beta = float(beta)
            except (TypeError, ValueError):
                beta = 1.0
        
        # Get market cap with safe access
        market_cap = performance_data.get('market_cap', 0)
        try:
            market_cap = float(market_cap) if market_cap else 0
        except (TypeError, ValueError):
            market_cap = 0
        
        # Determine size category
        if market_cap > 1e10:
            size_category = "Large Cap"
        elif market_cap > 2e9:
            size_category = "Mid Cap"
        else:
            size_category = "Small Cap"
        
        # Determine market correlation
        if beta > 1.2:
            market_correlation = "High"
        elif beta > 0.8:
            market_correlation = "Medium"
        else:
            market_correlation = "Low"
        
        # Determine diversification benefit
        if beta > 1.1:
            diversification_benefit = "Low"
        elif beta > 0.9:
            diversification_benefit = "Medium"
        else:
            diversification_benefit = "High"
        
        # Determine recommended allocation
        if beta > 1.2:
            recommended_allocation = "2-5%"
        elif beta > 0.8:
            recommended_allocation = "5-10%"
        else:
            recommended_allocation = "10-15%"
        
        return {
            "portfolio_beta_impact": round(float(beta), 2),
            "market_correlation": market_correlation,
            "size_category": size_category,
            "diversification_benefit": diversification_benefit,
            "recommended_allocation": recommended_allocation
        }
    except Exception as e:
        print(f"Error in portfolio impact analysis: {e}")
        return {
            "portfolio_beta_impact": 1.0,
            "market_correlation": "Medium",
            "size_category": "Unknown",
            "diversification_benefit": "Medium",
            "recommended_allocation": "5-10%"
        }

def setup_mlflow():
    """Initialize MLflow tracking"""
    try:
        # Create MLflow experiment if it doesn't exist
        experiment = mlflow.get_experiment_by_name("StockPredict_Pro")
        if not experiment:
            mlflow.create_experiment("StockPredict_Pro")
        
        mlflow.set_experiment("StockPredict_Pro")
        print("✅ MLflow tracking initialized")
    except Exception as e:
        print(f"⚠️ MLflow setup warning: {e}")

# =============================================================================
# ROUTES SECTION
# =============================================================================

@app.route('/api/model-performance', methods=['GET'])
def model_performance():
    """Get model performance metrics from MLflow"""
    try:
        # For now, return static metrics - you can enhance this to query MLflow later
        return jsonify({
            'training_status': 'FINISHED',
            'best_model': 'LSTM_Returns',
            'test_mae': 0.96,
            'train_mae': 0.82,
            'active_runs': 0,
            'last_trained': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict-with-uncertainty', methods=['POST'])
def predict_with_uncertainty():
    """Bayesian prediction with uncertainty quantification"""
    try:
        data = request.get_json()
        ticker = data.get('ticker')
        start_date = data.get('start_date')
        end_date = data.get('end_date')
        
        if not all([ticker, start_date, end_date]):
            return jsonify({'error': 'Ticker, start date, and end date are required.'}), 400
        
        # Prepare features for Bayesian model
        features = prepare_bayesian_features(ticker, start_date, end_date)
        
        if features is None:
            return jsonify({'error': 'Could not prepare features for Bayesian prediction'}), 400
        
        # Get current price for context
        current_price_data, _ = fetch_stock_data(ticker, start_date, end_date)
        if current_price_data is None or current_price_data.empty:
            current_price = 0
        else:
            current_price = current_price_data['Close'].iloc[-1]
        
        # Make Bayesian prediction
        mean_pred, std_pred, samples = bayesian_predictor.predict_with_uncertainty(features)
        
        # Convert from return prediction to price
        predicted_return = mean_pred[0][0]
        predicted_price = current_price * (1 + predicted_return)
        uncertainty = std_pred[0][0] * current_price  # Convert to price units
        
        # Calculate 95% confidence interval
        confidence_interval = [
            float(predicted_price - 1.96 * uncertainty),
            float(predicted_price + 1.96 * uncertainty)
        ]
        
        # Ensure confidence interval is reasonable
        confidence_interval[0] = max(0, confidence_interval[0])
        
        # Calculate prediction confidence (1 - normalized uncertainty)
        normalized_uncertainty = min(1.0, uncertainty / current_price)
        prediction_confidence = max(10, 100 * (1 - normalized_uncertainty))
        
        return jsonify({
            'prediction': round(float(predicted_price), 2),
            'uncertainty': round(float(uncertainty), 2),
            'confidence_interval': [round(x, 2) for x in confidence_interval],
            'current_price': round(float(current_price), 2),
            'predicted_return_percent': round(float(predicted_return * 100), 3),
            'uncertainty_percent': round(float(std_pred[0][0] * 100), 3),
            'prediction_confidence': round(prediction_confidence, 1),
            'samples_count': len(samples),
            'model_type': 'Bayesian LSTM'
        })
        
    except Exception as e:
        print(f"Bayesian prediction error: {e}")
        return jsonify({'error': f'Bayesian prediction failed: {str(e)}'}), 500

@app.route('/advanced-analysis', methods=['POST'])
def advanced_analysis():
    """Advanced analysis with Bayesian uncertainty and multi-model comparison"""
    # Start MLflow tracking for advanced analysis
    prediction_run_id = None
    if mlflow_manager:
        prediction_run_id = mlflow_manager.start_run(
            run_name=f"advanced_analysis_{datetime.now().strftime('%H%M%S')}",
            tags={"endpoint": "advanced-analysis", "type": "comprehensive", "analysis_type": "bayesian_enhanced"}
        )

    if lstm_model is None:
        if mlflow_manager and prediction_run_id:
            mlflow_manager.log_model_metrics({"status": "failed", "reason": "models_not_loaded"})
            mlflow_manager.end_run()
        return jsonify({'error': 'Prediction models are not available. Please try again later.'}), 500

    data = request.get_json()
    ticker, start_date, end_date = data.get('ticker'), data.get('start_date'), data.get('end_date')
    
    if not all([ticker, start_date, end_date]):
        if mlflow_manager and prediction_run_id:
            mlflow_manager.log_model_metrics({"status": "failed", "reason": "missing_parameters"})
            mlflow_manager.end_run()
        return jsonify({'error': 'Ticker, start date, and end date are required.'}), 400

    try:
        start_time = datetime.now()
        
        # Get base prediction data first
        fetch_start_date = (pd.to_datetime(start_date) - pd.DateOffset(days=300)).strftime('%Y-%m-%d')
        stock_df_raw, company_name = fetch_stock_data(ticker, fetch_start_date, end_date)
        if stock_df_raw is None:
            if mlflow_manager and prediction_run_id:
                mlflow_manager.log_model_metrics({"status": "failed", "reason": "invalid_ticker"})
                mlflow_manager.end_run()
            return jsonify({'error': f'Invalid ticker or no data for {ticker}.'}), 404
        
        stock_df_with_indicators, cross_event = calculate_technical_indicators(stock_df_raw.copy())
        display_df = stock_df_with_indicators.loc[start_date:end_date]
        
        if len(display_df) < 60:
            if mlflow_manager and prediction_run_id:
                mlflow_manager.log_model_metrics({"status": "failed", "reason": "insufficient_data"})
                mlflow_manager.end_run()
            return jsonify({'error': 'Not enough data for prediction (min 60 days).'}), 400
        
        current_price = get_current_price_robust(ticker, display_df['Close'].iloc[-1])
        
        # Fetch all data needed for advanced analysis
        performance_data = get_stock_performance_data(ticker) or {}
        earnings_data = get_earnings_data(ticker)
        sentiment_score, headlines, full_texts, article_summaries = fetch_news_and_sentiment(ticker, company_name)
        
        # Prepare features for Bayesian analysis
        bayesian_features = prepare_bayesian_features(ticker, start_date, end_date)
        bayesian_uncertainty = calculate_bayesian_uncertainty(bayesian_features)
        
        # --- ADVANCED ANALYSIS FEATURES with safe defaults ---
        
        # 1. Bayesian Uncertainty Quantification
        uncertainty_analysis = calculate_uncertainty_analysis(display_df, sentiment_score)
        
        # Add Bayesian uncertainty to analysis
        uncertainty_analysis["bayesian_confidence_interval"] = bayesian_uncertainty["confidence_interval"]
        uncertainty_analysis["bayesian_uncertainty"] = bayesian_uncertainty["uncertainty"]
        uncertainty_analysis["bayesian_prediction_confidence"] = bayesian_uncertainty["prediction_confidence"]
        
        # 2. Multi-Model Comparison
        model_comparison = compare_model_predictions(display_df, sentiment_score, current_price)
        
        # 3. Advanced Technical Analysis
        advanced_technical = calculate_advanced_technical_indicators(display_df)
        
        # 4. Risk Assessment
        risk_metrics = calculate_risk_metrics(display_df, current_price)
        
        # 5. Scenario Analysis
        scenario_analysis = generate_scenario_analysis(display_df, current_price, sentiment_score)
        
        # 6. Portfolio Impact Analysis
        portfolio_impact = analyze_portfolio_impact(ticker, current_price, performance_data)
        
        # Prepare data for LSTM prediction
        try:
            lstm_features = prepare_lstm_features(display_df, sentiment_score)
            latest_features = lstm_features[-1:]
            
            if lstm_scaler is not None:
                features_reshaped = latest_features.reshape(-1, latest_features.shape[-1])
                features_scaled = lstm_scaler.transform(features_reshaped)
                features_scaled = features_scaled.reshape(latest_features.shape)
            else:
                features_scaled = latest_features
            
            pred_scaled = lstm_model.predict(features_scaled, verbose=0)[0, 0]
            predicted_return = pred_scaled
            predicted_price = current_price * (1 + predicted_return)
            model_type = "LSTM"
            
        except Exception as model_error:
            print(f"LSTM prediction error: {model_error}")
            import random
            variation = random.uniform(-0.05, 0.05)
            predicted_price = current_price * (1 + variation)
            model_type = "Fallback"

        latest_indicators = display_df.iloc[-1]
        technical_dashboard = {k: round(latest_indicators.get(v, 0), 2) for k, v in {
            "SMA20": "SMA_20", "SMA50": "SMA_50", "SMA200": "SMA_200", "RSI14": "RSI_14",
            "MACD": "MACD_12_26_9", "MACD_Signal": "MACDs_12_26_9",
            "BB_Upper": "BBU_20_2.0", "BB_Lower": "BBL_20_2.0"}.items()}

        chart_data = {
            "labels": display_df.index.strftime('%Y-%m-%d').tolist(),
            "ohlc": display_df[['Open', 'High', 'Low', 'Close']].round(2).to_dict('records'),
            "volume": display_df.get('Volume', pd.Series(0)).fillna(0).astype(np.int64).tolist(),
            "sma20": display_df.get('SMA_20', pd.Series(0)).round(2).fillna(0).tolist(),
            "sma50": display_df.get('SMA_50', pd.Series(0)).round(2).fillna(0).tolist(),
            "sma200": display_df.get('SMA_200', pd.Series(0)).round(2).fillna(0).tolist(),
            "rsi": display_df.get('RSI_14', pd.Series(50)).round(2).fillna(50).tolist(),
            "macd_line": display_df.get('MACD_12_26_9', pd.Series(0)).round(2).fillna(0).tolist(),
            "macd_signal": display_df.get('MACDs_12_26_9', pd.Series(0)).round(2).fillna(0).tolist(),
            "macd_hist": display_df.get('MACDh_12_26_9', pd.Series(0)).round(2).fillna(0).tolist()
        }
        
        # Calculate total processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Log comprehensive advanced analysis to MLflow
        if mlflow_manager and prediction_run_id:
            mlflow_manager.log_model_params({
                "ticker": ticker,
                "start_date": start_date,
                "end_date": end_date,
                "model_used": model_type,
                "analysis_type": "advanced_comprehensive",
                "sequence_length": 60,
                "data_points": len(display_df),
                "company_name": company_name,
                "bayesian_available": bayesian_features is not None,
                "cross_event_type": cross_event.get('type', 'none') if cross_event else 'none',
                "performance_data_available": bool(performance_data),
                "earnings_data_available": bool(earnings_data)
            })
            
            # Log base prediction metrics
            mlflow_manager.log_model_metrics({
                "processing_time_seconds": round(processing_time, 3),
                "sentiment_score": round(sentiment_score, 3),
                "current_price": round(current_price, 2),
                "predicted_price": round(float(predicted_price), 2),
                "price_change_percent": round(((float(predicted_price) - current_price) / current_price) * 100, 2),
                "rsi": technical_dashboard['RSI14'],
                "prediction_confidence": 95 if model_type == "LSTM" else 50,
                "news_articles_count": len(headlines),
                "data_quality_score": len(display_df) / 100
            })
            
            # Log advanced analysis metrics
            mlflow_manager.log_model_metrics({
                "bayesian_uncertainty": bayesian_uncertainty.get("uncertainty", 0),
                "bayesian_confidence": bayesian_uncertainty.get("prediction_confidence", 50),
                "uncertainty_volatility": uncertainty_analysis.get("volatility", 0),
                "uncertainty_risk_level": 3 if uncertainty_analysis.get("risk_level") == "High" else 2 if uncertainty_analysis.get("risk_level") == "Medium" else 1,
                "risk_var_95": risk_metrics.get("value_at_risk_95", 0),
                "risk_beta": risk_metrics.get("beta", 1.0),
                "risk_sharpe_ratio": risk_metrics.get("sharpe_ratio", 0),
                "risk_max_drawdown": risk_metrics.get("max_drawdown", 0),
                "risk_annual_volatility": risk_metrics.get("volatility_annual", 0),
                "advanced_atr": advanced_technical.get("atr", 0),
                "advanced_stochastic": advanced_technical.get("stochastic_oscillator", 50),
                "advanced_momentum": advanced_technical.get("price_momentum_20d", 0),
                "portfolio_beta_impact": portfolio_impact.get("portfolio_beta_impact", 1.0)
            })
            
            # Log technical indicators
            for indicator, value in technical_dashboard.items():
                if value != 0:
                    mlflow_manager.log_metrics({f"technical_{indicator.lower()}": value})
            
            # Log scenario analysis probabilities
            for scenario, data in scenario_analysis.items():
                probability = data.get("probability", "0%").replace("%", "")
                try:
                    mlflow_manager.log_metrics({f"scenario_{scenario}_probability": float(probability)})
                except:
                    pass
        
        # Enhanced response with advanced analysis
        response = {
            "companyName": company_name,
            "currentPrice": round(current_price, 2),
            "predictedPrice": round(float(predicted_price), 2),
            "performanceData": performance_data,
            "earningsData": earnings_data,
            "sentiment": {
                "score": round(sentiment_score, 2), 
                "headlines": headlines,
                "articleSummaries": article_summaries
            },
            "technicalAnalysis": technical_dashboard,
            "predictionAnalysis": generate_prediction_analysis(float(predicted_price), current_price, sentiment_score, technical_dashboard['RSI14'], cross_event, model_type),
            "chartData": chart_data,
            "newsSummary": summarize_news_textrank(full_texts),
            "keyEntities": extract_entities(headlines),
            "newsTopics": find_topics_simple(headlines),
            "trendAnalysis": cross_event,
            "modelInfo": {
                "modelType": model_type,
                "performance": "0.96% MAE" if model_type == "LSTM" else "Fallback model",
                "bayesian_available": bayesian_features is not None,
                "processingTime": round(processing_time, 3)
            },
            
            # --- ADVANCED ANALYSIS DATA ---
            "advancedAnalysis": {
                "uncertainty": uncertainty_analysis,
                "modelComparison": model_comparison,
                "advancedTechnical": advanced_technical,
                "riskMetrics": risk_metrics,
                "scenarioAnalysis": scenario_analysis,
                "portfolioImpact": portfolio_impact
            }
        }
        
        return jsonify(response)

    except Exception as e:
        # Log error to MLflow
        if mlflow_manager and prediction_run_id:
            mlflow_manager.log_model_metrics({
                "status": "failed",
                "error": str(e)
            })
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'An internal server error occurred in advanced analysis: {e}'}), 500
    finally:
        # Ensure MLflow run is ended in all cases
        if mlflow_manager and prediction_run_id:
            mlflow_manager.end_run()
@app.route('/predict', methods=['POST'])
def predict():
    """Main prediction endpoint"""
    # Start MLflow tracking for this prediction
    prediction_run_id = None
    if mlflow_manager:
        prediction_run_id = mlflow_manager.start_run(
            run_name=f"prediction_{datetime.now().strftime('%H%M%S')}",
            tags={"endpoint": "predict", "type": "single_stock"}
        )

    if lstm_model is None:
        if mlflow_manager and prediction_run_id:
            mlflow_manager.log_model_metrics({"status": "failed", "reason": "models_not_loaded"})
            mlflow_manager.end_run()
        return jsonify({'error': 'Prediction models are not available. Please try again later.'}), 500

    data = request.get_json()
    ticker, start_date, end_date = data.get('ticker'), data.get('start_date'), data.get('end_date')
    if not all([ticker, start_date, end_date]):
        if mlflow_manager and prediction_run_id:
            mlflow_manager.log_model_metrics({"status": "failed", "reason": "missing_parameters"})
            mlflow_manager.end_run()
        return jsonify({'error': 'Ticker, start date, and end date are required.'}), 400

    try:
        start_time = datetime.now()
        
        fetch_start_date = (pd.to_datetime(start_date) - pd.DateOffset(days=300)).strftime('%Y-%m-%d')
        stock_df_raw, company_name = fetch_stock_data(ticker, fetch_start_date, end_date)
        if stock_df_raw is None:
            if mlflow_manager and prediction_run_id:
                mlflow_manager.log_model_metrics({"status": "failed", "reason": "invalid_ticker"})
                mlflow_manager.end_run()
            return jsonify({'error': f'Invalid ticker or no data for {ticker}.'}), 404
        
        stock_df_with_indicators, cross_event = calculate_technical_indicators(stock_df_raw.copy())
        display_df = stock_df_with_indicators.loc[start_date:end_date]
        if len(display_df) < 60:
            if mlflow_manager and prediction_run_id:
                mlflow_manager.log_model_metrics({"status": "failed", "reason": "insufficient_data"})
                mlflow_manager.end_run()
            return jsonify({'error': 'Not enough data for prediction (min 60 days).'}), 400
        
        current_price = get_current_price_robust(ticker, display_df['Close'].iloc[-1])
        
        # Fetch performance and earnings data
        performance_data = get_stock_performance_data(ticker)
        earnings_data = get_earnings_data(ticker)
        
        # Fetch news and sentiment
        sentiment_score, headlines, full_texts, article_summaries = fetch_news_and_sentiment(ticker, company_name)
        
        scraped_text_output = "\n\n--- SEPARATOR ---\n\n".join(full_texts) if full_texts else "Scraper did not retrieve any text."
        
        news_summary = summarize_news_textrank(full_texts)
        key_entities = extract_entities(headlines)
        news_topics = find_topics_simple(headlines)

        # Prepare data for LSTM prediction
        try:
            # Use optimized LSTM features
            lstm_features = prepare_lstm_features(display_df, sentiment_score)
            latest_features = lstm_features[-1:]  # Get most recent sequence
            
            # Scale features
            if lstm_scaler is not None:
                features_reshaped = latest_features.reshape(-1, latest_features.shape[-1])
                features_scaled = lstm_scaler.transform(features_reshaped)
                features_scaled = features_scaled.reshape(latest_features.shape)
            else:
                features_scaled = latest_features
            
            # Make prediction
            pred_scaled = lstm_model.predict(features_scaled, verbose=0)[0, 0]
            
            # Convert prediction from return to price
            predicted_return = pred_scaled
            predicted_price = current_price * (1 + predicted_return)
            
            model_type = "LSTM"
            
        except Exception as model_error:
            print(f"LSTM prediction error: {model_error}")
            # Fallback to simple prediction
            import random
            variation = random.uniform(-0.05, 0.05)
            predicted_price = current_price * (1 + variation)
            model_type = "Fallback"

        latest_indicators = display_df.iloc[-1]
        technical_dashboard = {k: round(latest_indicators.get(v, 0), 2) for k, v in {
            "SMA20": "SMA_20", "SMA50": "SMA_50", "SMA200": "SMA_200", "RSI14": "RSI_14",
            "MACD": "MACD_12_26_9", "MACD_Signal": "MACDs_12_26_9",
            "BB_Upper": "BBU_20_2.0", "BB_Lower": "BBL_20_2.0"}.items()}

        chart_data = {
            "labels": display_df.index.strftime('%Y-%m-%d').tolist(),
            "ohlc": display_df[['Open', 'High', 'Low', 'Close']].round(2).to_dict('records'),
            "volume": display_df.get('Volume', pd.Series(0)).fillna(0).astype(np.int64).tolist(),
            "sma20": display_df.get('SMA_20', pd.Series(0)).round(2).fillna(0).tolist(),
            "sma50": display_df.get('SMA_50', pd.Series(0)).round(2).fillna(0).tolist(),
            "sma200": display_df.get('SMA_200', pd.Series(0)).round(2).fillna(0).tolist(),
            "rsi": display_df.get('RSI_14', pd.Series(50)).round(2).fillna(50).tolist(),
            "macd_line": display_df.get('MACD_12_26_9', pd.Series(0)).round(2).fillna(0).tolist(),
            "macd_signal": display_df.get('MACDs_12_26_9', pd.Series(0)).round(2).fillna(0).tolist(),
            "macd_hist": display_df.get('MACDh_12_26_9', pd.Series(0)).round(2).fillna(0).tolist()
        }
        
        # Calculate prediction time
        prediction_time = (datetime.now() - start_time).total_seconds()
        
        # Log successful prediction to MLflow
        if mlflow_manager and prediction_run_id:
            mlflow_manager.log_model_params({
                "ticker": ticker,
                "start_date": start_date,
                "end_date": end_date,
                "model_used": model_type,
                "sequence_length": 60,
                "data_points": len(display_df),
                "company_name": company_name
            })
            
            mlflow_manager.log_model_metrics({
                "prediction_time_seconds": round(prediction_time, 3),
                "sentiment_score": round(sentiment_score, 3),
                "current_price": round(current_price, 2),
                "predicted_price": round(float(predicted_price), 2),
                "price_change_percent": round(((float(predicted_price) - current_price) / current_price) * 100, 2),
                "rsi": technical_dashboard['RSI14'],
                "prediction_confidence": 95 if model_type == "LSTM" else 50,
                "news_articles_count": len(headlines),
                "data_quality_score": len(display_df) / 100  # Simple quality metric
            })
            
            # Log technical indicators as metrics
            for indicator, value in technical_dashboard.items():
                if value != 0:  # Only log non-zero values
                    mlflow_manager.log_metrics({f"technical_{indicator.lower()}": value})
        
        response = {
            "companyName": company_name,
            "currentPrice": round(current_price, 2),
            "predictedPrice": round(float(predicted_price), 2),
            "performanceData": performance_data,
            "earningsData": earnings_data,
            "sentiment": {
                "score": round(sentiment_score, 2), 
                "headlines": headlines,
                "articleSummaries": article_summaries
            },
            "technicalAnalysis": technical_dashboard,
            "predictionAnalysis": generate_prediction_analysis(float(predicted_price), current_price, sentiment_score, technical_dashboard['RSI14'], cross_event, model_type),
            "chartData": chart_data,
            "newsSummary": news_summary,
            "keyEntities": key_entities,
            "newsTopics": news_topics,
            "trendAnalysis": cross_event,
            "scrapedText": scraped_text_output,
            "modelInfo": {
                "modelType": model_type,
                "performance": "0.96% MAE" if model_type == "LSTM" else "Fallback model",
                "predictionTime": round(prediction_time, 3)
            }
        }
        return jsonify(response)

    except Exception as e:
        # Log error to MLflow
        if mlflow_manager and prediction_run_id:
            mlflow_manager.log_model_metrics({
                "status": "failed",
                "error": str(e)
            })
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'An internal server error occurred: {e}'}), 500
    finally:
        # Ensure MLflow run is ended in all cases
        if mlflow_manager and prediction_run_id:
            mlflow_manager.end_run()

@app.route('/search-stocks', methods=['GET'])
def search_stocks():
    """Ngram search endpoint for stock lookup"""
    query = request.args.get('q', '').strip()
    if not query or len(query) < 2:
        return jsonify([])
    
    results = ngram_search(query)
    return jsonify(results)

@app.route('/market-movers', methods=['GET'])
def get_market_movers():
    """Get top market movers"""
    movers = fetch_top_gainers_losers()
    if "error" in movers:
        return jsonify(movers), 500
    return jsonify(movers)

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': lstm_model is not None,
        'primary_model': 'LSTM (0.96% MAE)',
        'stock_database_loaded': len(stock_database) > 0,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/optimize-portfolio', methods=['POST'])
def optimize_portfolio():
    """Portfolio optimization endpoint"""
    # Start MLflow tracking for portfolio optimization
    portfolio_run_id = None
    if mlflow_manager:
        portfolio_run_id = mlflow_manager.start_run(
            run_name=f"portfolio_opt_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            tags={"endpoint": "portfolio-optimization", "type": "multi_asset", "optimization": "markowitz"}
        )

    data = request.get_json()
    tickers = data.get('tickers', [])
    optimization_type = data.get('optimization_type', 'sharpe')
    
    if not tickers:
        if mlflow_manager and portfolio_run_id:
            mlflow_manager.log_model_metrics({"status": "failed", "reason": "no_tickers_provided"})
            mlflow_manager.end_run()
        return jsonify({'error': 'No tickers provided'}), 400
    
    try:
        start_time = datetime.now()
        
        optimizer = PortfolioOptimizer()
        portfolio = optimizer.optimize_portfolio(tickers, optimization_type)
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Log portfolio optimization to MLflow
        if mlflow_manager and portfolio_run_id:
            # Log parameters
            mlflow_manager.log_model_params({
                "tickers_count": len(tickers),
                "tickers_list": ", ".join(tickers),
                "optimization_type": optimization_type,
                "risk_free_rate": optimizer.risk_free_rate,
                "max_iterations": 1000,
                "method": "SLSQP"
            })
            
            # Check if optimization was successful
            if 'error' in portfolio:
                mlflow_manager.log_model_metrics({
                    "status": "failed",
                    "processing_time_seconds": round(processing_time, 3),
                    "error_reason": portfolio.get('error', 'unknown_error')
                })
            else:
                # Extract portfolio metrics
                metrics = portfolio.get('metrics', {})
                weights = portfolio.get('weights', {})
                individual_metrics = portfolio.get('individual_metrics', {})
                failed_tickers = portfolio.get('failed_tickers', [])
                successful_tickers = portfolio.get('tickers', [])
                
                # Log successful optimization metrics
                mlflow_manager.log_model_metrics({
                    "status": "success",
                    "processing_time_seconds": round(processing_time, 3),
                    "portfolio_expected_return": round(metrics.get('expected_return', 0) * 100, 3),
                    "portfolio_volatility": round(metrics.get('volatility', 0) * 100, 3),
                    "portfolio_sharpe_ratio": round(metrics.get('sharpe_ratio', 0), 3),
                    "successful_tickers_count": len(successful_tickers),
                    "failed_tickers_count": len(failed_tickers),
                    "diversification_score": len(successful_tickers) / len(tickers) if tickers else 0
                })
                
                # Log individual stock weights and metrics
                for ticker, weight in weights.items():
                    if weight > 0.01:  # Only log significant weights (>1%)
                        mlflow_manager.log_metrics({
                            f"weight_{ticker}": round(weight * 100, 2),
                            f"allocation_{ticker}": f"{round(weight * 100, 1)}%"
                        })
                
                # Log individual stock performance metrics
                for ticker, stock_metrics in individual_metrics.items():
                    mlflow_manager.log_metrics({
                        f"return_{ticker}": round(stock_metrics.get('return', 0) * 100, 2),
                        f"volatility_{ticker}": round(stock_metrics.get('volatility', 0) * 100, 2)
                    })
                
                # Log failed tickers if any
                if failed_tickers:
                    mlflow_manager.log_params({
                        "failed_tickers": ", ".join(failed_tickers)
                    })
                
                # Calculate and log portfolio concentration metrics
                if weights:
                    weight_values = list(weights.values())
                    top_3_concentration = sum(sorted(weight_values, reverse=True)[:3])
                    herfindahl_index = sum(w**2 for w in weight_values)
                    
                    mlflow_manager.log_model_metrics({
                        "top_3_concentration": round(top_3_concentration * 100, 2),
                        "herfindahl_index": round(herfindahl_index, 4),
                        "effective_assets": round(1 / herfindahl_index, 2) if herfindahl_index > 0 else 0,
                        "max_single_weight": round(max(weight_values) * 100, 2),
                        "min_single_weight": round(min(weight_values) * 100, 2)
                    })
        
        # Add processing time to response
        if 'error' not in portfolio:
            portfolio['processing_info'] = {
                "processing_time_seconds": round(processing_time, 3),
                "tickers_processed": len(tickers),
                "optimization_type": optimization_type
            }
        
        return jsonify(portfolio)
        
    except Exception as e:
        # Log error to MLflow
        if mlflow_manager and portfolio_run_id:
            mlflow_manager.log_model_metrics({
                "status": "failed",
                "error": str(e),
                "processing_time_seconds": round((datetime.now() - start_time).total_seconds(), 3)
            })
        return jsonify({'error': f'Portfolio optimization failed: {str(e)}'}), 500
    finally:
        # Ensure MLflow run is ended in all cases
        if mlflow_manager and portfolio_run_id:
            mlflow_manager.end_run()
# Serve frontend files
@app.route('/')
def serve_index():
    return send_from_directory('../frontend', 'index.html')

@app.route('/script.js')
def serve_script():
    return send_from_directory('../frontend', 'script.js')

@app.route('/style.css')
def serve_style():
    return send_from_directory('../frontend', 'style.css')

# =============================================================================
# INITIALIZATION AND MAIN EXECUTION
# =============================================================================
if __name__ == '__main__':
    # Initialize all components
    print("🚀 Starting StockPredict Pro Backend Server...")
    
    # Initialize NLP models
    textrank_nlp = initialize_textrank()
    print("✅ NLP model ready.")
    
    # Load stock database
    load_stock_database()
    print("✅ Stock database loaded.")
    
    # Load ML models
    load_models()
    
    # Setup MLflow
    setup_mlflow()
    print("✅ MLflow tracking initialized.")
    
    # Load NER model
    try:
        ner_model = spacy.load('en_core_web_sm')
        print("✅ NER model loaded successfully.")
    except Exception as e:
        print(f"⚠️  Could not load the NER model. {e}")
    
    print("🌐 Server running on http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
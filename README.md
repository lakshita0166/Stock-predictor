# 📈 Stock Prediction Chatbot & Portfolio Optimizer

A powerful, full-stack financial intelligence application that combines deep learning, advanced NLP, and technical analysis to provide stock market insights. The app features a Flask-driven backend and a responsive, dynamic frontend.

## 🚀 Key Features

- **Hybrid Prediction Models**: Utilizing **LSTM**, **Transformer**, and **Bayesian LSTM** models for price forecasting with uncertainty estimation.
- **Technical Analysis**: Automatic calculation of indicators like **RSI**, **MACD**, **Bollinger Bands**, and detection of **Golden Cross/Death Cross** events.
- **Real-time News Sentiment**: Scrapes live financial news, summarizes articles using AI (TextRank), and calculates overall market sentiment.
- **Portfolio Optimization**: Tools to help users balance and optimize their stock portfolios.
- **Market Movers**: Live tracking of top gainers, losers, and most active stocks via Alpha Vantage.
- **Natural Language Interaction**: A chatbot interface designed to understand financial queries and provide data-driven answers.

## 📂 Project Structure

```text
stock_chatbot/
├── backend/                # Flask Backend
│   ├── app.py              # Main API server
│   ├── bayesian_model.py   # Bayesian LSTM implementation
│   ├── transformer_model.py # Transformer/LSTM hybrid model
│   ├── nlp_utils.py        # Sentiment and text processing
│   ├── portfolio_optimizer.py # Portfolio logic
│   ├── saved_models/       # Pre-trained model weights (ignored by git)
│   └── requirements_enhanced.txt # Backend dependencies
├── frontend/               # Web Interface
│   ├── index.html          # Main dashboard
│   ├── style.css           # Custom styling
│   └── script.js           # Frontend logic & API integration
└── .gitignore              # Git exclusion rules
```

## 🛠️ Tech Stack

- **Backend**: Python, Flask, TensorFlow/Keras, TensorFlow Probability, Scikit-learn, Pandas, NLTK, spaCy.
- **Data Sources**: Yahoo Finance (yfinance), NewsAPI, Alpha Vantage.
- **Frontend**: HTML5, CSS3 (Vanilla), JavaScript (ES6+), FontAwesome.

## ⚙️ Installation & Setup

### 1. Prerequistes
- Python 3.10 or higher
- A modern web browser

### 2. Backend Setup
1. Navigate to the backend directory:
   ```bash
   cd backend
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements_enhanced.txt
   python -m spacy download en_core_web_sm
   ```
4. Set up your API Keys in `app.py`:
   - [NewsAPI Key](https://newsapi.org/)
   - [Alpha Vantage Key](https://www.alphavantage.co/)

### 3. Running the App
1. **Start the Backend**:
   ```bash
   python app.py
   ```
   The backend will run on `http://127.0.0.1:5000`.

2. **Open the Frontend**:
   Simply open `frontend/index.html` in your browser or serve it using a local server (e.g., Live Server in VS Code).

## 💡 Usage
- Enter a stock ticker (e.g., `AAPL`, `TSLA`, `RELIANCE.NS`) in the chatbot.
- Ask for predictions, technical analysis, or recent news.
- Use the dashboard to view market movers and sentiment summaries.

## ⚙️ How it Works (System Workflow)

The application follows a modern decoupled architecture:

1.  **Frontend (UI)**: Built with vanilla JS and CSS, it sends AJAX requests to the Flask API. It handles real-time charting and dynamic chatbot interactions.
2.  **API Layer (Flask)**: Acts as the orchestrator. When a user queries a ticker:
    -   It fetches historical data via `yfinance`.
    -   Processes data through technical analysis libraries (`pandas-ta`).
    -   Calls the **NLP Engine** to scrape and analyze sentiment from news.
3.  **Intelligence Engine**:
    -   **Predictive Modeling**: Uses ensemble logic. It primarily relies on **LSTM** for price trends but uses **Transformers** and **Bayesian** models to cross-validate and provide uncertainty scores.
    -   **Sentiment Analysis**: Uses a specialized NLP pipeline (spaCy + VADER/Custom) to score news headlines and articles.
4.  **Portfolio Optimization**: Uses mathematical models to calculate optimal asset weightings based on user inputs.

## 📄 License
This project is for educational purposes. See the license file for details.

---
*Created with ❤️ for financial intelligence.*

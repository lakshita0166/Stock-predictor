import yfinance as yf
yf.enable_debug_mode()

# Test your current price function
ticker = "AAPL"
stock = yf.Ticker(ticker)
data = stock.history(period="1d", interval="1m")
print("Debug data:", data)
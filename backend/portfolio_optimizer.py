# backend/portfolio_optimizer.py
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class PortfolioOptimizer:
    def __init__(self, risk_free_rate=0.02):
        self.risk_free_rate = risk_free_rate
    
    def fetch_portfolio_data(self, tickers, period="1y"):
        """Fetch historical data for multiple tickers with error handling"""
        data = {}
        failed_tickers = []
        
        for ticker in tickers:
            try:
                stock = yf.Ticker(ticker)
                hist = stock.history(period=period)
                if not hist.empty and len(hist) > 30:  # Ensure we have enough data
                    data[ticker] = hist['Close']
                else:
                    failed_tickers.append(ticker)
            except Exception as e:
                print(f"Error fetching data for {ticker}: {e}")
                failed_tickers.append(ticker)
        
        if len(data) < 2:
            raise ValueError(f"Not enough valid tickers. Only got data for {list(data.keys())}")
        
        return pd.DataFrame(data), failed_tickers
    
    def calculate_portfolio_metrics(self, returns, weights):
        """Calculate portfolio performance metrics"""
        try:
            portfolio_returns = np.sum(returns.mean() * weights) * 252
            portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(returns.cov() * 252, weights)))
            sharpe_ratio = (portfolio_returns - self.risk_free_rate) / portfolio_volatility if portfolio_volatility > 0 else 0
            
            return portfolio_returns, portfolio_volatility, sharpe_ratio
        except Exception as e:
            print(f"Error calculating portfolio metrics: {e}")
            return 0, 0, 0
    
    def minimize_volatility(self, weights, returns):
        """Objective function to minimize volatility"""
        try:
            return np.sqrt(np.dot(weights.T, np.dot(returns.cov() * 252, weights)))
        except:
            return 1.0
    
    def maximize_sharpe(self, weights, returns):
        """Objective function to maximize Sharpe ratio"""
        try:
            portfolio_returns = np.sum(returns.mean() * weights) * 252
            portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(returns.cov() * 252, weights)))
            if portfolio_volatility == 0:
                return 0
            return -(portfolio_returns - self.risk_free_rate) / portfolio_volatility
        except:
            return 0
    
    def check_constraints(self, weights):
        """Check if weights sum to 1"""
        return np.sum(weights) - 1
    
    def optimize_portfolio(self, tickers, optimization_type='sharpe'):
        """Main portfolio optimization function"""
        
        # Fetch data
        prices, failed_tickers = self.fetch_portfolio_data(tickers)
        
        if len(prices.columns) < 2:
            return {"error": f"Not enough valid tickers. Failed: {failed_tickers}"}
        
        # Calculate returns
        returns = prices.pct_change().dropna()
        
        if returns.empty:
            return {"error": "No returns data available"}
        
        # Initial weights (equal distribution)
        n_assets = len(prices.columns)
        init_weights = np.array([1./n_assets] * n_assets)
        
        # Constraints
        constraints = ({'type': 'eq', 'fun': self.check_constraints})
        bounds = tuple((0, 1) for _ in range(n_assets))
        
        # Optimize based on type
        if optimization_type == 'sharpe':
            objective = self.maximize_sharpe
        elif optimization_type == 'min_volatility':
            objective = self.minimize_volatility
        else:
            return {"error": "Invalid optimization type"}
        
        # Perform optimization
        try:
            result = minimize(
                fun=lambda w: objective(w, returns),
                x0=init_weights,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 1000}
            )
            
            if not result.success:
                return {"error": f"Optimization failed: {result.message}"}
            
            optimal_weights = result.x
            portfolio_returns, portfolio_volatility, sharpe_ratio = self.calculate_portfolio_metrics(
                returns, optimal_weights
            )
            
            # Prepare results
            portfolio = {
                'tickers': list(prices.columns),
                'weights': {ticker: round(weight, 4) for ticker, weight in zip(prices.columns, optimal_weights)},
                'metrics': {
                    'expected_return': round(portfolio_returns, 4),
                    'volatility': round(portfolio_volatility, 4),
                    'sharpe_ratio': round(sharpe_ratio, 4)
                },
                'individual_metrics': {},
                'failed_tickers': failed_tickers
            }
            
            # Individual stock metrics
            for ticker in prices.columns:
                stock_returns = returns[ticker].mean() * 252
                stock_volatility = returns[ticker].std() * np.sqrt(252)
                portfolio['individual_metrics'][ticker] = {
                    'return': round(stock_returns, 4),
                    'volatility': round(stock_volatility, 4)
                }
            
            return portfolio
            
        except Exception as e:
            return {"error": f"Optimization error: {str(e)}"}
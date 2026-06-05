import numpy as np
import pandas as pd
import yfinance as yf
import scipy.optimize as sco
import logging
import os

# ==========================================
# STEP 1: SET UP LOGGING
# ==========================================
# This will create an 'optimization.log' file in your VS Code folder
# and also print the same messages to your terminal.
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("optimization.log"), # Saves to file
        logging.StreamHandler()                  # Prints to terminal
    ]
)

logging.info("Starting Portfolio Optimization for Market Indexes...")

# ==========================================
# STEP 2: FETCH HISTORICAL DATA
# ==========================================
# We use standard Yahoo Finance tickers for major global/market indexes
# ^GSPC: S&P 500 (US Large Cap)
# ^IXIC: NASDAQ Composite (US Tech)
# ^DJI: Dow Jones Industrial Average (US Blue Chip)
# ^RUT: Russell 2000 (US Small Cap)
# ^N225: Nikkei 225 (Japanese Market - for diversification)
indexes = ['^GSPC', '^IXIC', '^DJI', '^RUT', '^N225']

logging.info(f"Downloading historical data for: {', '.join(indexes)}")
try:
    data = yf.download(indexes, start='2018-01-01', end='2024-01-01')['Close']
    logging.info("Data successfully downloaded.")
except Exception as e:
    logging.error(f"Failed to download data: {e}")
    exit()

# ==========================================
# STEP 3: CALCULATE RETURNS & COVARIANCE
# ==========================================
logging.info("Calculating daily returns and covariance matrix...")
daily_returns = data.pct_change().dropna()
annual_mean_returns = daily_returns.mean() * 252
annual_cov_matrix = daily_returns.cov() * 252

# ==========================================
# STEP 4: DEFINE THE MATH FUNCTIONS
# ==========================================
def portfolio_performance(weights, mean_returns, cov_matrix):
    returns = np.sum(mean_returns * weights)
    std_dev = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return returns, std_dev

def negative_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate=0.02):
    p_returns, p_std_dev = portfolio_performance(weights, mean_returns, cov_matrix)
    return -((p_returns - risk_free_rate) / p_std_dev)

# ==========================================
# STEP 5: SET UP THE OPTIMIZER
# ==========================================
num_assets = len(indexes)
constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
bounds = tuple((0.0, 1.0) for asset in range(num_assets))
initial_weights = num_assets * [1. / num_assets]

# ==========================================
# STEP 6: RUN THE OPTIMIZATION
# ==========================================
logging.info("Running SciPy SLSQP Optimizer to maximize Sharpe Ratio...")
optimized_result = sco.minimize(
    negative_sharpe_ratio, 
    initial_weights, 
    args=(annual_mean_returns, annual_cov_matrix), 
    method='SLSQP', 
    bounds=bounds, 
    constraints=constraints
)

# ==========================================
# STEP 7: VIEW & EXPORT THE RESULTS
# ==========================================
if optimized_result.success:
    logging.info("Optimization successful!")
    optimal_weights = optimized_result.x
    opt_returns, opt_std_dev = portfolio_performance(optimal_weights, annual_mean_returns, annual_cov_matrix)
    opt_sharpe = (opt_returns - 0.02) / opt_std_dev

    logging.info(f"Expected Annual Return: {opt_returns * 100:.2f}%")
    logging.info(f"Annual Volatility (Risk): {opt_std_dev * 100:.2f}%")
    logging.info(f"Sharpe Ratio: {opt_sharpe:.2f}")

    # Prepare data for CSV export
    portfolio_allocation = []
    for ticker, weight in zip(indexes, optimal_weights):
        allocation = weight * 100
        logging.info(f"{ticker}: {allocation:.2f}%")
        portfolio_allocation.append({"Index": ticker, "Optimal_Weight_Percent": round(allocation, 2)})

    # Export to CSV
    df_weights = pd.DataFrame(portfolio_allocation)
    csv_filename = "optimal_portfolio_weights.csv"
    df_weights.to_csv(csv_filename, index=False)
    logging.info(f"Optimal weights successfully saved to '{csv_filename}'.")

else:
    logging.error("Optimization failed to converge.")
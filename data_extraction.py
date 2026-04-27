import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

def ingest_pair_data(ticker1, ticker2, start_date, end_date, output_filename="synchronized_pair_data.csv"):
    """
    Downloads, cleans, aligns, and saves historical close prices for a stock pair.
    """
    print(f"Downloading data for {ticker1} and {ticker2}...")
    
    # 1. Download multi-year close prices (Updated to use 'Close' instead of 'Adj Close')
    data = yf.download([ticker1, ticker2], start=start_date, end=end_date)['Close']
    
    # 2. Handle missing data and align sequences
    clean_data = data.ffill().dropna()
    
    # 3. Extract x[n] and y[n]
    x_n = clean_data[ticker1]
    y_n = clean_data[ticker2]
    
    # 4. Save the synchronized dataset to a CSV file
    clean_data.to_csv(output_filename)
    print(f"Data synchronized and saved to {output_filename}")
    
    # 5. Plot the price series
    plt.figure(figsize=(12, 6))
    plt.plot(clean_data.index, x_n, label=ticker1, color='blue', alpha=0.7)
    plt.plot(clean_data.index, y_n, label=ticker2, color='orange', alpha=0.7)
    
    plt.title(f"Close Prices: {ticker1} vs {ticker2}")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    return x_n, y_n

# --- Execution ---
if __name__ == "__main__":
    STOCK_X = "PEP" 
    STOCK_Y = "KO"  
    START = "2020-01-01"
    END = "2024-01-01"
    
    x_signal, y_signal = ingest_pair_data(STOCK_X, STOCK_Y, START, END)
    
    print("\nExtraction complete.")
    print(f"Length of x[n]: {len(x_signal)}")
    print(f"Length of y[n]: {len(y_signal)}")
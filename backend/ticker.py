import pandas as pd
import yfinance as yf
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

def scrape_nifty500_tickers():
    """
    Scrapes the list of NIFTY 500 tickers from Wikipedia.
    These will form our list of NSE stocks.
    """
    print("Scraping NIFTY 500 tickers from Wikipedia...")
    url = "https://en.wikipedia.org/wiki/NIFTY_500"
    try:
        response = requests.get(url, timeout=10)
        soup = BeautifulSoup(response.text, 'html.parser')
        table = soup.find('table', {'id': 'constituents'})
        
        tickers = []
        for row in table.find_all('tr')[1:]:
            cells = row.find_all('td')
            if len(cells) > 1:
                # The ticker symbol is in the second column
                ticker = cells[1].text.strip()
                if ticker:
                    tickers.append(ticker)
        print(f"✅ Found {len(tickers)} NIFTY 500 tickers.")
        return tickers
    except Exception as e:
        print(f"❌ Could not scrape NIFTY 500 tickers. Error: {e}")
        return []

def scrape_sp500_tickers():
    """
    Scrapes the list of S&P 500 tickers from Wikipedia.
    These will form our list of major US stocks.
    """
    print("Scraping S&P 500 tickers from Wikipedia...")
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        response = requests.get(url, timeout=10)
        soup = BeautifulSoup(response.text, 'html.parser')
        table = soup.find('table', {'id': 'constituents'})
        
        tickers = []
        for row in table.find_all('tr')[1:]:
            # The ticker symbol is in the first column
            ticker = row.find('td').text.strip()
            if ticker:
                # The ticker might have a newline, clean it
                tickers.append(ticker.split('\n')[0])
        print(f"✅ Found {len(tickers)} S&P 500 tickers.")
        return tickers
    except Exception as e:
        print(f"❌ Could not scrape S&P 500 tickers. Error: {e}")
        return []

def create_dataset():
    """
    Main function to build and save the dataset.
    """
    nse_tickers = scrape_nifty500_tickers()
    us_tickers = scrape_sp500_tickers()

    all_tickers = []

    # Process NSE tickers and add the .NS suffix
    for ticker in nse_tickers:
        all_tickers.append(f"{ticker}.NS")
        
    # Add US tickers
    all_tickers.extend(us_tickers)
    
    dataset = []
    print("\nFetching full company names from Yahoo Finance...")
    print("This may take several minutes depending on the number of tickers.")

    # Use tqdm for a progress bar
    for ticker_symbol in tqdm(all_tickers, desc="Processing tickers"):
        try:
            ticker_obj = yf.Ticker(ticker_symbol)
            # Use .info which is faster for just getting the name
            info = ticker_obj.info
            
            # Use 'longName' if available, otherwise 'shortName' as a fallback
            company_name = info.get('longName', info.get('shortName'))

            if company_name:
                dataset.append({
                    'Ticker': ticker_symbol,
                    'CompanyName': company_name
                })
            else:
                print(f"⚠️ Could not find name for ticker: {ticker_symbol}")

        except Exception as e:
            # This can happen for delisted stocks or temporary network issues
            print(f"❌ Error fetching data for {ticker_symbol}: {e}")
            continue
            
    if not dataset:
        print("\nNo data was collected. Could not create dataset.")
        return

    # Convert the list of dictionaries to a pandas DataFrame
    df = pd.DataFrame(dataset)

    # Save the DataFrame to a CSV file
    output_filename = 'yahoo_finance_dataset.csv'
    df.to_csv(output_filename, index=False)

    print(f"\n🎉 Dataset creation complete!")
    print(f"Total entries: {len(df)}")
    print(f"File saved as: {output_filename}")


if __name__ == '__main__':
    # To run this scr
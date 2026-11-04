
import yfinance as yf
from pathlib import Path

# Stocks and market indicators
tickers = {
    "SPY": "SPY",
    "QQQ": "QQQ",
    "XLK": "XLK",
    "^VIX": "VIX"
}

# Historical data period
start_date = "2018-01-01"
end_date = "2026-11-01"

# Create folder to store datasets
data_folder = Path("data/raw")
data_folder.mkdir(parents=True, exist_ok=True)

# Download each dataset
for ticker, filename in tickers.items():

    print(f"\nDownloading {ticker}...")

    data = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        multi_level_index=False,
        progress=False
    )

    if data.empty:
        print(f"ERROR: No data found for {ticker}")
        continue

    # Select required columns
    data = data[
        ["Open", "High", "Low", "Close", "Volume"]
    ]

    # Remove rows with missing prices
    data = data.dropna(
        subset=["Open", "High", "Low", "Close"]
    )

    # Save data to CSV
    data.to_csv(data_folder / f"{filename}.csv")

    print(f"Saved {filename}.csv")
    print(f"Total trading days: {len(data)}")
    print(data.head())

print("\nDownload process finished!")

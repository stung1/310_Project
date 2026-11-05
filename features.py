# WHAT THIS FILE DOES
#   Raw price files only say what the price was each day. A model can't learn from that directly,
#   so this file turns the prices into:
#     - FEATURES: numbers describing what the market has been doing recently (the model's INPUT)
#     - LABEL:    the answer we want to predict: 1 if tomorrow's price is higher than today's, else 0
#   It saves the result to data/processed/SPY_features.csv and data/processed/QQQ_features.csv.
#
# HOW TO RUN:   python3 features.py
#
# IMPORTANT:
#   A feature for a given day may only use that day's prices and EARLIER days.
#   If a feature used tomorrow's price, the model would be cheating by seeing the future.
#   Only the label looks at tomorrow (that is the "shift(-1)" line below). Nothing else does.
 
from pathlib import Path
 
import pandas as pd
 
 
def load(name):
    """Read data/raw/<name>.csv into a table with one row per trading day."""
    df = pd.read_csv(f"data/raw/{name}.csv", index_col="Date", parse_dates=True)
    df.columns = [c.lower() for c in df.columns]   # "Close" -> "close", so we can write df["close"]
    return df.sort_index()                          # oldest day first
 
 
# Outside information that might help predict the market (TA suggestion):
#   VIX = the market "fear index". XLK = a fund of tech companies.
vix = load("VIX")["close"]
xlk = load("XLK")["close"]
 
Path("data/processed").mkdir(parents=True, exist_ok=True)
 
# Build one table for each fund we want to predict.
for ticker in ["SPY", "QQQ"]:
    df = load(ticker)
    close = df["close"]                             # closing price of each day
    table = pd.DataFrame(index=df.index)            # an empty table with the same dates
 
    # ---- FEATURES (all use only today's and past prices) ----
 
    # Returns: how much the price changed over the last 1, 5 and 21 trading days.
    # (0.01 means the price went up 1%.)
    table["ret_1d"] = close.pct_change()
    table["ret_5d"] = close.pct_change(5)
    table["ret_21d"] = close.pct_change(21)
 
    # Moving averages: is today's price above (positive) or below (negative) its average of the
    # last 10 / 50 days? This tells the model if the price is "high" or "low" compared to recent days.
    table["ma10_ratio"] = close / close.rolling(10).mean() - 1
    table["ma50_ratio"] = close / close.rolling(50).mean() - 1
 
    # RSI: a number from 0 to 100. High = the price has gone up a lot recently, low = it has gone down a lot.
    # Calculated from the average gain and average loss over the last 14 days.
    change = close.diff()
    avg_gain = change.clip(lower=0).rolling(14).mean()
    avg_loss = (-change.clip(upper=0)).rolling(14).mean()
    table["rsi14"] = 100 - 100 / (1 + avg_gain / avg_loss)
 
    # Volatility: how much the daily returns have been jumping around over the last 21 days.
    table["vol_21d"] = table["ret_1d"].rolling(21).std()
 
    # Outside features. reindex(...).ffill() lines the dates up with this fund's dates
    # and reuses yesterday's value if a day is missing.
    table["vix"] = vix.reindex(df.index).ffill()
    table["vix_chg_1d"] = table["vix"].pct_change()
    table["xlk_ret_1d"] = xlk.reindex(df.index).ffill().pct_change()
 
    # ---- LABEL (the answer the model should predict) ----
    # shift(-1) means "tomorrow's value". So this is 1 if tomorrow's close is higher than today's.
    table["close"] = close                          # kept only so we can plot prices later
    table["label"] = (close.shift(-1) > close).astype(int)
 
    # Clean up:
    table = table.iloc[:-1]                         # the last day has no "tomorrow", so it has no label: drop it
    table = table.replace([float("inf"), float("-inf")], float("nan"))
    table = table.dropna()                          # the first ~50 days are dropped: averages need history
 
    table.to_csv(f"data/processed/{ticker}_features.csv", index_label="date")
    print(f"{ticker}: {len(table)} days ({table.index.min().date()} to {table.index.max().date()}), "
          f"{table['label'].mean():.1%} of days were UP")
 
print("Saved to data/processed/")
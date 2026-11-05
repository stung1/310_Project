# Stock Direction Prediction (CMPT 310, Group 14)

Predicts whether SPY and QQQ (large US index funds) will close UP or DOWN the next trading day.
Team: Muhammad Khurram, Japneet Singh, Sophia Tung, Karnpreet Cheema

## How it works
1. `download_data.py`: downloads daily prices (yfinance) into `data/raw/`.
2. `features.py`: builds 10 features (returns, moving averages, RSI, volatility, VIX, XLK) and the next-day UP/DOWN label.
3. `evaluate.py`: tests 3 baselines (always UP, tomorrow = today, logistic regression) with walk-forward testing:
   train on 3 years, test on the next year, slide forward, repeat.

## Run it
```
git clone https://github.com/stung1/310_Project.git
cd 310_Project
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python3 download_data.py
python3 features.py
python3 evaluate.py SPY
python3 evaluate.py QQQ
```

## Output
- `data/raw/`: downloaded prices
- `data/processed/`: features and labels
- `results/`: for each fund, `_results.csv` (accuracy table), `_confusion.png` (right and wrong guesses), `_windows.png` (train/test windows)

## Results so far (accuracy over 1,260 test days, margin of error about ±2.8%)
| Predictor | SPY | QQQ |
|---|---|---|
| Always UP | 54.2% | 54.8% |
| Tomorrow = today | 50.7% | 50.8% |
| Logistic regression | 49.8% | 52.9% |

Nothing clearly beats "always UP" yet.

Libraries: yfinance, pandas, numpy, scikit-learn, matplotlib.

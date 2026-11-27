# Stock Direction Prediction (CMPT 310, Group 14)

Predicts whether SPY and QQQ (large US index funds) will close UP or DOWN the next trading day.
Team: Muhammad Khurram, Japneet Singh, Sophia Tung, Karnpreet Cheema

## How it works
1. `download_data.py`: downloads daily prices (yfinance) into `data/raw/`.
2. `features.py`: builds 10 features (returns, moving averages, RSI, volatility, VIX, XLK) and the next-day UP/DOWN label.
3. `evaluate.py`: tests 3 baselines (always UP, tomorrow = today, logistic regression) with walk-forward testing:
   train on 3 years, test on the next year, slide forward, repeat.
4. `models.py` (Milestone 2): trains logistic regression, random forest, gradient boosting and an LSTM (PyTorch)
   with the same walk-forward testing, and compares each one to "always UP".

## Run it
```
git clone https://github.com/stung1/310_Project.git
cd 310_Project
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

(milestone 1)
python3 download_data.py
python3 features.py
python3 evaluate.py SPY
python3 evaluate.py QQQ
(milestone 2)
python3 models.py SPY
python3 models.py QQQ
```

## Output
- `data/raw/`: downloaded prices
- `data/processed/`: features and labels
- `results/`: for each fund, `_results.csv` (accuracy table), `_confusion.png` (right and wrong guesses), `_windows.png` (train/test windows)

- `results/` (Milestone 2): for each fund, `_m2_results.csv` (accuracy table), `_m2_accuracy.png` (accuracy bar chart), `_m2_confusion.png` (confusion matrices for random forest, gradient boosting and LSTM). The terminal also prints a forecast example (each model's probability of UP for the last test day).

## Results so far (accuracy over 1,260 test days, margin of error about ±2.8%)
| Model | SPY | QQQ |
|---|---|---|
| Always UP | 54.2% | 54.8% |
| Tomorrow = today | 50.7% | 50.8% |
| Logistic regression | 49.8% | 52.9% |
| Random forest | 52.7% | 54.8% |
| Gradient boosting | 52.1% | 54.0% |
| LSTM | 53.0% | 53.7% |

No model beats "always UP" on either fund. On SPY, only logistic regression is clearly different from it, and it is worse (p = 0.003).

Libraries: yfinance, pandas, numpy, scipy, scikit-learn, PyTorch, matplotlib.

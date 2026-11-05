# WHAT THIS FILE DOES
#   Tests three simple predictors ("baselines") and reports how often each one is right.
#   The three predictors:
#     1. majority            : always guess whichever answer (UP or DOWN) was more common in the training data
#     2. tomorrow = today    : guess UP if today was an UP day, DOWN if it was a DOWN day
#     3. logistic regression : the first real machine learning model. It learns from the features
#                              which patterns tend to come before UP days and DOWN days.
#   Our fancier models later (random forest, LSTM, ...) have to beat these to be worth anything.
#
# HOW WE TEST: "WALK-FORWARD"
#   Train on 3 years of data, test on the NEXT year (data the model has never seen).
#   Then slide everything forward one year and repeat. Every test day is predicted using only the past.
#
# HOW TO RUN (run features.py first):
#   python3 evaluate.py SPY
#   python3 evaluate.py QQQ
#
# OUTPUT (saved in the results/ folder):
#   <ticker>_results.csv    the accuracy of each predictor
#   <ticker>_confusion.png  a chart of right and wrong guesses for each predictor
#   <ticker>_windows.png    a diagram of the train/test windows
 
import sys
from pathlib import Path
 
import matplotlib
 
matplotlib.use("Agg")  # lets us save charts without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Note: using walk forward
TRAIN_DAYS = 756   # about 3 years of trading days
TEST_DAYS = 252    # about 1 year of trading days
 
ticker = sys.argv[1] if len(sys.argv) > 1 else "SPY"
Path("results").mkdir(exist_ok=True)
 
# ---- 1. Load the table that features.py made ----
data = pd.read_csv(f"data/processed/{ticker}_features.csv", index_col="date", parse_dates=True)
feature_cols = [c for c in data.columns if c not in ("close", "label")]   # everything except price and answer
X = data[feature_cols]   # the inputs (features)
y = data["label"]        # the outputs (1 = UP tomorrow, 0 = DOWN tomorrow)
print(f"{ticker}: {len(data)} days, {len(feature_cols)} features, {y.mean():.1%} of days were UP")
 
# ---- 2. Walk-forward testing ----
actual = []   # the true answers for every test day, in order
guesses = {"majority": [], "tomorrow = today": [], "logistic regression": []}
windows = []  # remembers where each train/test window was (for the diagram)
 
start = 0
while start + TRAIN_DAYS + TEST_DAYS <= len(data):
    train_end = start + TRAIN_DAYS
    test_end = train_end + TEST_DAYS
 
    # split this round's training days (the past) and test days (the next year)
    X_train, y_train = X.iloc[start:train_end], y.iloc[start:train_end]
    X_test, y_test = X.iloc[train_end:test_end], y.iloc[train_end:test_end]
 
    # Predictor 1: always guess the more common answer in the training data
    most_common = 1 if y_train.mean() >= 0.5 else 0
    guesses["majority"] += [most_common] * len(y_test)
 
    # Predictor 2: guess that tomorrow goes the same way as today (UP if today's return was positive)
    guesses["tomorrow = today"] += list((X_test["ret_1d"] > 0).astype(int))
 
    # Predictor 3: logistic regression. fit() is where the LEARNING happens: it adjusts one weight per
    # feature until its guesses on the TRAINING days are as good as possible. Then predict() makes
    # guesses for the test days, which it has never seen.
    # (StandardScaler first puts all the features on a similar scale, which helps it learn.)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)
    guesses["logistic regression"] += list(model.predict(X_test))
 
    actual += list(y_test)
    windows.append((start, train_end, test_end))
    start += TEST_DAYS   # slide the window forward by one year
 
if not windows:
    raise SystemExit("Not enough data for one train/test window.")
print(f"{len(windows)} train/test windows, {len(actual)} test days in total\n")
 
# ---- 3. Results table ----
n = len(actual)
share_up = np.mean(actual)
rows = []
for name, g in guesses.items():
    acc = accuracy_score(actual, g)
    # "margin of error":since we only tested n days, the true accuracy could be a bit higher or lower
    margin = 1.96 * np.sqrt(acc * (1 - acc) / n)
    rows.append({"predictor": name, "accuracy": round(acc, 4), "margin_of_error": round(margin, 4)})
results = pd.DataFrame(rows)
results.to_csv(f"results/{ticker}_results.csv", index=False)
print(results.to_string(index=False))
print(f"\nThe market went UP on {share_up:.1%} of the test days, so 'always UP' scores {share_up:.1%}.")
print("A model is only useful if it clearly beats that.\n")
 
# ---- 4. Chart: confusion matrices ----
# Each box counts days. Rows = what really happened, columns = what the predictor guessed.
# Top-left and bottom-right (correct guesses) should be big if the predictor is good.
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, (name, g) in zip(axes, guesses.items()):
    cm = confusion_matrix(actual, g, labels=[0, 1])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            dark = cm[i, j] > (cm.min() + cm.max()) / 2
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if dark else "black")
    ax.set_xticks([0, 1], ["DOWN", "UP"])
    ax.set_yticks([0, 1], ["DOWN", "UP"])
    ax.set_xlabel("Guessed")
    ax.set_ylabel("Actually happened")
    ax.set_title(f"{name}\naccuracy {accuracy_score(actual, g):.1%}")
fig.suptitle(f"{ticker}: right and wrong guesses over all test days")
fig.tight_layout()
fig.savefig(f"results/{ticker}_confusion.png", dpi=150)
plt.close(fig)
 
# ---- 5. Chart: the train/test windows (blue = learn from, orange = tested on) ----
fig, ax = plt.subplots(figsize=(9, 0.55 * len(windows) + 1.5))
for k, (s, tr_end, te_end) in enumerate(windows):
    ax.barh(k, tr_end - s, left=s, color="#4c78a8", label="training days" if k == 0 else None)
    ax.barh(k, te_end - tr_end, left=tr_end, color="#f58518", label="test days" if k == 0 else None)
ax.set_yticks(range(len(windows)), [f"Round {i + 1}" for i in range(len(windows))])
ax.invert_yaxis()
ax.set_xlabel("Trading day number (0 = first day in the data)")
ax.set_title("Walk-forward: learn from the past, test on the next year, slide forward")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(f"results/{ticker}_windows.png", dpi=150)
plt.close(fig)
 
print(f"Saved 3 files to results/ : {ticker}_results.csv, {ticker}_confusion.png, {ticker}_windows.png")
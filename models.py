# WHAT THIS FILE DOES
#   Adds the Milestone 2 models and compares everything fairly, using the SAME walk-forward windows as
#   evaluate.py (train on 756 days = 3 years, test on the next 252 days = 1 year, slide forward, repeat).
#
#   Models compared:
#     1. always the most common answer (UP)   <- sets the bar
#     2. logistic regression                  <- baseline learner from Milestone 1
#     3. random forest                        <- many decision trees that vote
#     4. gradient boosting                    <- trees built one after another, each fixing the last one's mistakes
#     5. LSTM                                 <- a small neural network (PyTorch) that reads the last 20 days in order
#
#   For every model we save the PROBABILITY that tomorrow is UP (this is the "forecast"), then turn it into a
#   guess: UP if the probability is above 50%, otherwise DOWN.
#
# HOW TO RUN (first run features.py):
#   python3 models.py SPY
#   python3 models.py QQQ
#
# OUTPUT (in results/):
#   <ticker>_m2_results.csv      accuracy, margin of error, and a test of "is it really different from always UP?"
#   <ticker>_m2_accuracy.png     bar chart of accuracy for every model
#   <ticker>_m2_confusion.png    right and wrong guesses for random forest, gradient boosting and LSTM
#   <ticker>_m2_predictions.csv  every test day: what happened + each model's probability of UP
#   (backtest.py uses the predictions file to do the pretend trading)
#
# IMPORTANT:
#   settings (like tree depth) are picked using ONLY the training window, never the test days.

import random
import sys
# Some Python 3.11 installs are missing these two functions (PyTorch needs them)
if not hasattr(sys, "get_int_max_str_digits"):
    def _get_int_max_str_digits() -> int:
        return 4300

    def _set_int_max_str_digits(maxdigits: int) -> None:
        pass

    sys.get_int_max_str_digits = _get_int_max_str_digits
    sys.set_int_max_str_digits = _set_int_max_str_digits
    
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # to save charts without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import binomtest
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRAIN_DAYS = 756   # about 3 years of trading days
TEST_DAYS = 252    # about 1 year of trading days
SEQ_LEN = 20       # the LSTM looks at the last 20 trading days
EPOCHS = 20        # how many passes the LSTM makes over the training data
SEED = 0           # fixed random seed

#randomness fixed so the same results can be reproduced
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ticker = sys.argv[1] if len(sys.argv) > 1 else "SPY"
Path("results").mkdir(exist_ok=True)

# ---- 1. Load the table that features.py made ----
data = pd.read_csv(f"data/processed/{ticker}_features.csv", index_col="date", parse_dates=True)
feature_cols = [c for c in data.columns if c not in ("close", "label")]
X = data[feature_cols]
y = data["label"]
print(f"{ticker}: {len(data)} days, {len(feature_cols)} features, {y.mean():.1%} of days were UP")


# ---- 2. The LSTM model ----
class LSTMNet(nn.Module):
    # A small LSTM. It reads a sequence of days (oldest to newest), keeps a memory of what it has seen,
    # and at the end outputs one number: how likely tomorrow is UP (before converting to a probability).

    def __init__(self, n_features, hidden=16):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)  # the memory part
        self.out = nn.Linear(hidden, 1)                            # turns the memory into one number

    def forward(self, x):
        _, (h, _) = self.lstm(x)           # h = the memory after reading all 20 days
        return self.out(h[-1]).squeeze(1)


def make_sequences(values, rows, seq_len):
    """For each day in `rows`, grab that day plus the previous (seq_len - 1) days.
    Only PAST days are used, so the LSTM never sees the future."""
    return np.stack([values[r - seq_len + 1: r + 1] for r in rows])


def train_and_predict_lstm(start, train_end, test_end):
    """Train the LSTM on days [start, train_end) and return P(UP) for days [train_end, test_end)."""
    scaler = StandardScaler().fit(X.iloc[start:train_end])               # scale using TRAINING days only
    values = np.clip(scaler.transform(X), -5, 5)                         # clip extreme values (e.g. VIX spikes)
    train_rows = np.arange(start + SEQ_LEN - 1, train_end)               # first 19 days lack a full 20-day history
    test_rows = np.arange(train_end, test_end)
    X_train = torch.tensor(make_sequences(values, train_rows, SEQ_LEN), dtype=torch.float32)
    y_train = torch.tensor(y.values[train_rows], dtype=torch.float32)
    X_test = torch.tensor(make_sequences(values, test_rows, SEQ_LEN), dtype=torch.float32)

    net = LSTMNet(len(feature_cols))
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()      # measures how wrong the UP/DOWN probabilities are
    for epoch in range(EPOCHS):           # THIS LOOP IS WHERE THE LSTM LEARNS
        order = torch.randperm(len(X_train))
        for i in range(0, len(X_train), 64):                  # small batches of 64 days
            batch = order[i:i + 64]
            optimizer.zero_grad()
            loss = loss_fn(net(X_train[batch]), y_train[batch])  # how wrong are we on this batch?
            loss.backward()                                       # work out how to change each weight
            optimizer.step()                                      # change the weights
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(X_test)).numpy()


# ---- 3. Picking settings using ONLY the training window ----
def tune(build, options, X_train, y_train):
    """Try each setting on the first 80% of the training window, score it on the last 20%
    (still training-window days, never test days), then retrain the best one on the whole window."""
    cut = int(len(X_train) * 0.8)
    best, best_acc = options[0], -1
    for opt in options:
        model = build(opt).fit(X_train.iloc[:cut], y_train.iloc[:cut])
        acc = accuracy_score(y_train.iloc[cut:], model.predict(X_train.iloc[cut:]))
        if acc > best_acc:
            best, best_acc = opt, acc
    return build(best).fit(X_train, y_train), best


def build_forest(depth):
    return RandomForestClassifier(n_estimators=200, max_depth=depth, min_samples_leaf=20, random_state=SEED)


def build_boosting(n_trees):
    return GradientBoostingClassifier(n_estimators=n_trees, max_depth=2, learning_rate=0.05,
                                      subsample=0.8, random_state=SEED)


# ---- 4. Walk-forward testing ----
names = ["always UP (majority)", "logistic regression", "random forest", "gradient boosting", "LSTM"]
probs = {n: [] for n in names}   # P(UP) for every test day, in order
actual, test_dates = [], []
start, round_no = 0, 0

while start + TRAIN_DAYS + TEST_DAYS <= len(data):
    round_no += 1
    train_end = start + TRAIN_DAYS
    test_end = train_end + TEST_DAYS
    X_train, y_train = X.iloc[start:train_end], y.iloc[start:train_end]
    X_test, y_test = X.iloc[train_end:test_end], y.iloc[train_end:test_end]

    # Model 1: always guess whatever was more common in the training window
    probs["always UP (majority)"] += [float(y_train.mean() >= 0.5)] * len(y_test)

    # Model 2: logistic regression (same as Milestone 1)
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    probs["logistic regression"] += list(logreg.predict_proba(X_test)[:, 1])

    # Model 3: random forest (tree depth chosen using the training window only)
    forest, depth = tune(build_forest, [2, 4, 6], X_train, y_train)
    probs["random forest"] += list(forest.predict_proba(X_test)[:, 1])

    # Model 4: gradient boosting (number of trees chosen using the training window only)
    boost, n_trees = tune(build_boosting, [50, 150], X_train, y_train)
    probs["gradient boosting"] += list(boost.predict_proba(X_test)[:, 1])

    # Model 5: LSTM
    probs["LSTM"] += list(train_and_predict_lstm(start, train_end, test_end))

    actual += list(y_test)
    test_dates += list(y_test.index)
    print(f"round {round_no}: test {y_test.index[0].date()} to {y_test.index[-1].date()} "
          f"(forest depth {depth}, boosting trees {n_trees})")
    start += TEST_DAYS   # slide the window forward by one year

if round_no == 0:
    raise SystemExit("Not enough data for one train/test window.")

actual = np.array(actual)
n = len(actual)
guess = {name: (np.array(p) > 0.5).astype(int) for name, p in probs.items()}   # UP if P(UP) > 50%
print(f"\n{round_no} rounds, {n} test days in total\n")

# ---- 5. Results table ----
maj = guess["always UP (majority)"]
rows = []
for name in names:
    g = guess[name]
    acc = accuracy_score(actual, g)
    margin = 1.96 * np.sqrt(acc * (1 - acc) / n)    # +/- margin of error (95%)
    # Is model different from always UP? Comparing only the days where they disagree:
    # b = model right and always-UP wrong, c = model wrong and always-UP right. If the model were no better,
    # b and c would be about equal. p below 0.05 = unlikely to be luck.
    b = int(((g == actual) & (maj != actual)).sum())
    c = int(((g != actual) & (maj == actual)).sum())
    p = binomtest(b, b + c, 0.5).pvalue if (b + c) > 0 else 1.0
    rows.append({"model": name, "accuracy": round(acc, 4), "margin_of_error": round(margin, 4),
                 "vs_always_UP": round(acc - accuracy_score(actual, maj), 4),
                 "p_vs_always_UP": round(p, 3)})
results = pd.DataFrame(rows)
results.to_csv(f"results/{ticker}_m2_results.csv", index=False)
print(results.to_string(index=False))
print(f"\nThe market went UP on {actual.mean():.1%} of the test days, so 'always UP' scores {actual.mean():.1%}.")
print("vs_always_UP = accuracy minus always-UP accuracy. p_vs_always_UP below 0.05 means the difference is")
print("unlikely to be luck. Above 0.05, we cannot say the model is really better (or worse).\n")

# ---- 6. Forecast example (the probability is the 'forecast') and print one ex. ----
out = pd.DataFrame({"date": test_dates, "actual": actual})
for name in names:
    out[f"P_up_{name}"] = np.round(probs[name], 4)
out.to_csv(f"results/{ticker}_m2_predictions.csv", index=False)
last = out.iloc[-1]
print(f"Forecast example, last test day {last['date'].date()} (actual: {'UP' if last['actual'] == 1 else 'DOWN'}):")
for name in names[1:]:
    print(f"   {name:<22} says {last[f'P_up_{name}']:.0%} chance of UP")

# ---- 7. Chart: accuracy of every model ----
fig, ax = plt.subplots(figsize=(8, 4))
accs = results["accuracy"].values
bars = ax.bar(range(len(names)), accs, yerr=results["margin_of_error"].values, capsize=4,
              color=["#9e9e9e", "#4c78a8", "#59a14f", "#f58518", "#b07aa1"])
ax.axhline(accs[0], color="red", ls="--", lw=1, label=f"always UP ({accs[0]:.1%})")
ax.axhline(0.5, color="gray", ls=":", lw=1, label="coin flip (50%)")
for i, a in enumerate(accs):
    ax.text(i, 0.405, f"{a:.1%}", ha="center", fontsize=9)
ax.set_xticks(range(len(names)), [nm.replace(" (majority)", "").replace(" ", "\n") for nm in names])
ax.set_ylim(0.4, 0.65)
ax.set_ylabel("Accuracy")
ax.set_title(f"{ticker}: accuracy over {n} walk-forward test days (bars = margin of error)")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(f"results/{ticker}_m2_accuracy.png", dpi=150)
plt.close(fig)

# ---- 8. Chart: confusion matrices for the three new models ----
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, name in zip(axes, ["random forest", "gradient boosting", "LSTM"]):
    cm = confusion_matrix(actual, guess[name], labels=[0, 1])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            dark = cm[i, j] > (cm.min() + cm.max()) / 2
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if dark else "black")
    ax.set_xticks([0, 1], ["DOWN", "UP"])
    ax.set_yticks([0, 1], ["DOWN", "UP"])
    ax.set_xlabel("Guessed")
    ax.set_ylabel("Actually happened")
    ax.set_title(f"{name}\naccuracy {accuracy_score(actual, guess[name]):.1%}")
fig.suptitle(f"{ticker}: right and wrong guesses over all test days")
fig.tight_layout()
fig.savefig(f"results/{ticker}_m2_confusion.png", dpi=150)
plt.close(fig)

print(f"\nSaved 4 files to results/ : {ticker}_m2_results.csv, {ticker}_m2_predictions.csv, {ticker}_m2_accuracy.png, {ticker}_m2_confusion.png")
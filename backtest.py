# WHAT THIS FILE DOES
#   "Pretend trading": what would have happened if we had actually followed each model's predictions?
#   No real money is involved. It just uses old prices.
#
#   The rule for every model:
#     - If the model says P(UP) > 50% for tomorrow -> we hold the fund tomorrow.
#     - Otherwise                                 -> we stay in cash tomorrow (earn 0).
#     - Every time we switch between holding and cash we pay a small fee (0.1% of our money).
#   We compare each model against BUY-AND-HOLD: buy on the first test day and never sell.
#
# HOW TO RUN (run models.py first, it creates the predictions file):
#   python3 backtest.py SPY
#   python3 backtest.py QQQ
#
# OUTPUT: results/<ticker>_backtest.png (growth of $1) and a printed table

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FEE = 0.001   # 0.1% fee each time we switch between holding and cash

ticker = sys.argv[1] if len(sys.argv) > 1 else "SPY"

preds = pd.read_csv(f"results/{ticker}_m2_predictions.csv", index_col="date", parse_dates=True)
prices = pd.read_csv(f"data/processed/{ticker}_features.csv", index_col="date", parse_dates=True)["close"]

# The return we would earn by holding the fund from today's close to tomorrow's close
next_day_return = (prices.shift(-1) / prices - 1).reindex(preds.index)

curves = {}
# Buy-and-hold: always holding, no switching (we pay one fee to buy at the start)
hold = (1 + next_day_return).cumprod() * (1 - FEE)
curves["buy and hold"] = hold

for col in [c for c in preds.columns if c.startswith("P_up_")]:
    name = col.replace("P_up_", "")
    holding = (preds[col] > 0.5).astype(int)                # 1 = hold the fund tomorrow, 0 = stay in cash
    switches = holding.diff().abs().fillna(holding.iloc[0])  # 1 on days we change position
    daily = holding * next_day_return - switches * FEE       # earn the return only when holding; pay the fee on switches
    curves[name] = (1 + daily).cumprod()

# ---- Results table ----
rows = []
for name, curve in curves.items():
    rows.append({"strategy": name, "final_value_of_$1": round(curve.iloc[-1], 3),
                 "worst_drop_from_peak": round((curve / curve.cummax() - 1).min(), 3)})
table = pd.DataFrame(rows)
table.to_csv(f"results/{ticker}_backtest.csv", index=False)
print(table.to_string(index=False))
print("\nfinal_value_of_$1: what $1 turns into over the test period (after fees).")
print("worst_drop_from_peak: the biggest fall from a previous high (closer to 0 = smoother ride).")

# ---- Chart ----
fig, ax = plt.subplots(figsize=(9, 4.5))
for name, curve in curves.items():
    ax.plot(curve.index, curve.values, label=name, lw=2.5 if name == "buy and hold" else 1.3,
            color="black" if name == "buy and hold" else None)
ax.set_ylabel("Value of $1")
ax.set_title(f"{ticker}: pretend trading on the test days (0.1% fee per switch)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"results/{ticker}_backtest.png", dpi=150)
plt.close(fig)
print(f"\nSaved results/{ticker}_backtest.csv and results/{ticker}_backtest.png")
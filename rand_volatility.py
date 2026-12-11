import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from statsmodels.graphics.tsaplots import plot_acf
from arch import arch_model
import os
import warnings

warnings.filterwarnings("ignore", message="numba is not available")
os.makedirs("figures", exist_ok=True)

########################################################################
# Data Loading and Cleaning:
########################################################################
url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXSFUS"
dat = pd.read_csv(url, parse_dates=[0], index_col=0)
dat = dat.dropna()

#########################################################################
# Exploratory Data Analysis:
#########################################################################

# Plotting The Exchange Rate Values
"""plt.plot(dat.index, dat["DEXSFUS"])
plt.title("Rand per US Dollar")
plt.xlabel("Date")
plt.ylabel("ZAR/USD")
plt.show()"""

# Plotting The Returns:
log_returns = np.log(dat["DEXSFUS"]).diff().dropna()

"""plt.plot(log_returns.index, log_returns)
plt.title("Return of Rand per US Dollar")
plt.axhline(0, color="black", linewidth=0.8)
plt.xlabel("Date")
plt.ylabel("Return")
plt.show()"""

# Plotting The Distribution:
mu = log_returns.mean()
sigma = log_returns.std()
"""plt.figure(figsize=(8, 5))
plt.hist(log_returns, bins=100, density=True, alpha=0.6, label="Daily log returns")
x = np.linspace(log_returns.min(), log_returns.max(), 500)
plt.plot(x, norm.pdf(x, mu, sigma), linewidth=2, label="Normal, same mean and sd")
plt.title("Distribution of ZAR/USD daily log returns")
plt.xlabel("Log return")
plt.ylabel("Density")
plt.legend()
plt.show()"""

print(f"Mean:            {mu:.6f}")
print(f"Std deviation:   {sigma:.6f}")
print(f"Skewness:        {log_returns.skew():.3f}")
print(f"Excess kurtosis: {log_returns.kurt():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_acf(log_returns, lags=40, ax=axes[0], title="ACF of returns")
plot_acf(log_returns**2, lags=40, ax=axes[1], title="ACF of squared returns")
plt.savefig("figures/acf_returns_vs_squared.png", dpi=150, bbox_inches="tight")
plt.show()

#######################################################################
# Model Fitting and Training.
#######################################################################

# Train and Test Split:
train = log_returns[:"2018-12-31"]
test = log_returns["2019-01-01":]

print(len(train), len(test))
print(train.index[-1], test.index[0])

# 60 Day Rolling Window of Standard Deviations:
std_vec = []
for i in range(60, len(log_returns) + 1): # Testing From Scratch.
    std_vec.append(log_returns.iloc[i - 60:i].std())

rolling_vol = log_returns.rolling(window=60).std() # What will be used.
print(np.allclose(std_vec, rolling_vol.dropna()))
rolling_forecast = rolling_vol.shift(1) # Forecast.
rolling_vol_annual = rolling_vol * np.sqrt(252)

# Exponentially Weighted Volatility:
lam = 0.94
r = log_returns.to_numpy()
ew_var = [log_returns.iloc[0:30].var()]

for i in range(30, len(r)):
    sigma_i = lam * ew_var[-1] + (1 - lam) * r[i] ** 2
    ew_var.append(sigma_i)

ew_vol = pd.Series(np.sqrt(ew_var), index=log_returns.index[29:])
ew_forecast = ew_vol.shift(1)

# GARCH(1, 1) Model:
scaled_rt = 100 * log_returns
garch_mod = arch_model(scaled_rt, mean="Constant", vol="GARCH", p=1, q=1, dist="normal")
res_garch = garch_mod.fit(first_obs="1995-03-13", last_obs="2019-01-01", disp="off")
print(res_garch.summary())

# GJR GARCH Model:
flipped_rt = -1 * scaled_rt
gjr_garch_mod = arch_model(flipped_rt, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="normal")
res_gjr_garch = gjr_garch_mod.fit(first_obs="1995-03-13", last_obs="2019-01-01", disp="off")
print(res_gjr_garch.summary())

# GARCH(1, 1) Model With t-Distributed Errors:
garch_t_mod = arch_model(scaled_rt, mean="Constant", vol="GARCH", p=1, q=1, dist="t")
res_garch_t = garch_t_mod.fit(first_obs="1995-03-13", last_obs="2019-01-01", disp="off")
print(res_garch_t.summary())

# Fitted Parameter Summary:
for name, res in [("GARCH(1,1)", res_garch), ("GJR-GARCH", res_gjr_garch), ("GARCH(1,1)-t", res_garch_t)]:
    p = res.params
    persistence = p["alpha[1]"] + p.get("gamma[1]", 0) / 2 + p["beta[1]"]
    if persistence < 1:
        half_life = np.log(0.5) / np.log(persistence)
        long_run_vol = np.sqrt(p["omega"] / (1 - persistence)) / 100 * np.sqrt(252)
        print(name, "persistence:", round(persistence, 6),
              "half-life (days):", round(half_life, 1),
              "long-run annual vol:", round(long_run_vol, 3))
    else:
        print(name, "persistence:", round(persistence, 6),
              "(integrated: no finite long-run variance)")

print("GJR gamma:", round(res_gjr_garch.params["gamma[1]"], 4),
      "p-value:", round(res_gjr_garch.pvalues["gamma[1]"], 4))
print("GARCH-t degrees of freedom:", round(res_garch_t.params["nu"], 2))

#########################################################################
# Testing The Models
#########################################################################

test_index = test.index

# Rolling Window:
rolling_test = rolling_forecast.loc[test_index]

# Exponentially Weighted:
ew_test = ew_forecast.loc[test_index]

# GARCH(1, 1):
garch_forecast = res_garch.forecast(horizon=1, start="2019-01-01", reindex=False)
garch_var = (garch_forecast.variance["h.1"] / 100**2).shift(1)
garch_test = garch_var.loc[test_index]

# GJR GARCH:
fc_gjr = res_gjr_garch.forecast(horizon=1, start="2019-01-01", reindex=False)
gjr_var = (fc_gjr.variance["h.1"] / 100**2).shift(1)
gjr_test = gjr_var.loc[test_index]

# GARCH(1, 1) With t-Distributed Errors:
fc_garch_t = res_garch_t.forecast(horizon=1, start="2019-01-01", reindex=False)
garch_t_var = (fc_garch_t.variance["h.1"] / 100**2).shift(1)
garch_t_test = garch_t_var.loc[test_index]

# Plot The Series:
plt.figure(figsize=(12, 5))
plt.plot(test_index, test.abs(), color="lightgrey", label="Absolute daily return")
plt.plot(test_index, rolling_test, label="Rolling 60-day")
plt.plot(test_index, ew_test, label="EWMA")
plt.plot(test_index, np.sqrt(garch_test), label="GARCH(1,1)")
plt.plot(test_index, np.sqrt(gjr_test), label="GJR-GARCH")
plt.title("One-day-ahead volatility forecasts, test period")
plt.xlabel("Date")
plt.ylabel("Daily volatility")
plt.legend()
plt.savefig("figures/test_forecasts.png", dpi=150, bbox_inches="tight")
plt.show()

# Forecast Evaluation:
forecasts = pd.DataFrame({
    "Rolling 60-day": rolling_test**2,
    "EWMA": ew_test**2,
    "GARCH(1,1)": garch_test,
    "GJR-GARCH": gjr_test,
}).dropna()

realised_var = test.loc[forecasts.index]**2

results = pd.DataFrame({
    "MSE": ((realised_var.values[:, None] - forecasts) ** 2).mean(),
    "QLIKE": (np.log(forecasts) + realised_var.values[:, None] / forecasts).mean(),
})
print(results)

# Forecast Evaluation Including GARCH-t:
forecasts["GARCH(1,1)-t"] = garch_t_test.loc[forecasts.index]
forecasts = forecasts.dropna()
realised_var = test.loc[forecasts.index]**2

results = pd.DataFrame({
    "MSE": ((realised_var.values[:, None] - forecasts) ** 2).mean(),
    "QLIKE": (np.log(forecasts) + realised_var.values[:, None] / forecasts).mean(),
})
print(results.sort_values("QLIKE"))

#########################################################################
# Event Analysis
#########################################################################

full_garch_vol = garch_mod.fix(res_garch.params).conditional_volatility / 100 * np.sqrt(252)

events = {
    "2008-10-01": "Global financial crisis",
    "2015-12-09": "Finance Minister Nene dismissed",
    "2017-03-30": "Finance Minister Gordhan dismissed",
    "2020-03-27": "COVID-19 and Moody's downgrade",
}

plt.figure(figsize=(12, 5))
plt.plot(full_garch_vol.index, full_garch_vol, label="GARCH(1,1) annualised volatility")
plt.axvline(pd.Timestamp("2019-01-01"), color="black", linestyle="--", label="Start of test period")
for date, label in events.items():
    plt.axvline(pd.Timestamp(date), color="red", alpha=0.5)
    plt.text(pd.Timestamp(date), full_garch_vol.max() * 0.95, label, rotation=90, fontsize=8, va="top")
plt.title("ZAR/USD volatility and key events")
plt.xlabel("Date")
plt.ylabel("Annualised volatility")
plt.legend()
plt.savefig("figures/event_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
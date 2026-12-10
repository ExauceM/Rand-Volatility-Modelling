import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from statsmodels.graphics.tsaplots import plot_acf
from arch import arch_model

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
plt.plot(dat.index, dat["DEXSFUS"])
plt.title("Rand per US Dollar")
plt.xlabel("Date")
plt.ylabel("ZAR/USD")
plt.show()

# Plotting The Returns:
log_returns = np.log(dat["DEXSFUS"]).diff().dropna()

plt.plot(log_returns.index, log_returns)
plt.title("Return of Rand per US Dollar")
plt.axhline(0, color="black", linewidth=0.8)
plt.xlabel("Date")
plt.ylabel("Return")
plt.show()

# Plotting The Distribution:
mu = log_returns.mean()
sigma = log_returns.std()
plt.figure(figsize=(8, 5))
plt.hist(log_returns, bins=100, density=True, alpha=0.6, label="Daily log returns")
x = np.linspace(log_returns.min(), log_returns.max(), 500)
plt.plot(x, norm.pdf(x, mu, sigma), linewidth=2, label="Normal, same mean and sd")
plt.title("Distribution of ZAR/USD daily log returns")
plt.xlabel("Log return")
plt.ylabel("Density")
plt.legend()
plt.show()

print(f"Mean:            {mu:.6f}")
print(f"Std deviation:   {sigma:.6f}")
print(f"Skewness:        {log_returns.skew():.3f}")
print(f"Excess kurtosis: {log_returns.kurt():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_acf(log_returns, lags=40, ax=axes[0], title="ACF of returns")
plot_acf(log_returns**2, lags=40, ax=axes[1], title="ACF of squared returns")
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
res_garch = garch_mod.fit(last_obs="2019-01-01", disp="off")
print(res_garch.summary())

# GJR GARCH Model:
flipped_rt = -1 * scaled_rt
gjr_garch_mod = arch_model(flipped_rt, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="normal")
res_gjr_garch = gjr_garch_mod.fit(last_obs="2019-01-01", disp="off")
print(res_gjr_garch.summary())





















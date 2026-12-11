# Rand Volatility Modelling

Forecasting the daily volatility of the South African rand (USD/ZAR) with rolling-window, EWMA and GARCH-family models, and comparing their out-of-sample accuracy over 2019–2026.

## Overview

The rand is one of the most volatile emerging-market currencies, and its swings are driven heavily by global risk sentiment and domestic political shocks. This project asks two questions:

1. What does the volatility of the rand look like statistically: how fat are its tails, how persistent are its shocks, and does weakening move volatility more than strengthening?
2. Which volatility model forecasts it best one day ahead?

Five models are compared: a 60-day rolling standard deviation, RiskMetrics EWMA, GARCH(1,1), GJR-GARCH and GARCH(1,1) with Student-t errors.

## Data

- **Source:** FRED series DEXSFUS (South African rand per US dollar, daily noon buying rates in New York).
- **Cleaning:** missing values (blank entries on holidays) are dropped.
- **Returns:** daily log returns, rₜ = ln(Sₜ / Sₜ₋₁). A positive return means the rand weakened.
- **Split:** chronological, with no shuffling.
  - Training: up to 31 December 2018
  - Test: 1 January 2019 onward

Two training samples are used for the GARCH models: the full history, and a sample starting on 13 March 1995, the day South Africa abolished the financial rand and unified its dual exchange rate system.

## Exploratory Analysis

- **Fat tails.** Excess kurtosis of daily returns is 13.6, far above the normal distribution's 0. Extreme moves happen much more often than a normal model allows.
- **Volatility clustering.** Raw returns show almost no autocorrelation, but squared returns are strongly autocorrelated for many lags. Calm periods follow calm periods and turbulent periods follow turbulent ones, which is exactly what GARCH models are built to capture.

![ACF of returns vs squared returns](figures/acf_returns_vs_squared.png)

## Models

| Model | Variance equation | Notes |
|---|---|---|
| Rolling 60-day | sample variance of the last 60 returns | Equal weights, sharp drop-off after 60 days |
| EWMA | σ²ₜ = λσ²ₜ₋₁ + (1 − λ)r²ₜ₋₁ | λ = 0.94 (RiskMetrics), nothing estimated |
| GARCH(1,1) | σ²ₜ = ω + αr²ₜ₋₁ + βσ²ₜ₋₁ | Normal errors |
| GJR-GARCH(1,1) | σ²ₜ = ω + (α + γIₜ₋₁)r²ₜ₋₁ + βσ²ₜ₋₁ | Iₜ₋₁ = 1 when the rand weakened, so γ > 0 means depreciation raises volatility more |
| GARCH(1,1)-t | as GARCH(1,1) | Student-t errors with ν degrees of freedom |

The rolling window and EWMA are implemented from scratch (the rolling version is checked against pandas). The GARCH models use the [`arch`](https://github.com/bashtage/arch) package, fitted on percentage returns over the training window only (`first_obs` / `last_obs`), and then filtered forward through the test period with the training parameters fixed.

All forecasts are **one step ahead** and shifted by one day, so each forecast for day t uses information up to day t − 1 only. There is no look-ahead bias.

## Evaluation

True daily variance is unobservable, so the squared return r²ₜ is used as a noisy but unbiased proxy. Two loss functions are reported (lower is better):

- **MSE** = mean of (r²ₜ − σ̂²ₜ)²
- **QLIKE** = mean of [ln σ̂²ₜ + r²ₜ / σ̂²ₜ]

QLIKE is the preferred measure. It is robust to noise in the variance proxy (Patton, 2011) and penalises under-forecasting volatility, which is the costly mistake in risk management, more than over-forecasting.

## Results

### Estimated parameters (training sample from 13 March 1995)

| Parameter | GARCH(1,1) | GJR-GARCH | GARCH(1,1)-t |
|---|---|---|---|
| α | 0.0916 | 0.0637 | 0.0770 |
| γ | – | 0.0455 (p = 0.0001) | – |
| β | 0.9084 | 0.9136 | 0.9230 |
| Persistence | 1.000 | 1.000 | 1.000 |
| ν | – | – | 6.97 |
| Log-likelihood | −7,490 | | −7,289 |
| AIC | 14,988 | | 14,589 |

ω is statistically insignificant in all three models (p-values between 0.11 and 0.25).

### Out-of-sample forecast accuracy (QLIKE, test period 2019–2026)

| Model | GARCH trained from 1980 | GARCH trained from 1995 |
|---|---|---|
| **EWMA (λ = 0.94)** | **−8.5179** | **−8.5179** |
| GJR-GARCH | −8.4996 | −8.5130 |
| GARCH(1,1) | −8.5001 | −8.5127 |
| GARCH(1,1)-t | −8.5025 | −8.5122 |
| Rolling 60-day | −8.4970 | −8.4970 |

EWMA and the rolling window involve no estimation, so their scores do not change between the two columns. EWMA also ranks first on MSE.

![Out-of-sample volatility forecasts](figures/test_forecasts.png)

## Key Findings

**1. Volatility shocks to the rand are effectively permanent.** Persistence α + β (plus γ/2 for GJR) sits at the integrated boundary of 1 in both training samples, so the dual-rand period is not what causes it. With ω insignificant and α + β = 1, GARCH(1,1) reduces exactly to EWMA. The data are in effect estimating an EWMA model, and they choose a decay factor of about 0.91 (normal errors) to 0.92 (t errors), slightly below the RiskMetrics value of 0.94. Rand volatility forgets past shocks a little faster than the industry default assumes.

**2. Rand volatility is asymmetric.** A depreciation shock raises next-day variance by α + γ = 0.109, against α = 0.064 for an appreciation of the same size: about 70% more. In the full sample the gap was about 44%, so the asymmetry has become stronger since 1995. This fits the rand's role as a risk-off currency, where sell-offs tend to be disorderly.

**3. Tails are fat even after conditioning on volatility.** The Student-t model estimates ν ≈ 7 (5.2 on the full sample) and improves the log-likelihood by about 200 points. GARCH explains part of the kurtosis through volatility clustering, but not all of it.

**4. A relevant sample matters, but EWMA still wins.** Dropping the pre-1995 dual exchange rate period improves every GARCH model's out-of-sample QLIKE and narrows the gap to EWMA considerably. GJR-GARCH becomes the best of the GARCH family once the sample is relevant. Even so, the simple EWMA forecasts best over 2019–2026, which is consistent with finding 1: when the estimated GARCH is already an EWMA, the extra parameters add estimation noise without adding structure.

**5. The differences are small.** QLIKE scores across EWMA and the GARCH models differ only in the third decimal place. A formal test, such as Diebold–Mariano, is needed before claiming any model is significantly better.

### Volatility around major events

The fitted GARCH(1,1) volatility over the full history, annualised, with key South African and global events marked:

![Event analysis](figures/event_analysis.png)

- **October 2008:** Global Financial Crisis
- **9 December 2015:** Finance Minister Nhlanhla Nene dismissed
- **30 March 2017:** Finance Minister Pravin Gordhan dismissed
- **27 March 2020:** COVID-19 sell-off and Moody's downgrade to sub-investment grade

Each event lines up with a sharp volatility spike followed by a slow decay, the persistence described in finding 1.

## Why Persistence Is So High

Two explanations are consistent with the results:

- **Structural breaks.** Shifts in the level of volatility (inflation targeting from 2000, the 2001 rand crash, 2008, the 2015–2017 political shocks) make a single-regime GARCH look integrated.
- **Long memory.** Volatility may decay more slowly than one exponential component can describe. Component GARCH or FIGARCH models are designed for this.

## Possible Extensions

- Diebold–Mariano tests of forecast accuracy between each pair of models
- EWMA with λ = 0.92, the value implied by the training-sample GARCH estimates
- GJR-GARCH with Student-t errors
- Component GARCH or FIGARCH to test for long memory
- Regime-switching GARCH or explicit break tests
- Multi-step forecasts and Value-at-Risk backtesting

## How to Run

```bash
pip install numpy pandas matplotlib statsmodels arch
python rand_volatility.py
```

Download the full DEXSFUS series from FRED as a CSV and place it in the project folder before running. The script prints the parameter estimates, persistence, half-lives and forecast comparison tables, and saves the three figures to `figures/`.

## Repository Structure

```
Rand-Volatility-Modelling/
├── rand_volatility.py
├── figures/
│   ├── acf_returns_vs_squared.png
│   ├── test_forecasts.png
│   └── event_analysis.png
└── README.md
```

## References

- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Glosten, L. R., Jagannathan, R. and Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance*, 48(5), 1779–1801.
- J.P. Morgan/Reuters (1996). *RiskMetrics Technical Document*, 4th edition.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Alexander, C. (2008). *Market Risk Analysis, Volume II: Practical Financial Econometrics*. Wiley.

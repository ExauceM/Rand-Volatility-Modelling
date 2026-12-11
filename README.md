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
| GJR-GARCH(1,1) | σ²ₜ = ω + (α + γIₜ₋₁)r²ₜ₋₁ +

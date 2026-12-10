# Rand Volatility Modelling

Modelling and forecasting the volatility of the South African rand against the US dollar, comparing four models of increasing sophistication.

**Status:** work in progress. Data, exploratory analysis and model fitting are complete; the out-of-sample forecast comparison is next.

## Data

Daily ZAR/USD spot exchange rate (series DEXSFUS) from FRED, Federal Reserve Bank of St. Louis, loaded directly by the script. Returns are daily log returns.

## Exploratory analysis

- Daily returns show clear volatility clustering, with calm and turbulent periods.
- The return distribution has fat tails compared with a normal distribution.
- Returns show little autocorrelation, but squared returns show strong, slowly decaying autocorrelation: the size of moves is predictable even though their direction is not. This motivates modelling volatility directly.

## Models

| Model | Description |
|---|---|
| Rolling 60-day standard deviation | Equal weight on the last 60 days |
| EWMA | Exponentially weighted, λ = 0.94 (RiskMetrics) |
| GARCH(1,1) | Volatility mean-reverts to a long-run level; parameters estimated by maximum likelihood |
| GJR-GARCH | Adds an asymmetric term, testing whether rand weakening raises volatility more than strengthening |

Training period: up to 31 December 2018. Test period: 2019 onwards, including the March 2020 COVID shock. GARCH parameters are estimated on the training period only; all forecasts are one day ahead and use only information available beforehand.

## Running the code

```
pip install -r requirements.txt
python rand_volatility.py
```

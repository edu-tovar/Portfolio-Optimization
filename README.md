# Portfolio Optimisation Engine

Would optimising my own portfolio have beaten simply holding every asset in equal parts? This project finds the long-only portfolio with the highest Sharpe ratio over 10 assets I hold and tests it out-of-sample.

**Short answer: no.** The optimised portfolio wins in-sample and loses out-of-sample.

## Results

| Portfolio | In-sample Sharpe | Out-of-sample Sharpe | Out-of-sample return | Out-of-sample volatility | Out-of-sample max drawdown |
|---|---|---|---|---|---|
| Equal weight | 0.67 | **0.93** | 24% | 23% | -40% |
| Optimised | **0.98** | 0.65 | 20% | 27% | -47% |

In-sample: January 2018 to December 2026. Out-of-sample: 31 January 2020 to 17 December 2026. Returns are annualised arithmetic means.

![Out-of-sample growth](walk_forward.png)

The likely reason is estimation error. Two years of daily data give a very noisy estimate of mean returns, and the optimiser concentrates the portfolio in whatever did best recently. Equal weights estimate nothing, so they avoid this error. DeMiguel, Garlappi and Uppal (2009), *Optimal Versus Naive Diversification*, report the same problem across 14 models.

Seven years is also a short sample for comparing Sharpe ratios: the gap between the two portfolios is not strong statistical evidence on its own.

## Assets

S&P 500, MSCI World and IBEX 35 (through ETFs), Samsung, Amazon, Repsol, OHLA, Nextil, Bitcoin and Ethereum.

I also hold a private markets fund, which is excluded: it has no daily market price, and its smoothed valuations would understate its volatility and make the optimiser overweight it.

## Method

1. **Data:** daily adjusted closing prices from Yahoo Finance (`yfinance`), all in euros. Assets quoted in dollars are converted with the daily EUR/USD rate. Only dates with a price for all assets are kept.
2. **Estimates:** mean vector μ and covariance matrix Σ of daily simple returns, annualised with 252 trading days. Simple returns are used because a portfolio's return is the weighted average of its assets' simple returns, which does not hold for log-returns.
3. **Optimisation:** the negative Sharpe ratio is minimised with SLSQP (`scipy.optimize`), starting from equal weights, with a 2% risk-free rate:

$$\max_w \frac{w^\top \mu - r_f}{\sqrt{w^\top \Sigma w}} \quad \text{s.t.} \quad \sum_i w_i = 1, \quad 0 \le w_i \le 1$$

4. **Walk-forward evaluation:** weights are fitted on the previous 504 days and applied to the next 63, which the optimiser has not seen. The window then moves forward and the process repeats.

## Limitations

- **Selection bias.** These are assets I hold today, so past winners are over-represented. This inflates the returns of both portfolios.
- **No transaction costs.** Weights are assumed to be rebalanced daily at no cost, which is unrealistic for the less liquid stocks.
- **Closing times differ** between Madrid, Frankfurt, London, New York and crypto markets, which distorts daily correlations.

## Next steps

- Minimum-variance portfolio, which does not need mean returns.
- Covariance shrinkage (Ledoit-Wolf) and a maximum weight per asset.
- Transaction costs.

## Run

```bash
pip install -r requirements.txt
python main.py
```
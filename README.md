# Bitcoin structural credit risk

How often does forced liquidation leave creditors with a loss? This project compares geometric Brownian motion with Merton jump diffusion for a three-year Bitcoin-backed note. Each model uses 10,000 paths and seed 42.

**Every path triggers liquidation by month 30. Only 2.16% of jump-diffusion paths leave unpaid claims.** The difference comes from the coupon reserve and the collateral cushion.

| Measure | GBM | Jump diffusion | Jump diffusion with 15% sale haircut |
|---|---:|---:|---:|
| Floor reached first | 41.52% | 50.64% | 50.64% |
| Payment shortfall | 0% | 2.16% | 11.64% |
| Expected loss (USD) | 0 | 53,063 | 298,695 |
| Model par spread (bp) | −0.08 | 9.73 | 58.46 |

![Simulated collateral paths through liquidation](results/paths.png)

## Reproduce the results

Use Python 3.10+ in this folder. The project is offline after dependency installation. The included results were generated with Python 3.10, NumPy 2.2.6, pandas 2.3.3 and Matplotlib 3.10.9.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python checks.py
python run.py
```

On Windows use `py -m venv .venv` and `.venv\Scripts\activate`. Rerunning replaces the results in this folder. The supplied plot labels assume the original terms. All amounts in the code and path tables are **USD millions**, except spot in dollars per BTC, el_usd in dollars and price_per_100 in dollars per $100 face. Rates and probabilities are decimals, spread_bp is in basis points.

## 1. Read the contract before simulating

For a single zero-coupon claim of face F, at maturity equity gets max(A−F,0). Debt gets min(A,F) = F−max(F−A,0). The shareholder owns a call and the lender effectively sells a put while holding a safe bond. Here daily monitoring and coupons make the timing of trouble matter. The simple terminal put is only intuition. See the [BIS-hosted discussion of structural credit](https://www.bis.org/ifc/publ/ifcb56_07.pdf#page=13).

Start with 1,000 × $90,000 = $90M in BTC plus $5M restricted cash against $30M notes. Book equity is $65M at face. BTC-only LTV is 33.33%. Cash earns nothing and cannot support principal or the $37.5M floor. The vehicle has no inflows or refinancing. Use 252 modeled closes a year even though BTC trades continuously.

Each 126 days pay $1.2M. The scheduled balances after four payments are $3.8M, $2.6M, $1.4M and $0.2M. On day 630 the shortfall is $1M. A forced sale counts as default and accelerates the whole claim. Exact coverage alone causes no default. A $7.2M reserve funds all six coupons. Alternatively, at 8%, debt above $5M / (3 × 0.08) = $20.833M guarantees a technical event by maturity. That is 23.15% LTV, explaining the heatmap's abrupt change.

## 2. Follow model.py from top to bottom

**Terms** sets the assumptions. The 10% annual expected price growth, 60% diffusion volatility, two jumps per year and log-jump mean −0.20 with standard deviation 0.15 are teaching scenarios, without historical calibration.

**paths** returns a 10,000 × 757 array including today. Each daily step h = 1/252 draws a Poisson count m with mean λh and independent standard normals Z and U. With Y a normal log jump of mean b and standard deviation δ, the simple jump is J = exp(Y)−1. Its mean k = exp(b+δ²/2)−1 is about −17.2%. See [MathWorks on Merton jump diffusion](https://uk.mathworks.com/help/finance/merton.html).

    Δlog A = (μ − λk − σ²/2)h + σ√h Z + m b + δ√m U

The last two terms sum m independent log jumps in one draw. The −λk correction keeps E[A(t)] = A(0) exp(μt). Cumulative sums and exponentiation convert log returns to levels. GBM drops the jump terms and correction. Seed 42 pairs the diffusion draws. The comparison holds diffusion volatility fixed, so jumps also raise annual log-return standard deviation to √(σ²+λ(b²+δ²)) ≈ 69.6%. Try GBM at 69.6% to isolate more of the shape effect.

**first_floor and waterfall** find the first close strictly below the floor and the first underfunded coupon. Take the earlier date or maturity. Check the floor first on ties. Counting previous coupons as (day−1)//126 avoids double-paying interest on a coupon date. At exit pay accrued interest pro rata using reserve first, then BTC. Pay principal from remaining BTC up to face. Ignore future coupons after acceleration. Assume instant execution at the observed price with zero base haircut. For example a day-63 drop to $20M pays $0.6M from cash and $20M principal, losing $10M. A drop to $36M instead triggers with full repayment.

**metrics** averages default indicators and separates the mutually exclusive causes. loss_pd counts paths with a payment shortfall. Loss is missed accrued interest plus unpaid principal at settlement. EL is mean undiscounted loss. LGD divides mean loss on defaulted paths by face. Thus EL/face = PD × LGD. Distance to default (dd) is mean log(A_T/F) divided by its sample standard deviation, using unrestricted paths. This is a terminal standardized cushion. With jumps a normal CDF cannot generally convert it to PD. mean_life is years to settlement.

**par_coupon** uses a separate pricing scenario. Set μ to 2 log(1+0.04/2), retain the jump law and assume zero carry. This chooses one possible pricing measure. Discount each prior coupon and final settlement at the corresponding time. Average across paths. Price per 100 uses the original 8% coupon. Bisection finds the coupon whose mean PV equals $30M, recomputing reserve timing at each guess. Spread is 10,000 × (par coupon − 0.04). Check the residual because changing the coupon can move a trigger discontinuously. Linear accrued interest slightly exceeds compound accrual between dates, explaining the near-zero negative GBM estimate. The fair coupon has enough reserve for three years, so its event probabilities differ from those for the 8% note.

## 3. Inspect results

Open [summary.csv](results/summary.csv) and compare columns. Running the simulation generates the two path-level CSVs locally. In Merton_paths.csv filter loss > 0. Each row contains the exit day, trigger, collateral, coupon count before exit, residual cash, BTC-funded interest, total interest, principal recovery, loss and discounted receipts. These are physical simulations. Price estimates in summary.csv use pricing simulations.

- paths.png stops each line at exit. A jump can skip the $7.5M protection between floor and face.
- terminal.png follows the original 1,000 BTC even after hypothetical liquidation. Red marks the classic terminal insolvency test. It does not measure realized shortfalls.
- sensitivity.png compares any trigger with floor-first events using identical shocks across cells. Increasing debt accelerates reserve depletion, which can shorten time exposed to a floor event. The two pd CSVs store exact fractions.

![Unrestricted terminal collateral](results/terminal.png)

![Default frequency by leverage and volatility](results/sensitivity.png)

## 4. Interpret and experiment

The base jump run has 5,064 floor exits and 4,936 cash exits. Only 216 paths lose money, averaging about $2.46M each. The loss frequency has a Monte Carlo standard error of about 0.15 percentage points using √(p(1−p)/10000). Model uncertainty can be much larger. The 8% coupon is well above the simulated 4.097% par rate. Early repayment limits coupon income. The model omits sale delays, fees, risk premia on crash size and frequency, and market illiquidity. Try changing haircut to 0.15 in Terms and compare EL and spread before relying on the baseline.

1. Add preferred equity paid after principal and measure how first losses move across layers.
2. Simulate mean-reverting variance correlated with BTC returns to test clustered stress.
3. Draw jump and volatility parameters from a posterior, repeating the study to obtain intervals for PD and spread.

Run `python stress.py` for the included 15% early liquidation haircut scenario in results/stress.csv. It uses the same paths and changes only sale proceeds. Loss frequency rises to 11.64% and the par spread to 58.46 bp.

## Development

This educational simulation was developed with OpenAI Codex assistance.

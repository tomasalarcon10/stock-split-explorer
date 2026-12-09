# Stock Split Explorer: What Happens to the Price Before and After a Split?

A stock split changes the number of shares, not the company. In theory it should not move the price. This project tests that with an event study on every split in my 85-company universe since 1982:
- **Abnormal returns** against each stock's home-market index;
- **Windows:** from a year before the ex-date to a year after;
- **Tests:** a cross-sectional t-test, the Boehmer-Musumeci-Poulsen test, a sign test and bootstrap intervals.

It also looks at the nominal price at which companies split, and at what happens to volatility and trading after.

All numbers come from `outputs/metrics.json`.

![Python](https://img.shields.io/badge/python-3670A0?style=flat-square&logo=python&logoColor=ffdd54)
![JavaScript](https://img.shields.io/badge/javascript-%23323330.svg?style=flat-square&logo=javascript&logoColor=%23F7DF1E)
![Plotly](https://img.shields.io/badge/Plotly-%233F4F75.svg?style=flat-square&logo=plotly&logoColor=white)

> **Read this first: this sample is biased.** These are 85 companies I chose in 2026, most of them today's mega caps, and companies split precisely because their shares rose. Every split here belongs to a firm that kept winning long enough to make my list. The results describe these companies, not the average stock. Over long horizons the survivorship bias is strong.

![CAAR](outputs/01_caar_forward_splits.png)

**What the numbers show** (147 forward splits, 1.5-for-1 or larger, beta-adjusted abnormal returns):
- **Companies split after a run-up.** In the year before the ex-date the stocks beat their beta-adjusted benchmark by 37.2% on average (median 27.6%; t = 9.9).
  - 87% of splits followed outperformance.
  - The month before alone adds 3.3%.
- **The ex-date itself is positive.**
  - Day 0 carries +1.02% (t = 4.2; BMP t = 4.8), and days −1 to +1 carry +1.43% (bootstrap 95%: 0.68% to 2.24%).
  - This is the classic ex-date effect, and it holds across all three return models.
- **The year after depends on how you measure it.**
  - Beta-adjusted, the year after is +8.8% (t = 3.2), and market-adjusted +8.6%.
  - The standard market model says −12.4%, because its intercept is estimated in the year before the run-up, when these stocks were already beating the market. Extrapolated forward, that intercept is a median +16% a year of "expected" outperformance, which the stocks then fail to deliver.
  - A long-horizon event study that keeps the intercept builds the run-up into its benchmark. I report the beta-adjusted model as the main one for that reason.
- **Buy-and-hold results are mixed.** The buy-and-hold abnormal return in the year after has a mean of +6.5% but a median of −1.0%, and only 49% of splits beat the index. A few big winners carry the average.
- **The reasons to split are visible.**
  - US-listed stocks split at a median nominal price of $100, and traded at $45 after.
  - In the 2020s the median pre-split price was $891, against $66 to $189 in earlier decades.
- **Afterward, volatility rises and dollar volume does not.**
  - Abnormal volatility in the 120 days after is higher than in the 120 days before in 67% of splits (median ratio 1.10).
  - Dollar volume falls in 66% (median ratio 0.92). Cheaper shares do not bring more trading in dollars, contrary to the "liquidity" story companies tell.

![Event paths](outputs/03_event_paths_3d.png)

---

## Why this project

**Why splits.** Splits are the cleanest test of whether a purely cosmetic change moves prices. Two explanations compete:
- **signalling** (Grinblatt, Masulis and Titman, 1984): managers split when they expect the run-up to last;
- **trading range and liquidity:** a lower price is easier to trade.

Post-split drift (Ikenberry, Rankine and Stice, 1996) is one of the classic anomalies.

**What this project adds:**
- the full event study on my own universe;
- the biases spelled out instead of hidden: the companies chosen and the model chosen;
- a dashboard to re-run it on any subset.

**How it relates to my other projects.** It uses the same 85 companies as [systematic-walk-forward-backtest](https://github.com/tomasalarcon10/systematic-walk-forward-backtest) and [portfolio-optimizer](https://github.com/tomasalarcon10/portfolio-optimizer).

## Data and events

**Source.** Yahoo Finance through yfinance, from 1980:
- daily closes, split-adjusted and dividend-adjusted;
- volumes;
- split records for 82 of the 85 companies. IHC, FAB and e& (UAE) have no history on Yahoo.

**Cleaning.** Yahoo has 222 split records for these companies; 191 are real splits with clean data.

**Records that are not splits (20).** Yahoo encodes some spin-offs and capital returns as splits, using their price-adjustment factor. Each exclusion is listed in `data/excluded_actions.json`:
- spin-offs: GE HealthCare, GE Vernova, Wabtec, Viatris, Kyndryl, Alcon, Lehman Brothers, Ameriprise, Woodside;
- ASML's 2007 synthetic buyback;
- any ratio within 2% of 1: rights issues and scrip adjustments.

**Broken price data (11).** Around these the adjusted price series is wrong:
- in nine, a daily return equal to the split ratio itself sits within two days of the ex-date, meaning the adjustment was applied on the wrong day (Shell 1989, some Toyota, Sony and QNB bonus issues);
- in two, there is a daily return beyond −75% or +100%.

**Usable events.** 177 of the 191 have at least 120 days of estimation data:
- 147 forward splits (1.5-for-1 or more);
- 26 bonus issues (stock dividends below 1.5-for-1, common in Japan, Taiwan and the Gulf);
- 4 reverse splits.

They come from 55 companies, from 1982 to April 2026. 130 of the forward splits are US listings or ADRs.

**Benchmarks:**
- S&P 500 for US listings and ADRs;
- the home index for local listings: DAX, CAC 40, IBEX, Nikkei, KOSPI, Hang Seng, Nifty 50, STI and ASX 200;
- Yahoo has no Saudi, UAE or Qatari index, so those stocks fall back to the S&P 500. That affects 6 forward splits, and dropping them changes nothing material (see the table).

## Method (`src/events.py`)

**Event day and returns.** Day 0 is the ex-date. Returns come from dividend- and split-adjusted prices, so the mechanical drop in price on the ex-date is not counted as a return.

**Estimation window:** days −500 to −251, which ends before the run-up window starts. At least 120 valid days are required.

**Three abnormal-return models:**
- **Market model:** AR = r − (alpha + beta × r_m), with alpha and beta from the estimation window.
- **Beta-adjusted:** AR = r − beta × r_m, with the intercept set to zero. This is the main model for windows longer than a few days.
- **Market-adjusted:** AR = r − r_m.

**Tests for each window:**
- **Cross-sectional t-test** of the mean CAR.
- **Boehmer, Musumeci and Poulsen (1991):** CARs standardised by each stock's estimation-window volatility, with a cross-sectional variance that is robust to the event changing volatility. The standardisation omits the forecast-error adjustment, which is negligible over 250 estimation days.
- **Sign test** against 50%.
- **Bootstrap** 95% interval of the mean (10,000 resamples).

**Long-horizon measures:** buy-and-hold abnormal returns (compounded stock return minus compounded index return).

**Volatility and volume:**
- the volatility ratio compares the standard deviation of abnormal returns over days +1 to +120 against −120 to −1;
- the dollar-volume ratio compares median daily dollar volume over +1 to +60 against −60 to −1.

## Results by group

Beta-adjusted mean CAR, with the BMP t-statistic in brackets.

| Group | Splits | Year before [−250,−1] | Ex-date [0] | Around [−1,+1] | Year after [+1,+250] |
|---|---|---|---|---|---|
| Forward splits | 147 | +37.2% (12.5) | +1.02% (4.8) | +1.43% (3.7) | +8.8% (3.4) |
| Forward, US-listed and ADRs | 130 | +38.1% (12.7) | +1.06% (4.6) | +1.42% (3.4) | +8.7% (3.2) |
| Forward, home market listings | 17 | +12.7% (1.0, 5 with data) | +0.71% (1.2) | +1.60% (1.3) | +10.4% (1.8, 6 with data) |
| Forward, before 2000 | 77 | +34.5% (10.3) | +1.03% (3.4) | +1.69% (3.2) | +11.0% (3.1) |
| Forward, 2000 and later | 70 | +40.8% (7.4) | +1.01% (3.4) | +1.13% (1.9) | +6.0% (1.8) |
| Forward, ratio 2-for-1 or less | 104 | +35.6% (10.8) | +1.02% (3.8) | +1.06% (2.6) | +8.2% (2.9) |
| Forward, ratio above 2-for-1 | 43 | +41.2% (6.6) | +1.02% (2.9) | +2.34% (2.6) | +10.3% (1.9) |
| Forward, local index benchmark only | 141 | +37.2% (12.5) | +1.01% (4.7) | +1.46% (3.7) | +8.8% (3.4) |
| Bonus issues | 26 | +24.2% (3.5) | +0.76% (1.6) | +1.00% (1.4) | +2.5% (0.5) |
| Reverse splits | 4 | +22.2% (2.1) | −1.23% (−0.6) | −2.64% (−3.4) | −15.0% (−2.2) |

**Reading it:**
- **Counts.** Where a window needs data the stock does not have, the window's count is lower than the group's.
- **The same forward splits under each model:**

| Model | Year before | Ex-date | Around | Year after |
|---|---|---|---|---|
| Market model | +15.4% | +0.93% | +1.18% | −12.4% |
| Beta-adjusted | +37.2% | +1.02% | +1.43% | +8.8% |
| Market-adjusted | +40.0% | +1.14% | +1.50% | +8.6% |

The short windows agree across models; the long ones depend on the intercept.

![Ex-date zoom](outputs/02_ex_date_zoom.png)

![Windows by group](outputs/04_windows_by_group.png)

![Nominal price](outputs/05_nominal_price_before_split.png)

![After the split](outputs/06_after_the_split.png)

## The dashboard (`dashboard.html`)

**Event study.** Choose:
- the split type, the listing, the years and the model;
- any window from 250 days before to 250 days after.

The page recomputes in the browser:
- the cumulative average abnormal return with a 95% band;
- the mean and median CAR;
- the t and BMP statistics;
- the share of positive CARs;
- the distribution of CARs.

**One split.** Pick any event, for example NVIDIA's 10-for-1 in June 2024, to see:
- the price as it actually traded (with the drop on the ex-date) next to the split-adjusted price;
- that split's abnormal-return path under two models.

## Files

| Path | What it is |
|---|---|
| `data/universe.json` | The 85 companies and the market index for each exchange |
| `data/excluded_actions.json` | Yahoo "split" records that are spin-offs or capital returns, with reasons |
| `data/raw/` | Downloaded prices (not committed; run `src/download.py`) |
| `src/download.py` | Prices, volumes and split histories from yfinance |
| `src/events.py` | Event construction, data checks, abnormal-return models, tests |
| `src/report.py` | Groups and windows; writes `outputs/metrics.json` and the per-event file for the dashboard |
| `src/charts.py` | Charts and `dashboard.html` |
| `src/dashboard_template.html` | The dashboard |
| `tests/` | Python tests and the dashboard parity test |

## Reproduce

```
pip install -r requirements.txt
python src/download.py
python src/report.py && python src/charts.py
pytest -q tests/test_events.py
node tests/dashboard_test.js    # Playwright
```

## Verification

**8 tests pass.** They cover:
- rebuilding the nominal price from Yahoo's split-adjusted prices across two splits;
- the split-type classification;
- the market model recovering a known beta and volatility;
- the event study finding a planted +2% abnormal return on day 0 and nothing in the month before (300 simulated events);
- the BMP test rejecting a true null 1% to 10% of the time in 200 simulated studies;
- windows using only events with complete data;
- buy-and-hold compounding;
- thin estimation windows being rejected.

**Dashboard parity:** the JavaScript reproduces Python for 8 combinations of filters, models and windows: the full CAAR path and every window statistic. That is 16,104 values, worst relative gap 2.9e-15.

## Limitations

- **Selection and survivorship.** The universe is 85 companies chosen today. This inflates the long-horizon results and limits what the year after can say about splits in general.
- **No announcement dates.** Yahoo has no split announcement dates. The announcement effect documented in the literature, which comes weeks before the ex-date, is spread across the "month before" window here rather than measured on its own day.
- **Overlapping events.** Several splits cluster in time (late 1990s, 2020 to 2024) and some stocks split several times. Cross-sectional tests assume independent events, so their t-statistics are optimistic for long windows.
- **Gulf benchmarks.** Saudi, UAE and Qatari stocks are benchmarked to the S&P 500 because Yahoo has no local index for them.
- **Price data quality.** 11 events were dropped for broken split adjustments, and others may remain undetected in older data.

## Sources

- Fama, E., Fisher, L., Jensen, M. and Roll, R. (1969). The adjustment of stock prices to new information. *International Economic Review* 10(1).
- Grinblatt, M., Masulis, R. and Titman, S. (1984). The valuation effects of stock splits and stock dividends. *Journal of Financial Economics* 13(4).
- Ohlson, J. and Penman, S. (1985). Volatility increases subsequent to stock splits. *Journal of Financial Economics* 14(2).
- Ikenberry, D., Rankine, G. and Stice, E. (1996). What do stock splits really signal? *Journal of Financial and Quantitative Analysis* 31(3).
- Boehmer, E., Musumeci, J. and Poulsen, A. (1991). Event-study methodology under conditions of event-induced variance. *Journal of Financial Economics* 30(2).
- MacKinlay, A. C. (1997). Event studies in economics and finance. *Journal of Economic Literature* 35(1).
- Barber, B. and Lyon, J. (1997). Detecting long-run abnormal stock returns. *Journal of Financial Economics* 43(3).
- Yahoo Finance via `yfinance` (prices, volumes, split records).

## Development process and use of AI

I chose the problem from my portfolio list and decided on the scope:
- my own 85 companies, with the bias stated up front;
- three abnormal-return models;
- robust tests;
- the volatility and volume follow-up.

I built it with Claude (Anthropic) as a coding assistant. Claude wrote:
- the event-study code;
- the data checks;
- the charts;
- the dashboard;
- the tests.

I ran the download on my own machine.

**The data needed more cleaning than expected:**
- **Spin-offs recorded as splits.** Yahoo encodes spin-offs (GE HealthCare, Kyndryl and others) as splits; they are now excluded with their reasons listed.
- **Mistimed adjustments.** Some split adjustments sit on the wrong day; Shell's 1989 2-for-1 showed up as a +99% return. A check now drops such events.

**The market model's year-after result was the biggest surprise.** At −12% it contradicted the market-adjusted +9%. Tracing it showed the estimated intercept carrying the pre-split outperformance forward. That is why the README reports the beta-adjusted model as the main one and shows all three.

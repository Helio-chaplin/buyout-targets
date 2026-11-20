# Can public data spot the next private equity buyout?

Semester project for *Advanced Data Analytics* (HEC Lausanne, autumn 2026).
Author: **Helio Chaplin**.

Private equity funds take about thirty US-listed companies private every year, usually
well above the last share price. This project tests whether a model trained on free
public data can rank next year's buyout targets, and whether buying the 50 top-ranked
shares each year would have earned that premium.

| What | Where |
|---|---|
| Paper | [`paper.pdf`](paper.pdf), with twelve further tables in [`paper/supplement.pdf`](paper/supplement.pdf) |
| Recording (15 minutes) | `recording.mp4`, added before submission |
| Code | five notebooks in [`notebooks/`](notebooks), one per stage, and the shared module [`code/helpers.py`](code/helpers.py) |
| Data | [`data/`](data); sources and licences are listed below |
| Packages | [`requirements.txt`](requirements.txt) |

## How to reproduce

**1. Install.**

```bash
pip install -r requirements.txt
```

**2. Run the five notebooks, in this order.** Each one runs from top to bottom in a fresh kernel.

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_get_data.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_labels.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_panel.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_models.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/05_backtest.ipynb
```

Or open them in JupyterLab and choose *Run All* in each. Each notebook reads files and
writes files, so any one of them can also be run on its own.

**3. How long it takes and what it needs.**

| Notebook | What it does | Time |
|---|---|---|
| `01_get_data` | downloads every raw input, or reports what is already there | 10 seconds |
| `02_labels` | merger filings, text rule, reading decisions, deal list | 10 seconds |
| `03_panel` | point-in-time statements, universe, features, labels, PCA, k-means | 30 seconds |
| `04_models` | five rankers, walk-forward test 2016 to 2025, checks | 5 to 6 minutes |
| `05_backtest` | twelve-month returns, top-50 portfolios, benchmarks | 15 seconds |
| All five | | 6 to 7 minutes |

Measured on 2 cores without a GPU. **Nothing beyond the course workspace is needed**: no
GPU, no paid data, no API key, and about 1.5 GB of memory at the peak. Tested with
Python 3.12, pandas 3.1, scikit-learn 1.9 and TensorFlow 2.21.

**4. What it produces.** Every figure of the paper in `figures/`, every table and every
number quoted in its text in `tables/`, and the data files `deals.csv`, `panel.csv.gz`,
`predictions.csv.gz` and `returns.csv.gz` in `data/`. The paper is compiled from those
files (see [`paper/README.md`](paper/README.md)).

**Reproducibility.** All random steps use seed 42. A fresh clone with a fresh install
reproduced every table and every number of the paper exactly (tested on 20 November 2026).
The neural network is seeded as well, but TensorFlow can differ in the last digits between
machines, so its hit count can move by one or two.

**Downloading the data again** is not needed: the downloaded files are in `data/raw/`.
To do it anyway, set `REFRESH = True` in the first code cell of `01_get_data.ipynb` and put
your e-mail address in the environment variable `SEC_CONTACT` first (the SEC asks automated
clients to identify themselves). It takes about four hours, because the SEC limits automated
requests. Filings made after 31 October 2026 are only included if `END` is changed too, and
the numbers will then differ from the paper.

## Where the data came from

| Source | Used for | Licence and what is stored here |
|---|---|---|
| [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces): full-text search, filings, XBRL "frames" and "companyfacts", submissions | deal labels, financial statements, industry codes, delisting forms, CUSIP numbers | Public information of the US government, free to use and redistribute. Stored in `data/raw/`. The full filing texts (0.6 GB) are not stored; `01_get_data` keeps the few facts the rules need. |
| [SEC fails-to-deliver data](https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data) | month-end prices that include delisted shares | Public information of the US government. Stored as `data/raw/ftd_month_end.csv.gz`. |
| [FRED](https://fred.stlouisfed.org/series/BAA10Y), series `BAA10Y` | credit spread | The underlying yields belong to Moody's and may not be redistributed. Only the June average of each year (one number per year) is stored, in `data/raw/credit_spread_june.csv`. `01_get_data` downloads the series again with `REFRESH = True`. |
| [Kenneth R. French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), 12 industry portfolios | industry definitions (SIC ranges) | Free for research use with attribution. Stored as `data/raw/ff12_sic_ranges.csv`. |
| [Yahoo Finance](https://finance.yahoo.com) through the `yfinance` package | adjusted prices of shares that still trade, two index funds | Yahoo's terms do not allow redistribution, so the price file is **not** in the repository. `01_get_data` downloads it with `REFRESH = True`. The repository stores the twelve-month returns computed from it (`data/returns.csv.gz`), and `05_backtest` runs from those when the price file is absent. |

`data/deals.csv` and `data/review/` are my own work and may be reused with attribution.

## Result in short

**Ranking works, for the non-linear models.** Tested walk-forward on 2016 to 2025, each model
names 50 companies a year, 500 in total. Luck would put 5.0 real buyout targets among them.

| Ranker | Targets among 500 picks | Times luck |
|---|---|---|
| "Cheap and cash-rich" screen | 3 | 0.6 |
| Logistic regression | 10 | 2.0 |
| Gradient boosting | 25 | 5.0 |
| Neural network | 23 | 4.6 |

Most of that edge is one fact, which the models worked out from accounting ratios: funds buy
mid-sized software companies. Random picks of the same industry and size as the boosting list
would find 17.1 targets, and the model finds 25. A straight-line model misses the
fact because it cannot say "in between" about size.

**Trading on it does not.** The top-50 portfolio of the boosting model earned 16.6% a year,
the companies it was picked from 17.3%. Two or three targets among 50 names do not
move a portfolio, and a list that is 56% software rises and falls with software.

![Targets found as the list gets longer](figures/fig4_gains.png)

## What is in the repository

```
paper.pdf               the paper
README.md               this file
requirements.txt        packages needed to run the code
code/helpers.py         functions shared by the notebooks (imported, never copied)
notebooks/              01_get_data, 02_labels, 03_panel, 04_models, 05_backtest
data/
  sponsors.csv          the 68 private equity sponsors and how their names are searched
  review/               every classification decision, with a one-line reason
  raw/                  downloaded inputs (see "Where the data came from")
  deals.csv             the deal list: 656 buyouts, with buyer type, date and filing link
  takeovers_any.csv     every merger event, for the robustness check
  panel.csv.gz          one row per company and cohort: features and labels
  predictions.csv.gz    walk-forward scores of every model
  returns.csv.gz        twelve-month return of every company-year in the test
  live_2026.csv         the ranking of cohort 2026 (outcome known on 30 June 2027)
figures/                every figure of the paper (PDF and PNG), written by the notebooks
tables/                 every table of the paper and every number quoted in its text
paper/                  paper.tex, supplement.tex, supplement.pdf and how to compile
```

| Paper item | Produced by |
|---|---|
| Figure 1 (deals per year), deal counts | `02_labels.ipynb` |
| Table 1 (universe), Figure 2 (targets vs others), Figure 3 (PCA) | `03_panel.ipynb` |
| Table 2 (model results), Table 3 (other labels), Figure 4 (gains), Figure 5 (importance) | `04_models.ipynb` |
| Table 4 (backtest), Figure 6 (value of $1) | `05_backtest.ipynb` |
| Supplement, Tables S1 to S12 | `03_panel.ipynb`, `04_models.ipynb`, `05_backtest.ipynb` |

## Use of AI tools

The code, the classification of filings and a first draft of the paper were produced
with Claude (Anthropic), at my request and under my direction. The details are in
Appendix A of the paper, as the course rules require. Each code file says so at the top.

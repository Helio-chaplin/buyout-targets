# Can public data spot the next private equity buyout?

Semester project for *Advanced Data Analytics* (HEC Lausanne, autumn 2026).
Author: **Helio Chaplin**.

Private equity funds take about thirty US-listed companies private every year, usually
well above the last share price. This project asks two things:

1. Can a model trained on free public data rank next year's buyout targets?
2. Would buying the 50 top-ranked shares each year have captured the premium?

The paper is [`paper/paper.pdf`](paper/paper.pdf), with further tables in
[`paper/supplement.pdf`](paper/supplement.pdf). The recording is linked at the bottom.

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
README.md               this file
requirements.txt        packages needed to run the code
code/helpers.py         functions shared by the notebooks (imported, never copied)
notebooks/
  01_get_data.ipynb     downloads every raw input (or reports what is already there)
  02_labels.ipynb       merger filings -> text rule -> every flagged filing read -> deal list
  03_panel.ipynb        point-in-time statements, universe, features, labels, PCA, k-means
  04_models.ipynb       five rankers, walk-forward test 2016 to 2025, importance, checks
  05_backtest.ipynb     twelve-month returns, top-50 portfolios, benchmarks
data/
  sponsors.csv          the 68 private equity sponsors and how their names are searched
  review/               every classification decision, with a one-line reason
  raw/                  downloaded inputs (see "Data and licences")
  deals.csv             the deal list: 656 buyouts, with buyer type, date and filing link
  takeovers_any.csv     every merger event, for the robustness check
  panel.csv.gz          one row per company and cohort: features and labels
  predictions.csv.gz    walk-forward scores of every model
  returns.csv.gz        twelve-month return of every company-year in the test
  live_2026.csv         the ranking of cohort 2026 (outcome known on 30 June 2027)
figures/                every figure of the paper (PDF and PNG), written by the notebooks
tables/                 every table of the paper and every number quoted in its text
paper/                  paper.tex, paper.pdf, supplement.pdf (twelve further tables) and how to compile
```

Each stage reads files and writes files, so each notebook can be run on its own.

| Paper item | Produced by |
|---|---|
| Figure 1 (deals per year), deal counts | `02_labels.ipynb` |
| Table 1 (universe), Figure 2 (targets vs others), Figure 3 (PCA), cohort and cluster tables | `03_panel.ipynb` |
| Table 2 (model results), Table 3 (other labels), Figure 4 (gains), Figure 5 (importance), settings, hits | `04_models.ipynb` |
| Table 4 (backtest), Figure 6 (value of $1), return coverage, yearly returns | `05_backtest.ipynb` |
| Supplement, Tables S1 to S12 | `03_panel.ipynb`, `04_models.ipynb`, `05_backtest.ipynb` |

## How to run

```bash
pip install -r requirements.txt          # in the course workspace most packages are already there
jupyter nbconvert --to notebook --execute --inplace notebooks/01_get_data.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_labels.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_panel.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_models.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/05_backtest.ipynb
```

Or open the notebooks in JupyterLab and choose *Run All* in each, in this order.

**Run time**, measured on a 2-core machine without a GPU:

| Notebook | With the files in `data/raw/` (default) | Fresh download |
|---|---|---|
| `01_get_data` | 10 seconds | about 4 hours (the SEC limits automated requests) |
| `02_labels` | 10 seconds | |
| `03_panel` | 30 seconds | |
| `04_models` | 5 to 6 minutes | |
| `05_backtest` | 15 seconds | |
| All five | 6 to 7 minutes | |

Allow twice as long on a small or busy workspace.

For a fresh download set `REFRESH = True` in the first code cell of `01_get_data.ipynb`
and put your e-mail address in the environment variable `SEC_CONTACT` first (the SEC
asks automated clients to identify themselves). A fresh download will see filings made
after 31 October 2026 only if `END` is changed too, and numbers will then differ from
the paper.

**Reproducibility.** All random steps use seed 42. The logistic regression, the tree
and the boosting model give the same numbers on every run. The neural network is
seeded as well, but TensorFlow can differ in the last digits between machines, so its
hit count can move by one or two.

## Data and licences

| Source | Used for | Licence and what is stored here |
|---|---|---|
| [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces): full-text search, filings, XBRL "frames" and "companyfacts", submissions | deal labels, financial statements, industry codes, delisting forms, CUSIP numbers | Public information of the US government, free to use and redistribute. Stored in `data/raw/`. The full filing texts (0.6 GB) are not stored; `01_get_data` keeps the few facts the rules need. |
| [SEC fails-to-deliver data](https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data) | month-end prices that include delisted shares | Public information of the US government. Stored as `data/raw/ftd_month_end.csv.gz`. |
| [FRED](https://fred.stlouisfed.org/series/BAA10Y), series `BAA10Y` | credit spread | The underlying yields belong to Moody's and may not be redistributed. Only the June average of each year (one number per year) is stored, in `data/raw/credit_spread_june.csv`. `01_get_data` downloads the series again with `REFRESH = True`. |
| [Kenneth R. French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), 12 industry portfolios | industry definitions (SIC ranges) | Free for research use with attribution. Stored as `data/raw/ff12_sic_ranges.csv`. |
| [Yahoo Finance](https://finance.yahoo.com) through the `yfinance` package | adjusted prices of shares that still trade, two index funds | Yahoo's terms do not allow redistribution, so the price file is **not** in the repository. `01_get_data` downloads it with `REFRESH = True`. The repository stores the twelve-month returns computed from it (`data/returns.csv.gz`), and `05_backtest` runs from those when the price file is absent. |

`data/deals.csv` and `data/review/` are my own work and may be reused with attribution.

## Use of AI tools

The code, the classification of filings and a first draft of the paper were produced
with Claude (Anthropic), at my request and under my direction. The details are in
Appendix A of the paper, as the course rules require. Each code file says so at the top.

## Recording

The link to the recording will be added here before submission.

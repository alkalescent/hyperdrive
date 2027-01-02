# hyperdrive

| <img src="https://raw.githubusercontent.com/alkalescent/hyperdrive/master/img/nasa_5mb_cropped.gif" width="250" /> | **_hyperdrive_**: an algorithmic trading library |
| -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |

[![Release](https://github.com/alkalescent/hyperdrive/actions/workflows/release.yml/badge.svg)](https://github.com/alkalescent/hyperdrive/actions/workflows/release.yml)
[![Pull Request](https://github.com/alkalescent/hyperdrive/actions/workflows/pr.yml/badge.svg)](https://github.com/alkalescent/hyperdrive/actions/workflows/pr.yml)
[![PyPI version](https://badge.fury.io/py/hyperdrive.svg)](https://pypi.org/project/hyperdrive/)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Downloads](https://static.pepy.tech/personalized-badge/hyperdrive?period=total&units=international_system&left_color=red&right_color=red&left_text=downloads)](https://pepy.tech/project/hyperdrive)

**_hyperdrive_** is an algorithmic trading library that powers quant research firm [<img src="https://algotrade.io/assets/logo-small.svg" width="16" /> **Algotrade.io**](https://algotrade.io).

Unlike other backtesting libraries, _`hyperdrive`_ specializes in data collection and quantitative research.

## ✨ Features

- **Data Collection**: Aggregate market data from Polygon, Alpaca, BLS, Bitview, and Bitcoin's block headers
- **Sentiment**: News sentiment, SEC filings, and Wikipedia page views, with measures that use no later data
- **Cloud Storage**: Seamless S3 integration for historical data
- **Backtesting**: Strategy testing with [vectorbt](https://vectorbt.dev/)
- **AI/ML**: Machine learning predictions with AutoGluon
- **Exchange Support**: Trade on Binance, Alpaca, and Kraken
- **CI/CD Ready**: GitHub Actions workflows for automated data updates

## 💖 Support

Love this tool? Your support means the world! ❤️

<table align="center">
  <tr>
    <th>Currency</th>
    <th>Address</th>
    <th>QR</th>
  </tr>
  <tr>
    <td><strong>₿ BTC</strong></td>
    <td><code>bc1qwn7ea6s8wqx66hl5rr2supk4kv7qtcxnlqcqfk</code></td>
    <td><img src="assets/qr_btc.png" width="80" /></td>
  </tr>
  <tr>
    <td><strong>Ξ ETH</strong></td>
    <td><code>0x7cdB1861AC1B4385521a6e16dF198e7bc43fDE5f</code></td>
    <td><img src="assets/qr_eth.png" width="80" /></td>
  </tr>
  <tr>
    <td><strong>ɱ XMR</strong></td>
    <td><code>463fMSWyDrk9DVQ8QCiAir8TQd4h3aRAiDGA8CKKjknGaip7cnHGmS7bQmxSiS2aYtE9tT31Zf7dSbK1wyVARNgA9pkzVxX</code></td>
    <td><img src="assets/qr_xmr.png" width="80" /></td>
  </tr>
  <tr>
    <td><strong>◈ BNB</strong></td>
    <td><code>0x7cdB1861AC1B4385521a6e16dF198e7bc43fDE5f</code></td>
    <td><img src="assets/qr_bnb.png" width="80" /></td>
  </tr>
</table>

## 📦 Installation

### PyPI (Recommended)

```bash
pip install hyperdrive -U
```

Or with uv:

```bash
uv pip install hyperdrive
```

This installs what collecting and storing data and most calculations need (28 packages, 0.4 GB). Extras add the rest:

| Extra      | For                                                 | Adds                                                      |
| ---------- | --------------------------------------------------- | --------------------------------------------------------- |
| `trade`    | `Exchange`, `Broker`, `OrderGuard`, and `Rebalance` | python-binance, robin-stocks                              |
| `backtest` | `History`                                           | vectorbt, scikit-learn (0.4 GB)                           |
| `ml`       | `Precognition`                                      | AutoGluon (1.5 GB, more on Linux)                         |
| `news`     | `NewsModel` and `NewsTrainer`                       | torch, transformers, scikit-learn (0.6 GB, more on Linux) |
| `math`     | `smooth` and `generate_icosphere` of `Calculus`     | scipy, icosphere                                          |
| `sheets`   | `scripts/update_spreadsheet.py`                     | gspread                                                   |
| `browser`  | the Glassnode client, which is switched off         | selenium                                                  |
| `all`      | everything above                                    | 279 packages and 2 GB, more on Linux                      |

Name the ones you use, in quotes:

```bash
pip install "hyperdrive[trade,backtest]" -U
```

Code that needs a missing extra stops with an `ImportError` that holds the command to install it.

### From Source

Clone the repository and install in development mode:

```bash
git clone https://github.com/alkalescent/hyperdrive.git
cd hyperdrive
make install DEV=1  # Install with every extra and the dev dependencies
```

## 🚀 Examples

Most clients take their keys as arguments, and read them from environment variables otherwise.

### 1. Storing data

Pre-requisites:

- a Polygon API key
- an AWS account and an S3 bucket

Environment Variables:

- `POLYGON`
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_DEFAULT_REGION`
- `S3_BUCKET`

```python
from hyperdrive.DataSource import MarketData, Polygon

# Polygon() reads its token from POLYGON

symbol = "TSLA"
timeframe = "7d"

md = MarketData()
poly = Polygon()

poly.save_ohlc(symbol=symbol, timeframe=timeframe)
df = md.get_ohlc(symbol=symbol, timeframe=timeframe)

print(df)
```

Output of a run in 2021 (a current one also has the columns `Avg` and `Trades`):

```
           Time     Open       High      Low    Close       Vol
2863 2021-11-10  1010.41  1078.1000   987.31  1067.95  42802722
2864 2021-11-11  1102.77  1104.9700  1054.68  1063.51  22396568
2865 2021-11-12  1047.50  1054.5000  1019.20  1033.42  25573148
2866 2021-11-15  1017.63  1031.9800   978.60  1013.39  34775649
2867 2021-11-16  1003.31  1057.1999  1002.18  1054.73  26542359
```

### 2. Creating a model

Much of this code is still closed-source, but you can take a look at the [`Historian` class in the `History` module](https://github.com/alkalescent/hyperdrive/blob/master/hyperdrive/History.py) for some ideas.

### 3. Backtesting a strategy

We use [_vectorbt_](https://vectorbt.dev/) to backtest strategies. It comes with `pip install "hyperdrive[backtest]"`.

```python
from hyperdrive import Constants as C
from hyperdrive.DataSource import MarketData
from hyperdrive.History import Historian

hist = Historian()
md = MarketData()

symbol = "TSLA"
timeframe = "1y"

df = md.get_ohlc(symbol=symbol, timeframe=timeframe)

holding = hist.from_holding(df[C.CLOSE])
signals = hist.get_optimal_signals(df[C.CLOSE])
my_strat = hist.from_signals(df[C.CLOSE], signals)

metrics = [
    "Total Return [%]",
    "Benchmark Return [%]",
    "Max Drawdown [%]",
    "Max Drawdown Duration",
    "Total Trades",
    "Win Rate [%]",
    "Avg Winning Trade [%]",
    "Avg Losing Trade [%]",
    "Profit Factor",
    "Expectancy",
    "Sharpe Ratio",
    "Calmar Ratio",
    "Omega Ratio",
    "Sortino Ratio",
]

holding_stats = holding.stats()[metrics]
my_strat_stats = my_strat.stats()[metrics]

print(f"Buy and Hold Strat\n{'-' * 42}")
print(holding_stats)

print(f"My Strategy\n{'-' * 42}")
print(my_strat_stats)

# holding.plot()
my_strat.plot()
```

Output:

```
Buy and Hold Strat
------------------------------------------
Total Return [%]                138.837436
Benchmark Return [%]            138.837436
Max Drawdown [%]                 36.246589
Max Drawdown Duration    186 days 00:00:00
Total Trades                             1
Win Rate [%]                           NaN
Avg Winning Trade [%]                  NaN
Avg Losing Trade [%]                   NaN
Profit Factor                          NaN
Expectancy                             NaN
Sharpe Ratio                      2.206485
Calmar Ratio                      6.977133
Omega Ratio                       1.381816
Sortino Ratio                     3.623509
Name: Close, dtype: object

My Strategy
------------------------------------------
Total Return [%]                364.275727
Benchmark Return [%]            138.837436
Max Drawdown [%]                  35.49422
Max Drawdown Duration    122 days 00:00:00
Total Trades                             6
Win Rate [%]                          80.0
Avg Winning Trade [%]            52.235227
Avg Losing Trade [%]             -3.933059
Profit Factor                     45.00258
Expectancy                      692.157004
Sharpe Ratio                      4.078172
Calmar Ratio                     23.220732
Omega Ratio                       2.098986
Sortino Ratio                     7.727806
Name: Close, dtype: object
```

This example finds its signals in hindsight: they use prices from after each trade. Its return is no forecast.

<img src="https://raw.githubusercontent.com/alkalescent/hyperdrive/master/img/my_strat.png">

### 4. Executing an order

Pre-requisites:

- `pip install "hyperdrive[trade]"`
- a Binance.US API key and its secret, with permission to trade

Environment Variables:

- `BINANCE_KEY`
- `BINANCE_SECRET`

```python
from pprint import pprint
from hyperdrive.Exchange import Binance

# Binance() reads its key and secret from BINANCE_KEY and BINANCE_SECRET

bn = Binance()

# A live order: spends 45% of your free USD, less the 0.1% fee, on BTC.
# With test=True, Binance only checks it
order = bn.order("BTC", "USD", "BUY", 0.45)

pprint(order)
```

It prints Binance's answer, with the order's ID, status, and fills.

### 5. Analyzing sentiment

Environment Variables:

- `POLYGON` for news
- `EDGAR_IDENTITY` for filings: a name and an email address, which the SEC asks of every program. They are sent to the SEC only

```python
from hyperdrive import Constants as C
from hyperdrive.DataSource import Edgar, Polygon, Wikimedia
from hyperdrive.Sentiment import Analyst

analyst = Analyst()

# Attention: 0 is an ordinary day, 0.7 about twice the usual page views
views = Wikimedia().get_page_views("Tesla, Inc.", timeframe="1y")
attention = analyst.get_abnormal_attention(views.set_index(C.TIME)[C.VIEWS])

# News: the mean sentiment of each day's articles, from -1 to 1
news = Polygon().get_news(symbol="TSLA", timeframe="1m")
scores = analyst.get_daily_scores(news)

# Filings: how similar the risk factors are to those of the year before
filings = Edgar().get_filing_texts("TSLA", timeframe="5y", forms=["10-K"])
changes = analyst.compare_filings(filings, C.RISKS)

print(attention.tail())
print(scores.tail())
print(changes[[C.TIME, C.COSINE, C.JACCARD]])
```

A later value never changes an earlier result. The page views of a day are known after it ends, a score at the day's close, and a filing may come after the close of its day.

- **News Archive**: `scripts/update_news.py polygon` (or `alpaca`) stores every article of the past week in your bucket, one file per day and provider. Add a first day, as in `2025-06-01`, to fill in the history. `sec` does the same for the earnings releases of all companies, and `sec-all` for their releases on every item of an 8-K. A day takes one request for each 8-K filing, about 230 on a usual day
- **News Model**: `NewsModel().score_articles(articles, {"TSLA": "Tesla"})` scores each article for its company, by its title and summary, with a [pinned open model](https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c), after `pip install "hyperdrive[news]"`. `NewsTrainer` fits a light classifier on top of it to a provider's own labels, and measures how well they agree
- **Scores Only**: `analyst.get_score_table(articles, NewsModel().revision)` keeps the daily scores apart from the articles, without any title, text, link, or article number
- **Press Releases**: `Edgar().get_releases("TSLA", item="2.02")` returns the earnings releases attached to 8-K filings, with the time in UTC at which the SEC took them
- **Text Models**: `analyst.get_text_score(text, scorer)` scores a text with your own model, a function that returns a score from -1 to 1 for each passage of a list
- **Delisted Companies**: `Edgar` takes their CIK, the SEC's company number, in place of a symbol
- **Crypto**: `AlternativeMe().get_fear_greed()` returns the daily [Crypto Fear and Greed index](https://alternative.me/crypto/fear-and-greed-index/) of alternative.me, which asks to be named next to any display of its data

## 🏗️ Architecture

### Project Structure

```
hyperdrive/
├── hyperdrive/              # Core package
│   ├── DataSource.py       # Market data: the shared class and every provider
│   ├── sources/            # One module per provider (Polygon, Alpaca, SEC, Wikimedia, ...)
│   ├── Sentiment.py        # Measures of attention, news, and filings
│   ├── Exchange.py         # Trading integrations (Binance, Alpaca, Kraken)
│   ├── History.py          # Backtesting with vectorbt
│   ├── Precognition.py     # ML predictions with AutoGluon
│   ├── Storage.py          # S3 cloud storage
│   ├── Broker.py           # Robinhood account data
│   ├── Constants.py        # Shared constants
│   └── _version.py         # Package version
├── scripts/                 # Automation & data update scripts
├── tests/                   # Unit and integration tests
├── .github/workflows/       # CI/CD pipelines
│   ├── pr.yml              # PR checks + TestPyPI
│   ├── release.yml         # Release + PyPI
│   ├── renovate.yml        # Dependency updates
│   ├── test.yml            # Reusable test workflow
│   └── *.yml               # Scheduled jobs
└── pyproject.toml          # Project configuration
```

### End-to-End Flow

```mermaid
flowchart LR
    subgraph Data["📊 Data Sources"]
        Polygon[Polygon API]
        ALPC[Alpaca Data]
        BLS[BLS API]
        Bitview[Bitview API]
        BTC[Bitcoin Network]
        SEC[SEC EDGAR]
        Wiki[Wikimedia API]
        FNG[alternative.me API]
    end
    
    subgraph Core["🔧 hyperdrive"]
        DS[DataSource]
        S3[(S3 Storage)]
        Sent[Sentiment]
        Hist[History]
        ML[Precognition]
    end
    
    subgraph Trade["💹 Exchanges"]
        Binance[Binance]
        Alpaca[Alpaca]
        Kraken[Kraken]
    end
    
    subgraph CI["⚙️ GitHub Actions"]
        Scheduled[Scheduled Jobs]
        PR[pr.yml]
        Release[release.yml]
    end
    
    Polygon --> DS
    ALPC --> DS
    BLS --> DS
    Bitview --> DS
    BTC --> DS
    SEC --> DS
    Wiki --> DS
    FNG --> DS
    DS --> Sent
    DS --> S3
    S3 --> Hist
    Hist --> ML
    ML --> Binance
    ML --> Alpaca
    ML --> Kraken
    Scheduled --> DS
    PR --> TestPyPI
    Release --> PyPI
```

## 🧪 Testing

Run the unit tests:

```bash
make test
```

Run with coverage reporting (requires 90% coverage, set in `pyproject.toml`):

```bash
make cov
```

Run smoke tests:

```bash
make smoke
```

## 🔄 Dependencies

[Renovate](https://docs.renovatebot.com/) keeps the packages and the GitHub Actions current. `.github/workflows/renovate.yml` runs it daily, after each run that passes on one of its branches, and on dispatch. It uses a GitHub App's token (the secrets `RENOVATE_APP_ID` and `RENOVATE_APP_PRIVATE_KEY`), and ends with a notice until both exist. `renovate.json` holds the rules:

- **Schedule**: pull requests open on the 1st of the month (UTC), and rebase and merge on any day
- **Release Age**: a release waits 7 days, also in a lock refresh (`exclude-newer` in `pyproject.toml`)
- **Renovate Merges**: minor, patch, and digest updates in one pull request, and those of ruff and ty each in its own, once every check passes
- **A Person Merges**: majors, AutoGluon, Python's next minor, and the monthly `uv.lock` refresh, which moves the packages behind the model (numpy, pandas, ray, and scikit-learn among them)
- **Retraining**: AutoGluon refuses a model that another version saved, so its update needs a model trained under the new version. The jobs that train skip Renovate's branches, so test AutoGluon and the lock refresh on a branch of another name
- **Checks**: Test, Smoke Fresh Install, Release Build, and Script Imports. The jobs that hold credentials skip Renovate's branches
- **Releases**: an update's commit ends with `[skip release]`, so merging it publishes no version. AutoGluon and Python change what the package requires, so their updates release. Security updates release a patch, and need the repository's Dependabot alerts on

## 📊 Data Collection

The scripts in the [`scripts/`](https://github.com/alkalescent/hyperdrive/tree/master/scripts) directory show how the data classes are used. These workflows run them, daily or monthly. The scripts that no workflow names, such as `update_hist_*.py` for longer histories, are started by hand.

Available data collection workflows:

- [![OHLC](https://github.com/alkalescent/hyperdrive/workflows/OHLC/badge.svg)](https://github.com/alkalescent/hyperdrive/actions?query=workflow%3AOHLC) (from Polygon and Alpaca)
- [![Intraday](https://github.com/alkalescent/hyperdrive/workflows/Intraday/badge.svg)](https://github.com/alkalescent/hyperdrive/actions?query=workflow%3AIntraday) (from Polygon)
- [![Dividends](https://github.com/alkalescent/hyperdrive/workflows/Dividends/badge.svg)](https://github.com/alkalescent/hyperdrive/actions?query=workflow%3ADividends) (from Polygon)
- [![Splits](https://github.com/alkalescent/hyperdrive/workflows/Splits/badge.svg)](https://github.com/alkalescent/hyperdrive/actions?query=workflow%3ASplits) (from Polygon)
- [![News](https://github.com/alkalescent/hyperdrive/workflows/News/badge.svg)](https://github.com/alkalescent/hyperdrive/actions?query=workflow%3ANews) (from Polygon, Alpaca, and the SEC)
- [![Indicators](https://github.com/alkalescent/hyperdrive/workflows/Indicators/badge.svg)](https://github.com/alkalescent/hyperdrive/actions?query=workflow%3AIndicators) (from Bitcoin's block headers and Bitview)
- [![Indices](https://github.com/alkalescent/hyperdrive/workflows/Indices/badge.svg)](https://github.com/alkalescent/hyperdrive/actions?query=workflow%3AIndices) (from Nasdaq and Wikipedia)
<!-- Off since 2026-12-31 (.github/workflows/unrate.yml): [![Unemployment](https://github.com/alkalescent/hyperdrive/workflows/Unemployment/badge.svg)](https://github.com/alkalescent/hyperdrive/actions?query=workflow%3AUnemployment) (from Bureau of Labor Statistics) -->

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.

The packages that pip installs with it keep their own licenses. Two of them, each in an extra, ask for more than a notice:

- **vectorbt** (`backtest`): [Apache 2.0 with the Commons Clause](https://github.com/polakowo/vectorbt/blob/master/LICENSE.md), which forbids selling a product or service whose value comes entirely or substantially from it
- **icosphere** (`math`): [LGPL 2.1](https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html)

"""Constants, configuration values, and path utilities for hyperdrive."""

import os
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote

from dotenv import find_dotenv, load_dotenv
from pytz import timezone

load_dotenv(find_dotenv("config.env"))


def get_env_int(var_name: str, default: int | None = None) -> int | None:
    """Get an environment variable as an integer.

    Args:
        var_name: Name of the environment variable.
        default: Default value if variable is not set or not numeric.

    Returns:
        The integer value or default.
    """
    return (
        int(os.environ[var_name])
        if os.environ.get(var_name) and os.environ[var_name].isnumeric()
        else default
    )


def get_env_bool(var_name: str) -> bool:
    """Get an environment variable as a boolean.

    Args:
        var_name: Name of the environment variable.

    Returns:
        True if the variable is set to 'true' (case-insensitive).
    """
    return bool(os.environ.get(var_name) and os.environ[var_name].lower() == "true")


# Environment
DEV = get_env_bool("DEV")
CI = get_env_bool("CI")
TEST = get_env_bool("TEST")

# File Paths
# data
DATA_DIR = "data"
API_DIR = "api"
DEV_DIR = "dev"
DIV_DIR = "dividends"
SPLT_DIR = "splits"
OHLC_DIR = "ohlc"
SENT_DIR = "sentiment"
NEWS_DIR = "news"
INTRA_DIR = "intraday"
IDX_DIR = "indices"
# providers
POLY_DIR = "polygon"
ALPACA_DIR = "alpaca"
BTC_DIR = "bitcoin"
WIKI_DIR = "wikimedia"
# models
MODELS_DIR = "models"

SEC_DIR = "sec"
SEC_ALL_DIR = "sec_all"  # releases on every item, not only on earnings
folders = {
    "polygon": POLY_DIR,
    "alpaca": ALPACA_DIR,
    "edgar": SEC_DIR,
    "edgar_all": SEC_ALL_DIR,
}

# Column Names
# Symbols / Generic
SYMBOL = "Symbol"
NAME = "Name"

# Dividends
DIV = "Div"
EX = "Ex"  # Ex Dividend Date
DEC = "Dec"  # Declaration Date
PAY = "Pay"  # Payment Date

# Splits
RATIO = "Ratio"  # newShares = oldShares / ratio

# OHLCV
# DATE = 'Date'
TIME = "Time"
OPEN = "Open"
HIGH = "High"
LOW = "Low"
CLOSE = "Close"
VOL = "Vol"
AVG = "Avg"
TRADES = "Trades"

# Time
TZ = timezone("US/Eastern")
UTC = timezone("UTC")
DATE_FMT = "%Y-%m-%d"
TIME_FMT = "%H:%M"
PRECISE_TIME_FMT = "%H:%M:%S"

# Sentiment
POS = "Pos"
NEG = "Neg"
DELTA = "Delta"
VIEWS = "Views"
FEAR_GREED = "FearGreed"  # from 0, extreme fear, to 100, extreme greed
SCORE = "Score"
REVISION = "Revision"
COUNT = "Count"

# News
ARTICLE = "Article"  # the provider's ID
PUBLISHER = "Publisher"
TITLE = "Title"
SUMMARY = "Summary"
CONTENT = "Content"  # the whole article
LINK = "Link"
UPDATED = "Updated"  # when this version of an article came out
SENTIMENT = "Sentiment"
REASON = "Reason"

# Filings
CIK = "CIK"  # the SEC's number of a company
FORM = "Form"
PERIOD = "Period"  # last day that a filing reports on
ACCESSION = "Accession"  # the SEC's number of a filing
DOCUMENT = "Document"
TEXT = "Text"
RISKS = "Risks"  # Risk Factors
MDA = "MDA"  # Management's Discussion and Analysis
REPORT_FORMS = ("10-K", "10-Q")
ITEMS = "Items"  # numbers of what an 8-K reports, such as 2.02
TOPICS = "Topics"  # names of these items, where the SEC gives no number
EARNINGS = "Results of Operations and Financial Condition"  # item 2.02
EXHIBIT = "Exhibit"
ACCEPTED = "Accepted"  # when the SEC took a filing
MIN_PART_WORDS = 20
COSINE = "Cosine"
JACCARD = "Jaccard"

# Unemployment
UN_RATE = "UnRate"

# Bitcoin
BLOCKS = "Blocks"  # blocks in the chain, the genesis block included
BITS = "Bits"  # proof-of-work target in compact form

# S2F
HALVING = "Halving"

# Difficulty Ribbon
MAs = ["MA9", "MA14", "MA25", "MA40", "MA60", "MA90", "MA128", "MA200"]

# SOPR
SOPR = "SOPR"

# Oracle
SIG = "Sig"
BUY = "BUY"
SELL = "SELL"

# Private target and execution records
TARGET_ID = "id"
TARGET_TIME = "time"
TARGET_WEIGHTS = "weights"
TARGET_MAX_AGE_DAYS = 5
ALPACA_MIN_ORDER = 1
ORDER_REFUSALS = (403, 422)  # Alpaca turned this one order down
STRATEGY_WAIT_MINUTES = 90
BUYING_POWER_WAITS = (5, 15, 40)  # seconds, while a sale's proceeds arrive
REBALANCE_TOLERANCE = "0.01"  # of equity, that a buy may fall short of its weight
CASH_DEBIT_LIMIT = "0.01"  # of equity, that an account may owe before a rebalance

# API
BAL = "Bal"
ABS_TOL = 1e-12  # vectorbt's abs_tol, which takes seconds to import

# Model
MAX_MODEL_AGE_DAYS = 90  # 3 months
MIN_MODEL_ACCURACY = 0.925

# Misc
POLY_CRYPTO_SYMBOLS = [
    "X%3ABTCUSD",
    "X%3AETHUSD",
    "X%3ALTCUSD",
    "X%3AXMRUSD",
    "X%3AIOTUSD",
]

ALPC_CRYPTO_SYMBOLS = ["BTC/USD", "ETH/USD", "LTC/USD"]

# Mapping from Alpaca crypto symbols to Polygon symbols (for S3-safe paths)
ALPC_TO_POLY_CRYPTO = {
    "BTC/USD": "X%3ABTCUSD",
    "ETH/USD": "X%3AETHUSD",
    "LTC/USD": "X%3ALTCUSD",
}

SENTIMENT_SYMBOLS_IGNORE = {
    "SPYD",
    "VWDRY",
    "BPMP",
    "FOX",
    "YYY",
    "SDIV",
    "DIV",
    "SHECY",
    "PALL",
}

DEFAULT_RETRIES = 2
DEFAULT_DELAY = 2
POLY_FREE_DELAY = 13
POLY_MAX_LIMIT = 1000
POLY_FREE_HISTORY = "2y"  # of news
POLY_MAX_AGGS_LIMIT = 50000
POLY_MAX_AGGS_DAYS = 30  # of 1,440 minutes, which stay under that limit
FEW = 3
FEW_DAYS = str(FEW) + "d"
NEWS_DAYS = 7  # that a daily run asks for again
SCRIPT_FAILURE_THRESHOLD = 0.95

ALPACA_FREE_DELAY = 0.5
ALPACA_NEWS_LIMIT = 50  # articles in a reply
ALPACA_NEWS_START = "2015-01-01"
# Wikimedia takes 10 requests a minute from a User-Agent that names no contact
WIKI_FREE_DELAY = 6
# The SEC takes 10 requests a second from one user, all programs together
SEC_DELAY = 1
SEC_REFUSALS = (403, 429)
SEC_REFUSAL_WAIT = 600
SEC_ITEMS_START = "2004-08-23"  # since when an 8-K has these items
ORDER_FILL_TIMEOUT = 300  # live, generous for a slow open
ORDER_FILL_TEST_TIMEOUT = 60  # paper, CI reports fast
ORDER_CANCEL_TIMEOUT = 90  # longer than the minute of Alpaca's request limit
# For each order that is read. Alpaca takes 200 requests a minute and refuses the
# rest, cancellations included, so the reads have to stay well below that.
ORDER_POLL_DELAY = 1
# Alpaca states that are finished and can never fill. done_for_day is excluded
# on purpose: the order can still be live, so it must reach the deadline where
# the live path cancels it.
DEAD_ORDER_STATES = {"canceled", "expired", "rejected", "replaced"}

# Staking
QUICKNODE_URL = "https://docs-demo.quiknode.pro"
ETHERSCAN_URL = "https://api.etherscan.io/v2/api"
VALIDATOR = os.environ.get("VALIDATOR", "")
ETH_ADDR = os.environ.get("ETH_ADDR", "")
ETHERSCAN = os.environ.get("ETHERSCAN", "")
DUNE = os.environ.get("DUNE", "")
# Addresses permitted to submit capital operations, comma separated.
STAKING_CONTROLLERS = os.environ.get("STAKING_CONTROLLERS", "")
GENESIS_TIME = 1606824023  # mainnet beacon genesis, unix seconds
SECONDS_PER_SLOT = 12
GWEI_PER_ETH = 10**9
WEI_PER_ETH = 10**18
API_TIMEOUT = 30
PRIVATE_FETCH_WAITS = (30, 90, 0)  # seconds after each failed try
ETHERSCAN_PAGE_SIZE = 1000
ETHERSCAN_FREE_DELAY = 0.25  # free tier allows 5 calls/sec
RELAY_PAGE_SIZE = 200
DEPOSIT_CONTRACT = "0x00000000219ab540356cBB839Cbe05303d7705Fa"
WITHDRAWAL_REQUEST_PREDEPLOY = "0x00000961Ef480Eb55e80D19ad83579A64c007002"
CONSOLIDATION_REQUEST_PREDEPLOY = "0x0000BBdDc7CE488642fb579F8B00f3a590007251"
# keccak256("DepositEvent(bytes,bytes,bytes,bytes,bytes)")
DEPOSIT_EVENT_TOPIC = (
    "0x649bbc62d0e31342afea4e5cd82d4049e7e1ee912fc0889aa790803be39038c5"
)
# Mainnet relays configured by the validator's MEV-Boost setup.
MEV_RELAYS = [
    "https://aestus.live",
    "https://agnostic-relay.net",
    "https://bloxroute.max-profit.blxrbdn.com",
    "https://boost-relay.flashbots.net",
    "https://relay.ultrasound.money",
    "https://relay.wenmerge.com",
    "https://global.titanrelay.xyz",
]
ETH_USD = "X%3AETHUSD"

# Exchanges
BINANCE = "BINANCE"
KRAKEN = "KRAKEN"
PREF_EXCHANGE = os.environ.get("PREF_EXCHANGE") and os.environ["PREF_EXCHANGE"].upper()

# fee is 0.1%
BINANCE_FEE = 0.001
BINANCE_NO_SUCH_ORDER = -2013  # error code
KRAKEN_SYMBOLS = {"BTC": "XXBT", "USD": "ZUSD"}
BINANCE_TEST_SPEND = 0.01
KRAKEN_TEST_SPEND = 0.005
# Kraken's lowest tier takes 15 calls and gives back one every three seconds, so
# polling at this pace never uses them up.
KRAKEN_POLL_DELAY = 3
KRAKEN_ENDED_STATES = {"closed", "canceled", "expired"}
KRAKEN_MAX_TRADE_IDS = 20  # in one QueryTrades request
# Seconds after the signal is saved that its order waits for the alerts at most.
# A failed update never blocks an order.
ALERT_WAIT = 600
ALERT_POLL_DELAY = 30
# Lookups for an order that this run sent without a clear answer. An exchange can
# show such an order late: Binance.US calls a 5XX answer's execution status unknown.
ORDER_LOOKUPS = 4
ORDER_LOOKUP_DELAY = 15


class PathFinder:
    """Utility class for constructing file paths.

    Provides methods for generating paths to various data files
    including symbols, dividends, OHLC data, and more.
    """

    def make_path(self, path: str) -> None:
        """Create parent directories for a path if they don't exist.

        Args:
            path: File path whose parent directories should be created.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    def get_private_root(self, root: Path) -> Path:
        """Locate the private code within the per-run temporary directory."""
        return root / "private"

    def get_private_script(self, private: Path, job: str) -> Path:
        """Locate a job's script within the private code."""
        return private / "runtime" / f"{job}.py"

    def get_private_log_path(self, run_id: str) -> str:
        """Locate a private execution log in the bucket."""
        return os.path.join("private", "logs", f"{run_id}.log")

    def get_target_file(self, root: Path) -> Path:
        """Locate the optional decision output before publishing."""
        return root / "target.json"

    def get_target_path(self) -> str:
        """Locate the latest complete target in the bucket."""
        return os.path.join("private", "target.json")

    def get_decision_path(self, session: str) -> str:
        """Locate the completion marker for a market session's decision."""
        return os.path.join("private", "decisions", f"{session}.json")

    def get_rebalance_path(self, paper: bool, target_id: str | None = None) -> str:
        """Locate the active journal or one target's immutable receipt."""
        record = sha256(target_id.encode()).hexdigest() if target_id else "active"
        return os.path.join(
            "private", "trades", "paper" if paper else "live", f"{record}.json"
        )

    def get_symbols_path(self) -> str:
        """Get the path for the symbols reference CSV.

        Returns:
            Path to the symbols CSV file.
        """
        return os.path.join(DATA_DIR, "symbols.csv")

    def get_dividends_path(self, symbol: str, provider: str = POLY_DIR) -> str:
        """Get the path to a symbol's dividends CSV.

        Args:
            symbol: Stock symbol.
            provider: Data provider directory name.

        Returns:
            Path to the dividends CSV file.
        """
        return os.path.join(
            DATA_DIR, DIV_DIR, folders[provider], f"{symbol.upper()}.csv"
        )

    def get_splits_path(self, symbol: str, provider: str = POLY_DIR) -> str:
        """Get the path to a symbol's stock splits CSV.

        Args:
            symbol: Stock symbol.
            provider: Data provider directory name.

        Returns:
            Path to the splits CSV file.
        """
        return os.path.join(
            DATA_DIR, SPLT_DIR, folders[provider], f"{symbol.upper()}.csv"
        )

    def get_ohlc_path(self, symbol: str, provider: str = POLY_DIR) -> str:
        """Get the path to a symbol's OHLC data CSV.

        Args:
            symbol: Stock symbol.
            provider: Data provider directory name.

        Returns:
            Path to the OHLC CSV file.
        """
        return os.path.join(
            DATA_DIR, OHLC_DIR, folders[provider], f"{symbol.upper()}.csv"
        )

    def get_intraday_path(
        self, symbol: str, date: str, provider: str = POLY_DIR
    ) -> str:
        """Get the path to a symbol's intraday OHLC data CSV.

        Args:
            symbol: Stock symbol.
            date: Date string for the intraday data.
            provider: Data provider directory name.

        Returns:
            Path to the intraday CSV file.
        """
        return os.path.join(
            DATA_DIR, INTRA_DIR, folders[provider], symbol.upper(), f"{date}.csv"
        )

    def get_unemployment_path(self) -> str:
        """Get the path to the unemployment data CSV.

        Returns:
            Path to the unemployment CSV file.
        """
        return os.path.join(DATA_DIR, "unemployment.csv")

    def get_s2f_path(self) -> str:
        """Get the path to the stock-to-flow data CSV.

        Returns:
            Path to the S2F CSV file.
        """
        return os.path.join(DATA_DIR, "s2f.csv")

    def get_diff_ribbon_path(self) -> str:
        """Get the path to the difficulty ribbon data CSV.

        Returns:
            Path to the difficulty ribbon CSV file.
        """
        return os.path.join(DATA_DIR, "diff_ribbon.csv")

    def get_sopr_path(self) -> str:
        """Get the path to the SOPR data CSV.

        Returns:
            Path to the SOPR CSV file.
        """
        return os.path.join(DATA_DIR, "sopr.csv")

    def get_page_views_path(self, article: str) -> str:
        """Get the path to the daily page views of a Wikipedia article.

        Args:
            article: Title of the article, as in "Apple Inc.".

        Returns:
            Path to the page views CSV file.
        """
        # A title can hold characters that a file name cannot, such as / and :
        name = quote(article.replace(" ", "_"), safe="")
        return os.path.join(DATA_DIR, SENT_DIR, WIKI_DIR, f"{name}.csv")

    def get_news_path(self, date: str, provider: str = POLY_DIR) -> str:
        """Get the path to the news articles that a provider lists under a day.

        Args:
            date: Day in UTC (YYYY-MM-DD).
            provider: Data provider directory name.

        Returns:
            Path to the articles CSV file.
        """
        return os.path.join(DATA_DIR, NEWS_DIR, folders[provider], f"{date}.csv")

    def get_fear_greed_path(self) -> str:
        """Get the path to the Crypto Fear and Greed index CSV.

        Returns:
            Path to the index CSV file.
        """
        return os.path.join(DATA_DIR, SENT_DIR, "fear_greed.csv")

    def get_headers_path(self) -> str:
        """Get the path to the block headers read since the compiled checkpoint.

        Returns:
            Path to the binary headers file.
        """
        return os.path.join(DATA_DIR, BTC_DIR, "headers.bin")

    def get_bitcoin_days_path(self) -> str:
        """Get the path to the compiled daily block counts and targets.

        Returns:
            Path to the CSV file that ships inside the package.
        """
        return os.path.join(os.path.dirname(__file__), "bitcoin_days.csv")

    def get_signals_path(self) -> str:
        """Get the path to the trading signals CSV.

        Returns:
            Path to the signals CSV file.
        """
        return os.path.join(MODELS_DIR, "latest", "signals.csv")

    def get_orders_path(self) -> str:
        """Get the path to the orders CSV.

        Returns:
            Path to the orders CSV file.
        """
        return os.path.join(MODELS_DIR, "latest", "orders.csv")

    def get_order_record_path(self, date: str) -> str:
        """Get the path to the record that a signal's order was placed.

        Args:
            date: Date of the signal (YYYY-MM-DD).

        Returns:
            Path to the JSON file for that date.
        """
        return os.path.join(MODELS_DIR, "latest", "orders", f"{date}.json")

    def get_new_orders_path(self, provider: str) -> str:
        """Get the path to new orders CSV for a provider.

        Args:
            provider: Data provider name.

        Returns:
            Path to the new orders CSV file.
        """
        return os.path.join(DATA_DIR, "orders", f"{provider}.csv")

    def get_api_path(self, endpoint: str) -> str:
        """Get the path to an API response JSON file.

        Args:
            endpoint: API endpoint name.

        Returns:
            Path to the API JSON file.
        """
        return os.path.join(
            DATA_DIR,
            API_DIR,
            f"{endpoint}.json",
        )

    def get_ndx_path(self) -> str:
        """Get the path to the NASDAQ index data CSV.

        Returns:
            Path to the NDX CSV file.
        """
        return os.path.join(DATA_DIR, IDX_DIR, "ndx.csv")

    def get_all_paths(self, path: str, truncate: bool = False) -> list[str]:
        """Get all file paths under a directory.

        Args:
            path: Root directory to search.
            truncate: If True, remove the root path prefix from results.

        Returns:
            List of file paths, excluding cache and temp files.
        """
        paths = []
        for root, _, files in os.walk(path):
            for file in files:
                curr_path = os.path.join(root, file)[len(path) + 1 if truncate else 0 :]
                to_skip = ["__pycache__/", ".pytest", ".git/", ".ipynb", ".env"]
                keep = [skip not in curr_path for skip in to_skip]
                # remove caches but keep workflows
                if all(keep) or ".github" in curr_path:
                    paths.append(curr_path)
        return paths

"""The name that scripts ask for the Bitcoin metrics, and its earlier client."""

from typing import Any

import pandas as pd

from .BitcoinData import BitcoinData
from .Bitview import Bitview

# Imports of the client commented out below.
# import json
# import os
# from random import random
# from time import sleep
#
# import requests
# from selenium import webdriver
# from selenium.webdriver.chrome.options import Options as ChromeOptions
# from selenium.webdriver.common.by import By
# from selenium.webdriver.common.keys import Keys
# from selenium.webdriver.support import expected_conditions as EC
# from selenium.webdriver.support.ui import WebDriverWait
#
# from .. import Constants as C
# from ..DataSource import MarketData


class Glassnode(BitcoinData):
    """Earlier name of the indicators' source, kept for the scripts that import it."""

    def __init__(self, use_cookies: bool = False) -> None:
        """Initialize the providers, which have nothing to log in to.

        Args:
            use_cookies: Accepted from older callers and ignored.
        """
        super().__init__()
        self.bitview = Bitview(self.client)

    def get_sopr(self, timeframe: str = "max", **kwargs: Any) -> pd.DataFrame:
        """Get the daily Spent Output Profit Ratio from Bitview.

        Args:
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments.

        Returns:
            DataFrame with SOPR history, one row per finished UTC day.
        """
        return self.bitview.get_sopr(timeframe=timeframe, **kwargs)


# The Glassnode client below stopped working on 2026-08-24, when its browser
# login did. BitcoinData computes the same S2F ratio and difficulty ribbon from
# block headers, and Bitview serves SOPR. To bring the client back, uncomment it
# with its imports at the top, the `browser` extra in pyproject.toml, the
# standardize methods in MarketData, and its tests, and drop the class of the
# same name above.
#
# class Glassnode(MarketData):
#     """Market data provider for Glassnode crypto analytics API."""
#
#     def __init__(self, use_cookies: bool = False) -> None:
#         """Initialize the Glassnode data provider.
#
#         Args:
#             use_cookies: Use browser-based authentication (default: False).
#         """
#         super().__init__()
#         self.base = "https://api.glassnode.com"
#         self.version = "v1"
#         self.token = os.environ.get("GLASSNODE")
#         self.provider = "glassnode"
#         self.use_cookies = use_cookies
#         if self.use_cookies:
#             self.use_auth()
#
#     def use_auth(self) -> None:
#         """Authenticate via browser to get session cookies."""
#         options = ChromeOptions()
#         options.add_argument("--headless")
#         options.add_argument("--no-sandbox")
#         options.add_argument("--disable-dev-shm-usage")
#         options.set_capability("goog:loggingPrefs", {"performance": "ALL"})
#
#         driver = webdriver.Chrome(options=options)
#         driver.get("https://studio.glassnode.com/auth/login")
#         delay = 10
#
#         def get_element(id: str) -> Any:  # noqa: A002
#             return WebDriverWait(driver, delay).until(
#                 EC.presence_of_element_located((By.ID, id))
#             )
#
#         email = get_element("email")
#         email.send_keys(os.environ["RH_USERNAME"])
#         password = get_element("current-password")
#         password.send_keys(os.environ["GLASSNODE_PASS"])
#         password.send_keys(Keys.ENTER)
#         sleep(15)
#         driver.get("https://studio.glassnode.com/metrics")
#         sleep(5)
#         url = (
#             "https://api.glassnode.com/v1/metrics/market/price_usd_close"
#             "?a=BTC&i=24h&referer=charts"
#         )
#         driver.get(url)
#         sleep(5)
#
#         raw_logs = driver.get_log("performance")
#         logs = [json.loads(raw_log["message"])["message"] for raw_log in raw_logs]
#
#         def log_filter(log_: dict[str, Any]) -> bool:
#             return (
#                 log_["method"] == "Network.requestWillBeSent"
#                 and log_["params"]["request"]["url"] == url
#                 and log_["params"]["request"]["method"] == "GET"
#             )
#
#         self.headers = [
#             log["params"]["request"]["headers"] for log in filter(log_filter, logs)
#         ][-1]
#         self.cookies = {
#             cookie["name"]: cookie["value"] for cookie in driver.get_cookies()
#         }
#
#     def make_request(self, url: str) -> requests.Response:
#         """Make authenticated request to Glassnode API.
#
#         Args:
#             url: API endpoint URL.
#
#         Returns:
#             Response object from the API.
#         """
#         params: dict[str, str] = {
#             "a": "BTC",
#             "c": "native",
#             "i": "24h",
#             "referer": "charts",
#         }
#         if self.use_cookies:
#             headers = self.headers
#             cookies = self.cookies
#         else:
#             params["api_key"] = self.token or ""
#             headers = {}
#             cookies = {}
#         response = requests.get(
#             url, params=params, headers=headers, cookies=cookies, timeout=C.API_TIMEOUT
#         )
#         sleep(random() * 5)
#         return response
#
#     def get_s2f_ratio(self, timeframe: str = "max", **kwargs: Any) -> pd.DataFrame:
#         """Fetch stock-to-flow ratio from Glassnode API.
#
#         Args:
#             timeframe: Time range for data (default: "max").
#             **kwargs: Additional arguments.
#
#         Returns:
#             DataFrame with S2F ratio history.
#
#         Raises:
#             Exception: If API request fails.
#         """
#
#         def _get_s2f_ratio(timeframe: str) -> pd.DataFrame:
#             parts = [
#                 self.base,
#                 self.version,
#                 "metrics",
#                 "indicators",
#                 "stock_to_flow_ratio",
#             ]
#             url = "/".join(parts)
#             empty = pd.DataFrame()
#             response = self.make_request(url)
#
#             if response.ok:
#                 data = response.json()
#             else:
#                 raise Exception(
#                     "Invalid response from Glassnode for S2F Ratio", response
#                 )
#
#             if data == []:
#                 return empty
#
#             df = pd.json_normalize(data)
#             df["t"] = pd.to_datetime(df["t"], unit="s")
#             df = self.standardize_s2f_ratio(df)
#             return self.reader.data_in_timeframe(df, C.TIME, timeframe)
#
#         return self.try_again(func=_get_s2f_ratio, timeframe=timeframe, **kwargs)
#
#     def get_diff_ribbon(self, timeframe: str = "max", **kwargs: Any) -> pd.DataFrame:
#         """Fetch difficulty ribbon from Glassnode API.
#
#         Args:
#             timeframe: Time range for data (default: "max").
#             **kwargs: Additional arguments.
#
#         Returns:
#             DataFrame with difficulty ribbon moving averages.
#
#         Raises:
#             Exception: If API request fails.
#         """
#
#         def _get_diff_ribbon(timeframe: str) -> pd.DataFrame:
#             parts = [
#                 self.base,
#                 self.version,
#                 "metrics",
#                 "indicators",
#                 "difficulty_ribbon",
#             ]
#             url = "/".join(parts)
#             empty = pd.DataFrame()
#             response = self.make_request(url)
#
#             if response.ok:
#                 data = response.json()
#             else:
#                 raise Exception(
#                     "Invalid response from Glassnode for Difficulty Ribbon", response
#                 )
#
#             if data == []:
#                 return empty
#
#             df = pd.json_normalize(data)
#             df["t"] = pd.to_datetime(df["t"], unit="s")
#             df = self.standardize_diff_ribbon(df)
#             return self.reader.data_in_timeframe(df, C.TIME, timeframe)
#
#         return self.try_again(func=_get_diff_ribbon, timeframe=timeframe, **kwargs)
#
#     def get_sopr(self, timeframe: str = "max", **kwargs: Any) -> pd.DataFrame:
#         """Fetch SOPR from Glassnode API.
#
#         Args:
#             timeframe: Time range for data (default: "max").
#             **kwargs: Additional arguments.
#
#         Returns:
#             DataFrame with SOPR history.
#
#         Raises:
#             Exception: If API request fails.
#         """
#
#         def _get_sopr(timeframe: str) -> pd.DataFrame:
#             parts = [self.base, self.version, "metrics", "indicators", "sopr"]
#             url = "/".join(parts)
#             empty = pd.DataFrame()
#             response = self.make_request(url)
#
#             if response.ok:
#                 data = response.json()
#             else:
#                 raise Exception("Invalid response from Glassnode for SOPR", response)
#
#             if data == []:
#                 return empty
#
#             df = pd.json_normalize(data)
#             df["t"] = pd.to_datetime(df["t"], unit="s")
#             df = self.standardize_sopr(df)
#             return self.reader.data_in_timeframe(df, C.TIME, timeframe)
#
#         return self.try_again(func=_get_sopr, timeframe=timeframe, **kwargs)

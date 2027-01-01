"""Text of annual and quarterly reports from the SEC's EDGAR."""

import os
import re
from collections.abc import Iterable
from threading import Lock
from time import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

from .. import Constants as C
from ..DataSource import MarketData

# The tags that start a new paragraph. Every other tag stays within its line.
BLOCKS = re.compile(
    "^(?:address|blockquote|br|center|d[dlt]|div|h[1-6r]|li|[ou]l|p|pre|table|tr)$"
)
BREAK = "\x1e"  # between paragraphs, while a line break is still a space
BLANK_LINE = re.compile(r"\n\s*\n")

# The heading of an item at the start of a paragraph, such as "Item 1A. Risk Factors".
ITEM = re.compile(
    r"(?:part\s+[iv]+\W+)?item\s*(\d{1,2}(?:\s*\(?[abc]\)?)?)(?!\w)[\s.:\u2013\u2014-]*",
    re.IGNORECASE,
)
# A paragraph can also start with a mention, as in "Item 7 of this report".
MENTION = re.compile(
    r"[^.;:]*\b(?:this|our)\s+(?:annual\s+|quarterly\s+)?(?:report|form)",
    re.IGNORECASE,
)
SIGNATURES = re.compile(r"signatures?\W*", re.IGNORECASE)
TITLES = {
    C.RISKS: re.compile(r"risk\s+factors", re.IGNORECASE),
    C.MDA: re.compile(r"management\W{0,3}s\s+discussion", re.IGNORECASE),
}


class Edgar(MarketData):
    """Market data provider for EDGAR, the SEC's archive of company filings.

    It needs no account or key. The SEC asks each program for a name and a contact,
    which are read from the environment variable EDGAR_IDENTITY only. They are sent
    to the SEC, and appear in no error, log, or file.

    All objects of a process take turns, with one request a second. The SEC allows
    ten a second over all programs of a user.
    """

    lock = Lock()
    last_api_call_time = 0.0
    refused_until = 0.0

    def __init__(self) -> None:
        """Initialize the EDGAR data provider."""
        super().__init__()
        self.archive = "https://www.sec.gov"
        self.base = "https://data.sec.gov"
        # requests repeats a header with a line break or outer space in its error
        self.identity = " ".join(os.environ.get("EDGAR_IDENTITY", "").split())
        self.ciks: dict[str, int] = {}
        self.free = True
        self.provider = "edgar"

    def log_api_call_time(self) -> None:
        """Record the time of the last request by any object of this class."""
        Edgar.last_api_call_time = time()

    def fetch(self, url: str) -> requests.Response:
        """Request a page of the SEC when it is this request's turn.

        A dropped connection is tried again. An answer never is, and after a refusal
        every request fails for ten minutes without reaching the SEC.

        Args:
            url: Address on sec.gov.

        Returns:
            The SEC's answer.

        Raises:
            Exception: If there is no identity, or no page at the address.
        """
        if not self.identity:
            raise Exception("The SEC needs a name and a contact in EDGAR_IDENTITY.")

        def _fetch() -> requests.Response | None:
            with Edgar.lock:
                if time() < Edgar.refused_until:
                    return None
                self.obey_free_limit(C.SEC_DELAY)
                self.log_api_call_time()
                # A redirect would take the identity to another address
                response = requests.get(
                    url,
                    headers={"User-Agent": self.identity},
                    timeout=C.API_TIMEOUT,
                    allow_redirects=False,
                )
                if response.status_code in C.SEC_REFUSALS:
                    Edgar.refused_until = time() + C.SEC_REFUSAL_WAIT
                return response

        response = self.try_again(func=_fetch)
        if response is None:
            raise Exception(f"No request for {url}, since the SEC refused one before.")
        if response.status_code != requests.codes.ok:
            raise Exception(
                f"Invalid response from the SEC for {url}", response.status_code
            )
        return response

    def get_cik(self, symbol: str) -> int:
        """Get the number under which the SEC files a company.

        Args:
            symbol: Stock symbol of a listed company, or the number itself.

        Returns:
            The company's CIK (Central Index Key).

        Raises:
            Exception: If the SEC lists no company with the symbol.
        """
        if symbol.isdecimal():
            return int(symbol)
        if not self.ciks:
            companies = self.fetch(f"{self.archive}/files/company_tickers.json").json()
            self.ciks = {row["ticker"]: row["cik_str"] for row in companies.values()}
        ticker = symbol.upper().replace(".", "-")
        if ticker not in self.ciks:
            raise Exception(
                f"The SEC lists no {symbol}. A delisted company needs its CIK."
            )
        return self.ciks[ticker]

    def get_filings(
        self,
        symbol: str,
        timeframe: str = "max",
        forms: Iterable[str] = C.REPORT_FORMS,
    ) -> pd.DataFrame:
        """Fetch the list of a company's filings.

        TIME is the day of filing. The SEC also takes filings after the market's
        close, so on that day a filing may not have been public in trading hours.

        Args:
            symbol: Stock symbol, or the CIK, which delisted companies need.
            timeframe: Time range for data (default: "max").
            forms: Kinds of filing (default: 10-K and 10-Q).

        Returns:
            DataFrame with [TIME, CIK, FORM, PERIOD, ACCESSION, DOCUMENT] columns
            from old to new. PERIOD is the last day that the filing reports on.
        """
        cik = self.get_cik(symbol)
        start = str(self.traveller.convert_dates(timeframe)[0])
        url = f"{self.base}/submissions"
        index = self.fetch(f"{url}/CIK{cik:010d}.json").json()["filings"]
        pages = [index["recent"]]
        for page in index["files"]:
            if page["filingTo"] >= start:
                pages.append(self.fetch(f"{url}/{page['name']}").json())

        mapping = {
            "filingDate": C.TIME,
            "form": C.FORM,
            "reportDate": C.PERIOD,
            "accessionNumber": C.ACCESSION,
            "primaryDocument": C.DOCUMENT,
        }
        df = pd.concat([pd.DataFrame(page)[list(mapping)] for page in pages])
        df = df.rename(columns=mapping)
        df = df[df[C.FORM].isin(list(forms)) & (df[C.TIME] >= start)]
        df.insert(1, C.CIK, cik)
        df = df.sort_values([C.TIME, C.PERIOD, C.ACCESSION], ignore_index=True)
        for column in (C.TIME, C.PERIOD):
            df[column] = pd.to_datetime(df[column])
        return df

    def get_filing_text(self, cik: int, accession: str, document: str = "") -> str:
        """Fetch the main document of a filing as plain text.

        Args:
            cik: The company's CIK.
            accession: The filing's accession number.
            document: File name of the main document. Filings from before 2001 have
                none, and their text comes from the file of the whole submission.

        Returns:
            The text, with one paragraph or table row per line.
        """
        folder = f"{self.archive}/Archives/edgar/data/{cik}"
        if document:
            folder = f"{folder}/{accession.replace('-', '')}"
        content = self.fetch(f"{folder}/{document or f'{accession}.txt'}").content
        try:
            markup = content.decode("utf-8")
        except UnicodeDecodeError:
            markup = content.decode("cp1252", errors="replace")
        return self.get_plain_text(markup)

    def get_filing_texts(
        self,
        symbol: str,
        timeframe: str = "max",
        forms: Iterable[str] = C.REPORT_FORMS,
    ) -> pd.DataFrame:
        """Fetch a company's filings with their text, one request for each.

        Args:
            symbol: Stock symbol, or the CIK, which delisted companies need.
            timeframe: Time range for data (default: "max").
            forms: Kinds of filing (default: 10-K and 10-Q).

        Returns:
            DataFrame of get_filings with the columns TEXT, RISKS, and MDA. The last
            two are empty where a filing's headings do not show the part.
        """
        df = self.get_filings(symbol, timeframe, forms)
        filings = zip(df[C.CIK], df[C.ACCESSION], df[C.DOCUMENT], strict=True)
        df[C.TEXT] = [self.get_filing_text(*filing) for filing in filings]
        parts = [self.get_parts(text) for text in df[C.TEXT]]
        for name in TITLES:
            df[name] = [part.get(name) for part in parts]
        return df

    def get_plain_text(self, markup: str) -> str:
        """Get the readable text of a filing's document.

        Args:
            markup: An HTML page, a plain text, or the file of a whole submission,
                of which the first document is the main one.

        Returns:
            The text, with one paragraph or table row per line.
        """
        main = re.search(r"<DOCUMENT>.*?<TEXT>(.*?)</TEXT>", markup, re.DOTALL)
        markup = main[1] if main else markup
        if re.search(r"<(?:html|body|div|p|font)\b", markup, re.IGNORECASE):
            # The XML line at the start of a page with inline XBRL is no HTML
            soup = BeautifulSoup(re.sub(r"^\s*<\?xml.*?\?>", "", markup), "lxml")
            hidden = soup.find_all(["ix:header", "script", "style", "title"])
            for tag in hidden + soup.find_all(style=re.compile(r"display:\s*none")):
                tag.decompose()
            for tag in soup.find_all("pre"):
                for string in tag.find_all(string=True):
                    string.replace_with(BLANK_LINE.sub(BREAK, string))
            for tag in soup.find_all(["td", "th"]):
                tag.append(" ")
            for tag in soup.find_all(BLOCKS):
                tag.insert(0, BREAK)
                tag.append(BREAK)
            text = soup.get_text()
        else:
            # Old filings mark pages and tables with tags such as <PAGE> and <C>
            text = BLANK_LINE.sub(
                BREAK, re.sub(r"</?[A-Za-z][A-Za-z0-9]*>", "", markup)
            )
        lines = [" ".join(line.split()) for line in text.split(BREAK)]
        return "\n".join(line for line in lines if line)

    def get_parts(self, text: str) -> dict[str, str]:
        """Find the Risk Factors and the MD&A of a 10-K or 10-Q by their headings.

        A part runs from its heading to the heading of the next item. The table of
        contents has the same headings, so the longest match is taken.

        Args:
            text: Plain text of the filing, with one paragraph per line.

        Returns:
            The text of each part that was found, under the keys RISKS and MDA. A
            part of a few words, such as "Not applicable", counts as not found.
        """
        lines = text.split("\n")
        headings = []
        for idx, line in enumerate(lines):
            item = ITEM.match(line)
            title = line[item.end() :] if item else ""
            if SIGNATURES.fullmatch(line):
                headings.append((idx, "", ""))
            elif (
                item and not re.match(r"[^A-Z\[(]", title) and not MENTION.match(title)
            ):
                number = re.sub(r"\W", "", item[1]).upper()
                headings.append(
                    (idx, number, title or " ".join(lines[idx + 1 : idx + 2]))
                )

        parts: dict[str, str] = {}
        for name, pattern in TITLES.items():
            for start, number, title in headings:
                if pattern.match(title):
                    ends = [
                        i for i, other, _ in headings if i > start and other != number
                    ]
                    part = "\n".join(lines[start : min(ends, default=len(lines))])
                    if len(part.split()) >= C.MIN_PART_WORDS:
                        parts[name] = max(parts.get(name, ""), part, key=len)
        return parts

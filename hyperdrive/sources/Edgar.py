"""Text of company reports and press releases from the SEC's EDGAR."""

import os
import re
from collections import defaultdict
from collections.abc import Iterable
from datetime import date as Date
from threading import Lock
from time import time
from typing import Any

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
# The documents in the file of a whole submission, and the press releases among them
DOCUMENTS = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.DOTALL)
RELEASE = re.compile(
    r"\s*<TYPE>(EX-99(?:\.\w+)*)\s*?\n.*?<TEXT>(.*)</TEXT>", re.DOTALL | re.IGNORECASE
)
CODED_FILE = re.compile(r"\s*(?:<PDF>|begin \d)")  # a file written as letters
# What stands above the documents of a submission. The time is that of New York.
TOPIC = re.compile(r"^ITEM INFORMATION:[ \t]*(\S.*?)\s*$", re.MULTILINE)
ACCEPTANCE = re.compile(r"<ACCEPTANCE-DATETIME>(\d{14})")
# Lines above the headline of a press release that can be as long as one
LETTERHEAD = re.compile(
    r"immediate\s+release|contacts?\b|@|www\.|\d{3}[-.\s]\d{4}", re.IGNORECASE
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

    def __init__(self, every_item: bool = False) -> None:
        """Initialize the EDGAR data provider.

        Args:
            every_item: Let get_market_news keep releases on any item of an 8-K, in
                files of their own (default: on earnings only).
        """
        super().__init__()
        self.archive = "https://www.sec.gov"
        self.base = "https://data.sec.gov"
        # requests repeats a header with a line break or outer space in its error
        self.identity = " ".join(os.environ.get("EDGAR_IDENTITY", "").split())
        self.ciks: dict[str, int] = {}
        self.index: dict[str, list[list[str]]] = {}
        self.free = True
        self.every_item = every_item
        self.provider = "edgar_all" if every_item else "edgar"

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
        ciks = self._get_ciks()
        ticker = symbol.upper().replace(".", "-")
        if ticker not in ciks:
            raise Exception(
                f"The SEC lists no {symbol}. A delisted company needs its CIK."
            )
        return ciks[ticker]

    def _get_ciks(self) -> dict[str, int]:
        """Fetch the number of each listed company once, by symbol."""
        if not self.ciks:
            companies = self.fetch(f"{self.archive}/files/company_tickers.json").json()
            self.ciks = {row["ticker"]: row["cik_str"] for row in companies.values()}
        return self.ciks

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
            DataFrame with [TIME, CIK, FORM, PERIOD, ACCESSION, DOCUMENT, ITEMS,
            ACCEPTED] columns from old to new. PERIOD is the last day that the filing
            reports on. ITEMS says what an 8-K is about, as in "2.02,9.01". ACCEPTED
            is when the SEC took the filing, in UTC. Old filings have only a day, and
            count from its end in New York.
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
            "items": C.ITEMS,
            "acceptanceDateTime": C.ACCEPTED,
        }
        df = pd.concat([pd.DataFrame(page)[list(mapping)] for page in pages])
        df = df.rename(columns=mapping)
        df = df[df[C.FORM].isin(list(forms)) & (df[C.TIME] >= start)]
        df.insert(1, C.CIK, cik)
        df = df.sort_values([C.TIME, C.PERIOD, C.ACCESSION], ignore_index=True)
        for column in (C.TIME, C.PERIOD):
            df[column] = pd.to_datetime(df[column])
        accepted = pd.to_datetime(df[C.ACCEPTED], utc=True).dt.tz_convert(C.TZ)
        known = accepted.where(
            accepted != accepted.dt.normalize(), accepted + pd.DateOffset(days=1)
        )
        df[C.ACCEPTED] = known.dt.tz_convert("UTC").dt.tz_localize(None)
        return df

    def get_filing_text(self, cik: int, accession: str, document: str = "") -> str:
        """Fetch the main document of a filing as plain text.

        Args:
            cik: The company's CIK.
            accession: The filing's accession number.
            document: File name of the main document. Without one, as for some old
                filings, the text comes from the file of the whole submission.

        Returns:
            The text, with one paragraph or table row per line.
        """
        folder = f"{self.archive}/Archives/edgar/data/{cik}"
        if document:
            folder = f"{folder}/{accession.replace('-', '')}"
        markup = self._get_markup(f"{folder}/{document or f'{accession}.txt'}")
        return self.get_plain_text(markup)

    def _get_markup(self, url: str) -> str:
        """Fetch a page and decode it."""
        content = self.fetch(url).content
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            return content.decode("cp1252", errors="replace")

    def get_filing_releases(self, cik: int, accession: str) -> list[tuple[str, str]]:
        """Fetch the press releases attached to a filing, with one request.

        Args:
            cik: The company's CIK.
            accession: The filing's accession number.

        Returns:
            The name, such as EX-99.1, and the text of each exhibit 99, in the order
            of the filing. Exhibits that are no text, such as a PDF copy, are left out.
        """
        url = f"{self.archive}/Archives/edgar/data/{cik}/{accession}.txt"
        return self._find_releases(self._get_markup(url))

    def _find_releases(self, submission: str) -> list[tuple[str, str]]:
        """Get the name and text of each exhibit 99 in the file of a submission."""
        releases = []
        for document in DOCUMENTS.findall(submission):
            release = RELEASE.match(document)
            if release and not CODED_FILE.match(release[2]):
                releases.append((release[1].upper(), self.get_plain_text(release[2])))
        return releases

    def get_releases(
        self, symbol: str, timeframe: str = "max", item: str = ""
    ) -> pd.DataFrame:
        """Fetch a company's press releases from its 8-K filings.

        Each filing takes one request, for the file of the whole submission, which can
        be a few MB.

        Args:
            symbol: Stock symbol, or the CIK, which delisted companies need.
            timeframe: Time range for data (default: "max").
            item: Keep filings on this item only, such as "2.02" for earnings, which
                has that number since August 2004 (default: every filing).

        Returns:
            DataFrame from old to new with [TIME, CIK, FORM, PERIOD, ACCESSION,
            ITEMS, EXHIBIT, TEXT] columns and a row for each exhibit 99. TIME is the
            ACCEPTED of get_filings, in UTC.
        """
        df = self.get_filings(symbol, timeframe, ["8-K"])
        df[C.TIME] = df[C.ACCEPTED]
        rows = [
            {**filing, C.EXHIBIT: exhibit, C.TEXT: text}
            for filing in df.to_dict("records")
            if not item or item in filing[C.ITEMS].split(",")
            for exhibit, text in self.get_filing_releases(
                filing[C.CIK], filing[C.ACCESSION]
            )
        ]
        columns = [C.TIME, C.CIK, C.FORM, C.PERIOD, C.ACCESSION, C.ITEMS, C.EXHIBIT]
        releases = pd.DataFrame(rows, columns=pd.Index([*columns, C.TEXT]))
        return releases.sort_values(C.TIME, kind="stable", ignore_index=True)

    def get_news_days(self, since: str = "") -> list[str]:
        """List the days whose releases can be collected.

        The SEC lists a day's filings in the night after it. So the last day is the
        one before yesterday in UTC.

        Args:
            since: First day (default: a week ago).

        Returns:
            Weekdays from old to new (YYYY-MM-DD), from August 23, 2004 on. New Year's
            Day is left out, since its quarter has no list yet.
        """
        return [
            day
            for day in super().get_news_days(since)[:-1]
            if day >= C.SEC_ITEMS_START
            and Date.fromisoformat(day).weekday() < 5
            and not day.endswith("-01-01")
        ]

    def _list_market_filings(self, date: str) -> dict[str, list[list[str]]]:
        """List a day's 8-K filings of all companies, by accession number.

        One request gives a whole quarter, which is kept for its other days. A filing
        has a row for each company that it is filed for.
        """
        day = Date.fromisoformat(date)
        quarter = f"{day.year}/QTR{(day.month + 2) // 3}"
        if quarter not in self.index:
            url = f"{self.archive}/Archives/edgar/full-index/{quarter}/master.idx"
            rows = [line.split("|") for line in self._get_markup(url).splitlines()]
            self.index = {quarter: [row for row in rows if row[2:3] == ["8-K"]]}
        filings = defaultdict(list)
        for row in self.index[quarter]:
            if row[3] == date:
                filings[row[4].split("/")[-1].removesuffix(".txt")].append(row)
        return filings

    def get_market_news(self, date: str, **kwargs: Any) -> pd.DataFrame:
        """Fetch the press releases that all companies filed on a day.

        The SEC's list of filings names no items. So this takes one request for each
        8-K of the day, whether its releases are kept or not.

        Args:
            date: Day of filing (YYYY-MM-DD). The SEC counts a filing of the late
                evening for its next working day.
            **kwargs: Not used.

        Returns:
            DataFrame with [SYMBOL, TIME, ARTICLE, PUBLISHER, TITLE, CONTENT, LINK,
            CIK, EXHIBIT, TOPICS] columns and a row for each exhibit 99 and symbol of
            its company. TIME is when the SEC took the filing, in UTC. SYMBOL is the
            one of today, and empty if the company is not listed any more. TITLE is
            the first line that reads like a headline.
        """
        rows = []
        for accession, filers in self._list_market_filings(date).items():
            link = f"{self.archive}/Archives/{filers[0][4]}"
            submission = self._get_markup(link)
            header = submission.partition("<DOCUMENT>")[0]
            topics = TOPIC.findall(header)
            if not self.every_item and C.EARNINGS not in topics:
                continue
            accepted = ACCEPTANCE.search(header)
            # Without an hour, a filing counts from the end of its day
            time = accepted[1] if accepted else date.replace("-", "") + "235959"
            ciks = [int(row[0]) for row in filers]
            symbols = [name for name, cik in self._get_ciks().items() if cik in ciks]
            for number, (exhibit, text) in enumerate(self._find_releases(submission)):
                for symbol in symbols or [None]:
                    rows.append(
                        {
                            C.SYMBOL: symbol and symbol.replace("-", "."),
                            C.TIME: time,
                            C.ARTICLE: f"{accession}-{number + 1}",
                            C.PUBLISHER: filers[0][1],
                            C.TITLE: self._get_headline(text),
                            C.CONTENT: text,
                            C.LINK: link,
                            C.CIK: ciks[0],
                            C.EXHIBIT: exhibit,
                            C.TOPICS: " | ".join(topics),
                        }
                    )
        columns = [C.SYMBOL, C.TIME, C.ARTICLE, C.PUBLISHER, C.TITLE, C.CONTENT]
        columns = pd.Index([*columns, C.LINK, C.CIK, C.EXHIBIT, C.TOPICS])
        df = pd.DataFrame(rows, columns=columns)
        times = pd.to_datetime(df[C.TIME], format="%Y%m%d%H%M%S").dt.tz_localize(C.TZ)
        df[C.TIME] = times.dt.tz_convert("UTC").dt.tz_localize(None)
        return df

    def _get_headline(self, text: str) -> str:
        """Get the first line of five words or more that is no letterhead."""
        lines = text.split("\n")
        for line in lines:
            if len(line.split()) >= 5 and not LETTERHEAD.search(line):
                return line
        return lines[0]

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

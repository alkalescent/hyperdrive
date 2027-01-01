"""Tests for the text of company reports from EDGAR. All filings are made up."""

import logging
import os
import re
from collections.abc import Generator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests
import responses

from hyperdrive import Constants as C
from hyperdrive.Sentiment import Analyst
from hyperdrive.sources.Edgar import Edgar

IDENTITY = "Example Research research@example.com"
TICKERS = "https://www.sec.gov/files/company_tickers.json"
INDEX = "https://data.sec.gov/submissions/CIK0000001234.json"
OLDER = "https://data.sec.gov/submissions/CIK0000001234-submissions-001.json"
FOLDER = "https://www.sec.gov/Archives/edgar/data/1234"

RISK_TEXT = "We sell one product, and a fall in its price would lower our income. " * 4
MDA_TEXT = "Sales rose because we opened two stores and closed none of the others. " * 3

ANNUAL_PAGE = f"""<?xml version='1.0' encoding='ASCII'?>
<html xmlns:ix="http://www.xbrl.org/2013/inlineXBRL"><head><title>x-10k</title></head>
<body><div style="display:none"><ix:header><ix:hidden>hidden fact</ix:hidden>
</ix:header></div>
<p style="display: none">also hidden</p>
<table><tr><td>Item&#160;1A.</td><td>Risk Factors</td><td>5</td></tr>
<tr><td>Item&#160;1B.</td><td>Unresolved Staff Comments</td><td>9</td></tr>
<tr><td>Item&#160;7.</td><td>Management&#8217;s Discussion and Analysis</td></tr>
<tr><td>Item&#160;7A.</td><td>Quantitative Disclosures</td></tr></table>
<p>Item 1. Business</p><p>We make lamps.</p>
<p><span>I</span><span>TEM 1A. R</span><span>ISK</span> FACTORS</p>
<p>{RISK_TEXT}</p>
<p>Item 7 of this report shows
our sales.</p>
<p>Item 1A. Risk Factors (continued)</p>
<p>The last risk.</p>
<p>ITEM 1B. UNRESOLVED STAFF COMMENTS</p><p>None.</p>
<table><tr><td><div>Item 7.</div></td>
<td><div>Management&#8217;s Discussion and Analysis</div></td></tr></table>
<p>Item 1A, &#8220;Risk Factors,&#8221; names what could change this.</p>
<p>{MDA_TEXT}</p>
<p>Item 7A. Quantitative Disclosures</p><p>None.</p>
</body></html>"""

QUARTERLY_LINES = f"""PART I
Item 1. Financial Statements
Item 2. Management's Discussion and Analysis
{MDA_TEXT}
Item 3. Quantitative Disclosures
PART II
Item 1A. Risk Factors
{RISK_TEXT}
SIGNATURES
The company has signed this report."""

OLD_SUBMISSION = f"""<SEC-HEADER>ACCESSION NUMBER: 0000001234-96-000001
</SEC-HEADER>
<DOCUMENT>
<TYPE>10-K
<SEQUENCE>1
<TEXT>
<PAGE>
                     ANNUAL REPORT

Item 7.  Management's Discussion and
         Analysis of Financial Condition

{MDA_TEXT}

<TABLE>
<CAPTION>
<S>      <C>
Sales    100
</TABLE>

Item 8.  Financial Statements
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>EX-27
<TEXT>
An exhibit.
</TEXT>
</DOCUMENT>"""


NEWS_SUBMISSION = f"""<SEC-DOCUMENT>0000001234-26-000009.txt : 20260401
<DOCUMENT>
<TYPE>8-K
<SEQUENCE>1
<FILENAME>news.htm
<TEXT>
<html><body><p>Item 2.02 Results. The release is attached as EX-99.1.</p></body></html>
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>EX-10.1
<TEXT>
<html><body><p>A contract.</p></body></html>
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>EX-99.1
<SEQUENCE>2
<FILENAME>release.htm
<DESCRIPTION>PRESS RELEASE
<TEXT>
<html><head><title>x-ex99</title></head><body><p>Lamps Inc. reports</p>
<p>{MDA_TEXT}</p></body></html>
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>EX-99.1
<FILENAME>release.pdf
<TEXT>
<PDF>
begin 644 release.pdf
M)5!$1BTQ
end
</PDF>
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>EX-99.1
<TEXT>
<html><body><p>Slides of the call</p></body></html>
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>GRAPHIC
<FILENAME>logo.jpg
<TEXT>
begin 644 logo.jpg
M_]C_X
end
</TEXT>
</DOCUMENT>"""


def get_index_page(filings: list[tuple[str, str, str, str, str]]) -> dict[str, Any]:
    """Build one page of EDGAR's list of a company's filings."""
    names = "form filingDate reportDate accessionNumber primaryDocument".split()
    columns = zip(*filings, strict=True)
    page = {name: list(column) for name, column in zip(names, columns, strict=True)}
    # The list knows no hour before the year 2000, and writes the day's start
    page["acceptanceDateTime"] = [
        f"{day}T05:00:00.000Z" if day < "2000" else f"{day}T20:05:09.000Z"
        for day in page["filingDate"]
    ]
    page["items"] = ["2.02,9.01" if form == "8-K" else "" for form in page["form"]]
    return {**page, "size": [100] * len(filings)}


@pytest.fixture
def mock_sec(mock_env_vars: None) -> Generator[responses.RequestsMock, None, None]:
    """Mock the pages of the SEC, which answer only what a test asks for."""
    recent = [
        ("10-Q", "2026-05-01", "2026-03-31", "0000001234-26-000002", "q1.htm"),
        ("8-K", "2026-04-01", "2026-04-01", "0000001234-26-000009", "news.htm"),
        ("10-K", "2026-02-01", "2025-12-31", "0000001234-26-000001", "annual.htm"),
    ]
    older = [("10-K", "1996-03-01", "", "0000001234-96-000001", "")]
    page = {"name": OLDER.split("/")[-1], "filingCount": 1}
    page |= {"filingFrom": "1996-03-01", "filingTo": "1996-03-01"}
    filings = {"recent": get_index_page(recent), "files": [page]}
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        company = {"cik_str": 1234, "ticker": "LAMP-A", "title": "Lamps Inc."}
        rsps.get(TICKERS, json={"0": company})
        rsps.get(INDEX, json={"cik": "0000001234", "filings": filings})
        rsps.get(OLDER, json=get_index_page(older))
        rsps.get(f"{FOLDER}/000000123426000001/annual.htm", body=ANNUAL_PAGE)
        quarter = "".join(f"<p>{line}</p>" for line in QUARTERLY_LINES.split("\n"))
        rsps.get(f"{FOLDER}/000000123426000002/q1.htm", body=quarter)
        rsps.get(f"{FOLDER}/0000001234-96-000001.txt", body=OLD_SUBMISSION)
        rsps.get(f"{FOLDER}/0000001234-26-000009.txt", body=NEWS_SUBMISSION)
        yield rsps


@pytest.fixture
def no_wait(monkeypatch: pytest.MonkeyPatch) -> Generator[MagicMock, None, None]:
    """Skip the waits, and forget the requests and refusals of other tests."""
    monkeypatch.setattr(Edgar, "last_api_call_time", 0.0)
    monkeypatch.setattr(Edgar, "refused_until", 0.0)
    with patch("hyperdrive.DataSource.sleep") as sleep:
        yield sleep


@pytest.fixture
def edgar(
    mock_file_ops: dict[str, MagicMock],
    no_wait: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> Edgar:
    """Create Edgar instance with a made-up identity."""
    monkeypatch.setenv("EDGAR_IDENTITY", IDENTITY)
    return Edgar()


class TestRequests:
    """Tests for the one way in which every page of the SEC is requested."""

    def test_the_identity_goes_to_the_sec(
        self, edgar: Edgar, mock_sec: responses.RequestsMock
    ) -> None:
        """Test a request names the user, and would not follow a redirect."""
        edgar.get_cik("LAMP-A")
        request = mock_sec.calls[0].request
        assert request.headers["User-Agent"] == IDENTITY

        mock_sec.replace(
            responses.GET, INDEX, status=302, headers={"Location": "https://x.example"}
        )
        with pytest.raises(Exception, match="302"):
            edgar.get_filings("1234")
        assert len(mock_sec.calls) == 2

    def test_no_identity_no_request(
        self,
        mock_file_ops: dict[str, MagicMock],
        mock_sec: responses.RequestsMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test nothing is requested without an identity."""
        monkeypatch.delenv("EDGAR_IDENTITY", raising=False)
        with pytest.raises(Exception, match="EDGAR_IDENTITY"):
            Edgar().get_cik("LAMP-A")
        assert len(mock_sec.calls) == 0

    def test_the_identity_is_never_shown(
        self,
        mock_file_ops: dict[str, MagicMock],
        no_wait: MagicMock,
        mock_sec: responses.RequestsMock,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test errors, logs, and output leave it out, also when it is malformed."""
        caplog.set_level(logging.DEBUG)
        monkeypatch.setenv("EDGAR_IDENTITY", f" {IDENTITY}\n")
        edgar = Edgar()
        assert edgar.get_cik("LAMP-A") == 1234

        mock_sec.replace(responses.GET, INDEX, status=403, body=f"Who is {IDENTITY}?")
        shown = []
        for _ in range(2):
            with pytest.raises(Exception, match="SEC") as error:
                edgar.get_filings("1234")
            shown.append(str(error.value))

        output = capsys.readouterr()
        text = "\n".join([*shown, caplog.text, output.out, output.err])
        for word in IDENTITY.split():
            assert word not in text

    def test_all_objects_take_turns(
        self, edgar: Edgar, mock_sec: responses.RequestsMock, no_wait: MagicMock
    ) -> None:
        """Test a second object waits for the request of the first."""
        with (
            patch("hyperdrive.DataSource.time", return_value=1000.25),
            patch("hyperdrive.sources.Edgar.time", return_value=1000.0),
        ):
            edgar.get_cik("LAMP-A")
            no_wait.assert_not_called()
            Edgar().get_cik("LAMP-A")
        no_wait.assert_called_once_with(C.SEC_DELAY - 0.25)

    @pytest.mark.parametrize("status", [403, 429])
    def test_a_refusal_stops_every_request(
        self, edgar: Edgar, mock_sec: responses.RequestsMock, status: int
    ) -> None:
        """Test no object asks again until ten minutes after a refusal."""
        mock_sec.replace(responses.GET, INDEX, status=status)
        with patch("hyperdrive.sources.Edgar.time", return_value=1000.0) as clock:
            with pytest.raises(Exception, match=str(status)):
                edgar.get_filings("1234")
            clock.return_value = 1599.0
            with pytest.raises(Exception, match="refused one before"):
                Edgar().get_cik("LAMP-A")
            assert len(mock_sec.calls) == 1

            clock.return_value = 1600.0
            assert Edgar().get_cik("LAMP-A") == 1234

    def test_only_a_dropped_connection_is_tried_again(
        self, edgar: Edgar, mock_sec: responses.RequestsMock
    ) -> None:
        """Test an answer is final, while a request without one is repeated."""
        mock_sec.replace(responses.GET, INDEX, status=500)
        with pytest.raises(Exception, match="500"):
            edgar.get_filings("1234")
        assert len(mock_sec.calls) == 1

        mock_sec.replace(responses.GET, TICKERS, body=requests.ConnectionError("gone"))
        with pytest.raises(requests.ConnectionError):
            edgar.get_cik("LAMP-A")
        assert len(mock_sec.calls) == 1 + C.DEFAULT_RETRIES


class TestFilings:
    """Tests for the list and the text of a company's filings."""

    def test_get_cik(self, edgar: Edgar, mock_sec: responses.RequestsMock) -> None:
        """Test a symbol in either spelling, a number, and an unknown symbol."""
        assert edgar.get_cik("0000001234") == 1234
        assert len(mock_sec.calls) == 0
        assert edgar.get_cik("lamp.a") == 1234
        with pytest.raises(Exception, match="no OLD. A delisted company"):
            edgar.get_cik("OLD")
        assert len(mock_sec.calls) == 1

    def test_get_filings(self, edgar: Edgar, mock_sec: responses.RequestsMock) -> None:
        """Test both index pages become one list of reports from old to new."""
        df = edgar.get_filings("1234")

        assert df[C.TIME].dt.strftime(C.DATE_FMT).tolist() == [
            "1996-03-01",
            "2026-02-01",
            "2026-05-01",
        ]
        assert df[C.PERIOD].isna().tolist() == [True, False, False]
        assert df[C.PERIOD].iloc[-1] == pd.Timestamp("2026-03-31")
        assert set(df[C.CIK]) == {1234}
        assert df[C.FORM].tolist() == ["10-K", "10-K", "10-Q"]
        assert df[C.DOCUMENT].tolist() == ["", "annual.htm", "q1.htm"]
        assert df[C.ACCESSION].iloc[0] == "0000001234-96-000001"
        columns = [C.TIME, C.CIK, C.FORM, C.PERIOD, C.ACCESSION, C.DOCUMENT]
        assert list(df.columns) == [*columns, C.ITEMS, C.ACCEPTED]
        # Without an hour, a filing counts from the end of its day in New York
        assert df[C.ACCEPTED].astype(str).tolist() == [
            "1996-03-02 05:00:00",
            "2026-02-01 20:05:09",
            "2026-05-01 20:05:09",
        ]

    def test_get_filings_in_a_timeframe(
        self, edgar: Edgar, mock_sec: responses.RequestsMock
    ) -> None:
        """Test an older index page is requested only when the timeframe needs it."""
        edgar.traveller = MagicMock()
        edgar.traveller.convert_dates.return_value = ("2026-02-02", "2026-12-31")

        df = edgar.get_filings("1234", timeframe="11m")

        assert df[C.DOCUMENT].tolist() == ["q1.htm"]
        assert [call.request.url for call in mock_sec.calls] == [INDEX]
        assert edgar.get_filings("1234", forms=["10-K"]).empty

    def test_get_filing_texts(
        self, edgar: Edgar, mock_sec: responses.RequestsMock
    ) -> None:
        """Test each report comes with its text and the parts that it has."""
        df = edgar.get_filing_texts("LAMP.A")

        old, annual, quarter = df[C.TEXT]
        assert old.startswith("ANNUAL REPORT\nItem 7. Management's Discussion and An")
        assert "We make lamps." in annual
        assert quarter == "\n".join(
            line.strip() for line in QUARTERLY_LINES.split("\n")
        )
        assert df[C.RISKS].isna().tolist() == [True, False, False]
        for part, body in ((C.RISKS, RISK_TEXT), (C.MDA, MDA_TEXT)):
            for found in df[part].dropna():
                assert body.strip() in found
        similar = Analyst().compare_filings(df, C.MDA)
        assert similar[C.COSINE].isna().tolist() == [True, False, True]
        assert similar[C.COSINE].iloc[1] > 0.9


class TestReleases:
    """Tests for the press releases attached to 8-K filings."""

    @pytest.mark.parametrize("item", ["", "2.02"])
    def test_get_releases(
        self, edgar: Edgar, mock_sec: responses.RequestsMock, item: str
    ) -> None:
        """Test each exhibit 99 is a row, without the filing, contracts, and files."""
        df = edgar.get_releases("1234", item=item)

        # Some filings give two releases the same name
        assert df[C.EXHIBIT].tolist() == ["EX-99.1", "EX-99.1"]
        assert df[C.TEXT].tolist() == [
            f"Lamps Inc. reports\n{MDA_TEXT.strip()}",
            "Slides of the call",
        ]
        assert df.iloc[0].drop([C.EXHIBIT, C.TEXT]).to_dict() == {
            C.TIME: pd.Timestamp("2026-04-01 20:05:09"),
            C.CIK: 1234,
            C.FORM: "8-K",
            C.PERIOD: pd.Timestamp("2026-04-01"),
            C.ACCESSION: "0000001234-26-000009",
            C.ITEMS: "2.02,9.01",
        }

    def test_another_item_sends_no_request(
        self, edgar: Edgar, mock_sec: responses.RequestsMock
    ) -> None:
        """Test a filing on other items is not fetched, nor one like 12.02."""
        for item in ("5.02", "2.0"):
            assert edgar.get_releases("1234", item=item).empty
        urls = [str(call.request.url) for call in mock_sec.calls]
        assert not any("Archives" in url for url in urls)

    @pytest.mark.parametrize(
        ("kind", "found"),
        [("EX-99", True), ("ex-99.01", True), ("EX-99.A", True), ("EX-9", False)],
    )
    def test_numbered_forms(
        self,
        edgar: Edgar,
        mock_sec: responses.RequestsMock,
        kind: str,
        found: bool,
    ) -> None:
        """Test the names that companies give the exhibit, in a plain text."""
        body = f"<DOCUMENT>\n<TYPE>{kind}\n<TEXT>\nNews\n</TEXT>\n</DOCUMENT>"
        mock_sec.get(f"{FOLDER}/0000001234-05-000001.txt", body=body)
        releases = edgar.get_filing_releases(1234, "0000001234-05-000001")
        assert releases == ([(kind.upper(), "News")] if found else [])


MASTER = "https://www.sec.gov/Archives/edgar/full-index/2026/QTR2/master.idx"
LIST = """Description:           Master Index of EDGAR Dissemination Feed
Last Data Received:    April 2, 2026

CIK|Company Name|Form Type|Date Filed|Filename
--------------------------------------------------------------------------------
1234|LAMPS INC|8-K|2026-04-01|edgar/data/1234/0000001234-26-000009.txt
1234|LAMPS INC|8-K|2026-04-02|edgar/data/1234/0000001234-26-000010.txt
1234|LAMPS INC|8-K/A|2026-04-01|edgar/data/1234/0000001234-26-000011.txt
77|OLD CO|8-K|2026-04-01|edgar/data/77/0000000077-26-000001.txt
88|OLD CO FINANCE|8-K|2026-04-01|edgar/data/88/0000000077-26-000001.txt
1234|LAMPS INC|10-Q|2026-04-01|edgar/data/1234/0000001234-26-000012.txt
"""


def get_header(accepted: str, *topics: str) -> str:
    """Build what stands above the documents of a submission."""
    lines = [f"<ACCEPTANCE-DATETIME>{accepted}"] if accepted else []
    lines += ["<SEC-HEADER>", *(f"ITEM INFORMATION:\t\t{topic}" for topic in topics)]
    return "\n".join([*lines, "ITEM INFORMATION:\t\t", "</SEC-HEADER>", ""])


@pytest.fixture
def mock_day(mock_sec: responses.RequestsMock) -> responses.RequestsMock:
    """Mock a day with an earnings release and news of a company that is gone."""
    mock_sec.get(MASTER, body=LIST)
    lamps = get_header("20260331180509", C.EARNINGS, "Other Events") + NEWS_SUBMISSION
    mock_sec.replace(
        responses.GET, f"{FOLDER}/0000001234-26-000009.txt", body=lamps.encode()
    )
    exhibit = "<DOCUMENT>\n<TYPE>EX-99\n<TEXT>\nOld Co\nsells all\n</TEXT>\n</DOCUMENT>"
    # A release can quote the line of another item, which is not in the header
    body = (
        get_header("", "Other Events") + exhibit + f"\nITEM INFORMATION: {C.EARNINGS}"
    )
    mock_sec.get(f"{FOLDER[:-4]}77/0000000077-26-000001.txt", body=body)
    return mock_sec


class TestMarketReleases:
    """Tests for the press releases that all companies filed on a day."""

    def test_releases_on_earnings(
        self, edgar: Edgar, mock_day: responses.RequestsMock
    ) -> None:
        """Test the releases of a day, with the time at which the SEC took them."""
        df = edgar.get_market_news("2026-04-01")

        assert df[C.ARTICLE].tolist() == [f"0000001234-26-000009-{n}" for n in (1, 2)]
        # 18:05 in New York, in summer time, on the day before the date of filing
        assert df[C.TIME].unique().tolist() == [pd.Timestamp("2026-03-31 22:05:09")]
        assert df.iloc[0].drop([C.TIME, C.ARTICLE]).to_dict() == {
            C.SYMBOL: "LAMP.A",
            C.PUBLISHER: "LAMPS INC",
            C.TITLE: MDA_TEXT.strip(),
            C.CONTENT: f"Lamps Inc. reports\n{MDA_TEXT.strip()}",
            C.LINK: f"{FOLDER}/0000001234-26-000009.txt",
            C.CIK: 1234,
            C.EXHIBIT: "EX-99.1",
            C.TOPICS: f"{C.EARNINGS} | Other Events",
        }

    def test_releases_on_every_item(
        self, edgar: Edgar, mock_day: responses.RequestsMock
    ) -> None:
        """Test a filing for two companies, without an hour or a symbol, is one row."""
        df = Edgar(every_item=True).get_market_news("2026-04-01")

        assert df[C.PUBLISHER].tolist() == ["LAMPS INC", "LAMPS INC", "OLD CO"]
        last = df.iloc[-1]
        assert last[C.SYMBOL] is None
        assert last[C.TIME] == pd.Timestamp("2026-04-02 03:59:59")
        assert last[C.TITLE] == "Old Co sells all"

    def test_requests_of_a_day(
        self, edgar: Edgar, mock_day: responses.RequestsMock
    ) -> None:
        """Test one list serves a quarter, and a filing takes one request."""
        assert edgar.get_market_news("2026-04-03").empty
        edgar.get_market_news("2026-04-01")
        edgar.get_market_news("2026-04-01")

        urls = [str(call.request.url) for call in mock_day.calls]
        filings = [url for url in urls if "/data/" in url]
        assert urls.count(MASTER) == urls.count(TICKERS) == 1
        assert len(filings) == 2 * 2
        assert len(urls) == 2 + 2 * 2

    @pytest.mark.parametrize(
        ("date", "quarter"),
        [("2026-03-31", 1), ("2026-06-30", 2), ("2026-07-01", 3), ("2026-12-31", 4)],
    )
    def test_quarter_of_a_day(
        self, edgar: Edgar, mock_sec: responses.RequestsMock, date: str, quarter: int
    ) -> None:
        """Test a day is looked up in the list of its own quarter."""
        mock_sec.get(MASTER.replace("QTR2", f"QTR{quarter}"), body=LIST)
        assert edgar.get_market_news(date).empty

    def test_every_symbol_gets_a_row(
        self, edgar: Edgar, mock_day: responses.RequestsMock
    ) -> None:
        """Test a company with two kinds of shares."""
        edgar.ciks = {"LAMP-A": 1234, "LAMP-B": 1234, "X": 1}
        df = edgar.get_market_news("2026-04-01")
        assert df[C.SYMBOL].tolist() == ["LAMP.A", "LAMP.B"] * 2

    @pytest.mark.parametrize("every_item", [False, True])
    def test_save_market_news(
        self,
        edgar: Edgar,
        mock_day: responses.RequestsMock,
        every_item: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test the two kinds of run keep files of their own."""
        source = Edgar(every_item=every_item)
        source.reader = MagicMock(load_csv=MagicMock(return_value=pd.DataFrame()))
        source.writer = MagicMock()

        path = source.save_market_news("2026-04-01")

        folder = "sec_all" if every_item else "sec"
        assert path == os.path.join("data", "news", folder, "2026-04-01.csv")
        saved = source.writer.save_csv.call_args.args[1]
        assert len(saved) == (3 if every_item else 2)
        assert saved[C.TIME].iloc[0] == "2026-03-31 22:05:09"

    @pytest.mark.parametrize(
        ("since", "days"),
        [
            ("", ["2026-12-30", "2026-12-31", "2027-01-04"]),
            ("2026-12-31", ["2026-12-31", "2027-01-04"]),
            ("2027-01-05", []),
        ],
    )
    def test_days_that_the_sec_has_listed(
        self, edgar: Edgar, since: str, days: list[str]
    ) -> None:
        """Test weekends, New Year's Day, and the day whose list may be missing."""
        with patch("hyperdrive.DataSource.datetime") as clock:
            clock.now.return_value = datetime(2027, 1, 6, 0, 45, tzinfo=UTC)
            assert edgar.get_news_days(since) == days
            assert edgar.get_news_days("2004-08-01")[0] == "2004-08-23"

    @pytest.mark.parametrize(
        ("lines", "headline"),
        [
            (["Exhibit 99.1", "Lamps Inc. reports its best year"], 1),
            (["FOR IMMEDIATE RELEASE Investor Relations Contacts", "a b c d e"], 1),
            (
                [
                    "Lamps Inc. Tel: (919) 555-0100 or write",
                    "News of the first quarter",
                ],
                1,
            ),
            (["Lamps Inc.", "Record sales"], 0),
        ],
    )
    def test_headline(self, edgar: Edgar, lines: list[str], headline: int) -> None:
        """Test the line that is scored is no letterhead."""
        assert edgar._get_headline("\n".join(lines)) == lines[headline]


class TestPlainText:
    """Tests for turning a document into text."""

    def test_page(self, edgar: Edgar) -> None:
        """Test paragraphs and rows become lines, without the hidden facts."""
        lines = edgar.get_plain_text(ANNUAL_PAGE).split("\n")
        assert lines[0] == "Item 1A. Risk Factors 5"
        assert "ITEM 1A. RISK FACTORS" in lines
        assert "Item 7 of this report shows our sales." in lines
        assert not re.search("hidden|x-10k|encoding", " ".join(lines))

    def test_preformatted_page(self, edgar: Edgar) -> None:
        """Test a page that keeps the line breaks of a plain text."""
        markup = "<html><body><pre>First\nline\n\nSecond</pre>Third</body></html>"
        assert edgar.get_plain_text(markup) == "First line\nSecond\nThird"

    def test_old_submission(self, edgar: Edgar) -> None:
        """Test only the main document is read, without the tags of its time."""
        text = edgar.get_plain_text(OLD_SUBMISSION)
        assert text.split("\n")[-2:] == ["Sales 100", "Item 8. Financial Statements"]
        assert "exhibit" not in text
        assert "<" not in text

    def test_earlier_encoding(
        self, edgar: Edgar, mock_sec: responses.RequestsMock
    ) -> None:
        """Test a page that is no UTF-8 keeps its apostrophes."""
        body = "<p>Management\u2019s view</p>".encode("cp1252")
        mock_sec.get(f"{FOLDER}/000000123400000001/a.htm", body=body)
        text = edgar.get_filing_text(1234, "0000001234-00-000001", "a.htm")
        assert text == "Management\u2019s view"


class TestParts:
    """Tests for finding the Risk Factors and the MD&A."""

    def test_annual_report(self, edgar: Edgar) -> None:
        """Test neither contents, mentions, nor page headers cut a part short."""
        parts = edgar.get_parts(edgar.get_plain_text(ANNUAL_PAGE))

        risks = parts[C.RISKS].split("\n")
        assert risks[0] == "ITEM 1A. RISK FACTORS"
        assert risks[1] == RISK_TEXT.strip()
        assert risks[-1] == "The last risk."
        mda = parts[C.MDA].split("\n")
        assert mda[0] == "Item 7."
        assert mda[-1] == MDA_TEXT.strip()
        assert len(mda) == 4

    def test_quarterly_report(self, edgar: Edgar) -> None:
        """Test the same titles are found under a 10-Q's item numbers."""
        parts = edgar.get_parts(QUARTERLY_LINES)
        assert parts[C.MDA].startswith("Item 2. Management's Discussion and Analysis")
        assert parts[C.MDA].endswith(MDA_TEXT)
        assert parts[C.RISKS].endswith(RISK_TEXT)

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "Item 1A. Risk Factors\nNot applicable.\nItem 2. Properties",
            f"Our risks\n{RISK_TEXT}",
            f"Item 1A of this report\n{RISK_TEXT}",
            f"Item 1A. Risk Factors in this annual report\n{RISK_TEXT}",
        ],
    )
    def test_no_part(self, edgar: Edgar, text: str) -> None:
        """Test a part without its heading, or without content, is not found."""
        assert edgar.get_parts(text) == {}


def test_edgar_is_a_data_source() -> None:
    """Test the collector is imported from where every provider is."""
    from hyperdrive import DataSource

    assert DataSource.Edgar is Edgar

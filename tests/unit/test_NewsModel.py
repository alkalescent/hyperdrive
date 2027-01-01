"""Tests for the NewsModel module, with a made-up model in place of the weights."""

import re
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import torch

from hyperdrive import Constants as C
from hyperdrive.NewsModel import MODEL, REVISION, NewsModel
from hyperdrive.Sentiment import Analyst

WINNER = re.compile(r"(\w+) wins")
LOSER = re.compile(r"(\w+) loses")


class FakeTokenizer:
    """Tokenizer whose only word is the place of a pair in its list."""

    def __init__(self) -> None:
        """Start with no pairs."""
        self.pairs: list[tuple[str, str]] = []
        self.batches: list[int] = []
        self.options: dict[str, Any] = {}

    def __call__(
        self, texts: list[str], statements: list[str], **options: Any
    ) -> dict[str, torch.Tensor]:
        """Note the pairs and their options."""
        start = len(self.pairs)
        self.pairs += zip(texts, statements, strict=True)
        self.batches.append(len(texts))
        self.options = options
        return {"places": torch.arange(start, len(self.pairs))}


class FakeModel:
    """Model that knows who wins and loses, with chances of 0.9 and 0.2."""

    def __init__(self, tokenizer: FakeTokenizer, labels: list[str]) -> None:
        """Read the pairs of the tokenizer."""
        self.tokenizer = tokenizer
        self.labels = labels
        self.config = SimpleNamespace(
            id2label=dict(enumerate(labels)),
            max_position_embeddings=512,
            hidden_size=2,
        )

    def eval(self) -> "FakeModel":
        """Return the model, as torch does."""
        return self

    def __call__(
        self, places: torch.Tensor, output_hidden_states: bool
    ) -> SimpleNamespace:
        """Judge each pair, and give its place as the inner features."""
        assert output_hidden_states
        chances = []
        for place in places:
            text, statement = self.tokenizer.pairs[int(place)]
            company = statement.removesuffix(".").split()[-1]
            pattern = WINNER if "good" in statement else LOSER
            chances.append(0.9 if company in pattern.findall(text) else 0.2)
        yes = torch.tensor(chances)
        columns = [yes if label == "entailment" else 1 - yes for label in self.labels]
        last = torch.stack([places, -places], dim=-1).float()
        return SimpleNamespace(
            logits=torch.stack(columns, dim=-1).log(),
            hidden_states=(None, torch.stack([last, last + 100], dim=1)),
        )


@pytest.fixture(params=[["entailment", "not_entailment"], ["neutral", "entailment"]])
def hub(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:
    """Stand in for the transformers package, with the labels in either order."""
    tokenizer = FakeTokenizer()
    hub = SimpleNamespace(
        tokenizer=tokenizer,
        AutoTokenizer=MagicMock(),
        AutoModelForSequenceClassification=MagicMock(),
    )
    hub.AutoTokenizer.from_pretrained.return_value = tokenizer
    hub.AutoModelForSequenceClassification.from_pretrained.return_value = FakeModel(
        tokenizer, request.param
    )
    monkeypatch.setitem(sys.modules, "transformers", hub)
    return hub


def test_one_article_can_be_good_and_bad(hub: SimpleNamespace) -> None:
    """Test the same news gets a score of its own for each company."""
    news = "Acme wins the case that Bolt loses"

    scores = NewsModel().get_scores([news] * 3, ["Acme", "Bolt", "Corto"])

    # 0.9 - 0.2 for the winner, 0.2 - 0.9 for the loser, and no news for the third
    np.testing.assert_allclose(scores, [0.7, -0.7, 0], atol=1e-6)


@pytest.mark.parametrize("batch", [1, 2, 3, 50])
def test_scores_keep_the_order_of_the_texts(hub: SimpleNamespace, batch: int) -> None:
    """Test batches of texts of like length return to the caller's order."""
    texts = [
        "Acme wins after a long and costly trial in three states",
        "Acme loses",
        "Today Acme wins",
        "Nothing happened to Acme",
        "Yesterday Acme loses again",
    ]

    chances, features = NewsModel(batch=batch).read(texts, ["Acme"] * 5)

    expected = [[0.9, 0.2], [0.2, 0.9], [0.9, 0.2], [0.2, 0.2], [0.2, 0.9]]
    np.testing.assert_allclose(chances, expected, atol=1e-6)
    sizes = hub.tokenizer.batches
    assert sum(sizes) == 10 and max(sizes) == 2 * min(batch, 5)
    # The features of a text are the last layer's first place for both statements
    for row, text in zip(features, texts, strict=True):
        good, bad = int(row[0]), int(row[2])
        assert row.tolist() == [good, -good, bad, -bad]
        assert hub.tokenizer.pairs[good] == (text, "This news is good for Acme.")
        assert hub.tokenizer.pairs[bad] == (text, "This news is bad for Acme.")


def test_weights_are_pinned_and_run_no_code(hub: SimpleNamespace) -> None:
    """Test the full commit, safetensors, no remote code, and a single load."""
    model = NewsModel()
    hub.AutoTokenizer.from_pretrained.assert_not_called()

    model.get_scores(["Acme wins"], ["Acme"])
    model.get_scores(["Acme loses"], ["Acme"])

    assert re.fullmatch("[0-9a-f]{40}", REVISION)
    hub.AutoTokenizer.from_pretrained.assert_called_once_with(
        MODEL, revision=REVISION, trust_remote_code=False
    )
    hub.AutoModelForSequenceClassification.from_pretrained.assert_called_once_with(
        MODEL,
        revision=REVISION,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
    )
    # A long article may lose its end, and never the statement
    assert hub.tokenizer.options["truncation"] == "only_first"
    assert hub.tokenizer.options["max_length"] == 512


def test_own_statements(hub: SimpleNamespace) -> None:
    """Test another wording reaches the model."""
    statements = ("A good day at {company}.", "A bad day at {company}.")
    NewsModel(statements=statements).get_scores(["Acme wins"], ["Acme"])
    assert [pair[1] for pair in hub.tokenizer.pairs] == [
        "A good day at Acme.",
        "A bad day at Acme.",
    ]


def test_scorer_fits_the_text_score(hub: SimpleNamespace) -> None:
    """Test a long text is scored in passages for the company of the scorer."""
    text = "Acme wins this " + "Acme loses now"
    scorer = NewsModel().get_scorer("Acme")

    assert Analyst().get_text_score(text, scorer, words=3) == pytest.approx(0)
    assert Analyst().get_text_score(text, scorer, words=4) == pytest.approx(
        (4 * 0.7 - 2 * 0) / 6
    )


def test_score_articles(hub: SimpleNamespace) -> None:
    """Test each row is scored for its company, by name where one is known."""
    articles = pd.DataFrame(
        {
            C.SYMBOL: ["ACM", "BLT", "ACM"],
            C.TITLE: ["Acme wins and BLT loses", "Acme wins and BLT loses", None],
        },
        index=pd.Index([7, 3, 5]),
    )

    scored = NewsModel().score_articles(articles, {"ACM": "Acme"})

    assert scored[C.SCORE].round(6).tolist() == [0.7, -0.7, 0]
    assert scored.index.tolist() == [7, 3, 5]
    assert C.SCORE not in articles


def test_articles_are_read_with_the_start_of_their_text(hub: SimpleNamespace) -> None:
    """Test the summary is read, the text only without one, and neither for long."""
    articles = pd.DataFrame(
        {
            C.SYMBOL: "Acme",
            C.TITLE: ["Results are out", "Results are out", "Acme loses", None, None],
            C.SUMMARY: ["Acme wins", None, None, "Acme wins", None],
            C.CONTENT: ["Acme loses", "Acme wins", None, None, None],
        }
    )

    scores = NewsModel().score_articles(articles)[C.SCORE]
    assert scores.round(6).tolist() == [0.7, 0.7, -0.7, 0.7, 0]
    read = {text for text, _ in hub.tokenizer.pairs}
    assert "Results are out. Acme wins" in read
    assert {"Acme loses", "Acme wins", ""} <= read

    late = articles.iloc[:1].assign(**{C.SUMMARY: "x " * 450 + "Acme wins"})
    assert NewsModel().score_articles(late)[C.SCORE].tolist() == pytest.approx([0])


def test_uneven_and_empty_input(hub: SimpleNamespace) -> None:
    """Test a missing company raises, and no texts give no scores."""
    with pytest.raises(ValueError, match="2 texts need as many companies"):
        NewsModel().get_scores(["Acme wins", "Acme loses"], ["Acme"])
    assert NewsModel().get_scores([], []).shape == (0,)


def test_missing_packages_are_named(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the error says what to install."""
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match=r'pip install "hyperdrive\[news\]"'):
        NewsModel().load()


def test_import_needs_no_extra_package() -> None:
    """Test a normal import loads neither torch nor transformers."""
    code = (
        "import sys, hyperdrive.NewsModel\n"
        "raise SystemExit(bool({'torch', 'transformers'} & sys.modules.keys()))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0

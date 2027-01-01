"""Tests for the NewsTrainer module, on made-up news and a made-up open model."""

import pickle
from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from hyperdrive import Constants as C
from hyperdrive.NewsModel import NewsModel
from hyperdrive.NewsTrainer import NewsTrainer
from hyperdrive.Sentiment import Analyst

MOVES = {"soars": "positive", "sinks": "negative", "meets": "neutral"}
NAMES = {"ACM": "Acme", "BLT": "Bolt"}
DAYS = pd.date_range("2026-01-01", periods=40)


class MadeUpModel(NewsModel):
    """Open model that sees each move, and by itself overlooks every bad one."""

    def read(
        self, texts: Sequence[str], companies: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Look up the word after the company, and blur it a little."""
        moves = [
            text.split(f"{company} ")[1].split()[0]
            for text, company in zip(texts, companies, strict=True)
        ]
        features = np.array([[move == known for known in MOVES] for move in moves])
        blur = np.random.default_rng(0).normal(scale=0.1, size=features.shape)
        chances = np.array([[0.1 if move == "soars" else 0.02, 0.01] for move in moves])
        return chances, features + blur


def get_news(seed: int = 0) -> pd.DataFrame:
    """Make up ten articles a day that each judge two companies."""
    rng = np.random.default_rng(seed)
    rows = []
    for number in range(10 * len(DAYS)):
        moves = rng.choice(list(MOVES), size=2, p=[0.5, 0.2, 0.3])
        words = " ".join(f"w{word}" for word in rng.integers(1000, size=8))
        title = f"Acme {moves[0]} and Bolt {moves[1]} {words}"
        rows += [
            {
                C.SYMBOL: symbol,
                C.TIME: DAYS[number // 10] + pd.Timedelta(hours=number % 10),
                C.ARTICLE: f"a{number}",
                C.TITLE: title,
                C.SENTIMENT: MOVES[move],
            }
            for symbol, move in zip(NAMES, moves, strict=True)
        ]
    return pd.DataFrame(rows)


@pytest.fixture
def trainer() -> NewsTrainer:
    """Build a trainer on the made-up open model."""
    return NewsTrainer(MadeUpModel(revision="0123456789abcdef"), NAMES)


def test_split_goes_by_time(trainer: NewsTrainer) -> None:
    """Test the parts follow each other, each from the start of a day."""
    news = get_news()

    # The order of the rows says nothing about time
    parts = trainer.split(news.sample(frac=1, random_state=0))

    assert [len(part) for part in parts] == [560, 120, 120]
    assert [part[C.TIME].min() for part in parts] == [DAYS[0], DAYS[28], DAYS[34]]


def test_companies_of_an_article_stay_together(trainer: NewsTrainer) -> None:
    """Test a row with a later time goes where its article began."""
    news = get_news()
    # Day 27 is the last to train on, and one of its articles names Bolt a day later
    late = news.index[news[C.ARTICLE].eq("a279") & news[C.SYMBOL].eq("BLT")]
    news.loc[late, C.TIME] = DAYS[28]

    train, *later = trainer.split(news)

    assert train[C.ARTICLE].eq("a279").sum() == 2
    articles = [set(part[C.ARTICLE]) for part in (train, *later)]
    assert sum(map(len, articles)) == len(set.union(*articles))


@pytest.mark.parametrize(
    ("title", "kept"),
    [
        ("Acme soars and Bolt sinks", False),  # the same
        ("acme soars AND Bolt sinks", False),
        ("Acme soars while Bolt sinks", True),  # five words, and one is new
        ("Corto wins the case over its name", True),
    ],
)
def test_later_copies_are_left_out(
    trainer: NewsTrainer, title: str, kept: bool
) -> None:
    """Test a later part loses an article that repeats an earlier part."""
    news = get_news()
    news.loc[news[C.ARTICLE] == "a5", C.TITLE] = "Acme soars and Bolt sinks"
    later = {"a300", "a390"}
    for article in later:
        parts = trainer.split(
            news.assign(
                **{C.TITLE: news[C.TITLE].where(news[C.ARTICLE] != article, title)}
            )
        )
        # The last stretch is compared with both earlier parts
        found = set.union(*(set(part[C.ARTICLE]) for part in parts))
        assert "a5" in found
        assert later - found == (set() if kept else {article})


def test_one_changed_word_is_a_copy(trainer: NewsTrainer) -> None:
    """Test the limit that the constant promises, with a title of six words."""
    earlier = pd.Series(["Acme sells its plant in Ohio"])
    titles = pd.Series(["Acme sells a plant in Ohio", "Acme buys a plant in Ohio", ""])
    assert trainer._has_copy(titles, earlier).tolist() == [True, False, False]


def test_copies_within_a_part_stay(trainer: NewsTrainer) -> None:
    """Test only copies across the parts are left out."""
    news = get_news()
    news.loc[news[C.ARTICLE].isin(["a5", "a6"]), C.TITLE] = "Acme soars"
    assert sum(map(len, trainer.split(news))) == len(news)


def test_rows_without_a_label_are_left_out(trainer: NewsTrainer) -> None:
    """Test a missing or unknown label, and a missing title."""
    news = get_news()
    news.loc[0, C.SENTIMENT] = None
    news.loc[1, C.SENTIMENT] = "mixed"
    news.loc[2, C.TITLE] = None
    assert trainer.split(news)[0].index[0] == 3


def test_too_little_news(trainer: NewsTrainer) -> None:
    """Test a split that would leave a part empty."""
    news = get_news()
    with pytest.raises(ValueError, match="too few days"):
        trainer.split(news[news[C.TIME] < DAYS[1]])
    with pytest.raises(ValueError, match="only copies"):
        trainer.split(news.assign(**{C.TITLE: "Acme soars"}))


def test_training_learns_the_labels(trainer: NewsTrainer) -> None:
    """Test the comparison of the three ways to label the last stretch."""
    news = get_news()

    report = trainer.train(news)

    last = news[news[C.TIME] >= DAYS[34]][C.SENTIMENT].value_counts()
    recall = report["recall"].unstack()
    for name in ("trained", "open model", "commonest label"):
        counts = report.loc[name]["support"]
        assert counts[last.index].tolist() == last.tolist()
    assert recall.loc["trained"].min() > 0.95
    # The made-up open model takes bad news for neutral
    assert recall.loc["open model", list(MOVES.values())].tolist() == [1, 0, 1]
    assert recall.loc["commonest label", list(MOVES.values())].tolist() == [1, 0, 0]
    share = last["positive"] / last.sum()
    assert recall.loc["commonest label", "weighted avg"] == pytest.approx(share)


def test_the_last_stretch_stays_unseen(trainer: NewsTrainer) -> None:
    """Test its labels change the numbers, and nothing that is kept."""
    news = get_news()
    report = trainer.train(news)
    revision, last_day = trainer.revision, trainer.last_day
    late = news[C.TIME] >= DAYS[34]
    news.loc[late, C.SENTIMENT] = "negative"

    other = trainer.train(news)

    assert not other.equals(report)
    assert trainer.revision == revision
    assert trainer.revision.startswith("0123456789ab+")
    assert trainer.last_day == last_day == DAYS[33]
    # A label of the first part does change the classifier
    news.loc[news.index[:40], C.SENTIMENT] = "negative"
    trainer.train(news)
    assert trainer.revision != revision


def test_score_articles(trainer: NewsTrainer) -> None:
    """Test one article gets a score of its own for each company."""
    with pytest.raises(ValueError, match="Train"):
        trainer.score_articles(get_news())
    trainer.train(get_news())
    title = "Acme soars and Bolt sinks"
    article = {C.TIME: DAYS[39], C.ARTICLE: "new", C.TITLE: title}
    news = pd.DataFrame([{C.SYMBOL: symbol, **article} for symbol in NAMES])

    scored = trainer.score_articles(news)

    good, bad = scored[C.SCORE]
    assert 0.5 < good <= 1
    assert -1 <= bad < -0.5
    table = Analyst().get_score_table(scored, trainer.revision)
    assert table[C.REVISION].unique().tolist() == [trainer.revision]


def test_a_kept_trainer_scores_the_same(trainer: NewsTrainer) -> None:
    """Test the file holds the classifier, and not the open model's weights."""
    news = get_news()
    trainer.train(news)
    trainer.model.parts = (lambda: None, None)  # as loaded, and not to be pickled

    kept = pickle.loads(pickle.dumps(trainer))

    assert kept.model.parts is None
    assert kept.last_day == trainer.last_day
    pd.testing.assert_frame_equal(
        kept.score_articles(news), trainer.score_articles(news)
    )

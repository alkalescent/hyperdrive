"""An open text model that scores news for the companies it is about."""

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from . import Constants as C
from .Sentiment import Scorer

MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c"
# The weights are pinned, so that a score means the same on every machine and day.
REVISION = "bddf8c5411c34ac3565e16e04384fd68b2618dda"
# What the model judges for each company, in the order good, bad
STATEMENTS = ("This news is good for {company}.", "This news is bad for {company}.")
# Letters read of a summary or a text. Most summaries are shorter.
BODY = 900


class NewsModel:
    """A pinned open model that judges whether news is good or bad for a company.

    The model answers whether a statement follows from a text. It gets two statements
    for each company, one good and one bad, so an article can be good for one company
    and bad for another. It was not trained on prices or on a news provider's data.

    The sign of a score is its strong side. The size is small for most headlines, a
    few hundredths, since good news alone does not prove the statement.

    Attributes:
        name: Name of the model on huggingface.co, or a folder with a copy of it.
        revision: Commit of the weights. Store it next to the scores.
        statements: The good and the bad statement, with {company} in each.
        batch: Articles judged at a time.
    """

    def __init__(
        self,
        name: str = MODEL,
        revision: str = REVISION,
        statements: tuple[str, str] = STATEMENTS,
        batch: int = 8,
    ) -> None:
        """Describe the model. Its weights load on first use.

        Args:
            name: Name on huggingface.co, or a folder that holds the same revision.
            revision: Full commit hash of the weights.
            statements: The good and the bad statement, with {company} in each.
            batch: Articles judged at a time (default: 8).
        """
        self.name = name
        self.revision = revision
        self.statements = statements
        self.batch = batch
        self.parts: tuple[Any, Any] | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Leave the weights out of a pickle, since the revision names them."""
        return {**self.__dict__, "parts": None}

    def load(self) -> tuple[Any, Any]:
        """Load the tokenizer and the weights once, on the CPU.

        Returns:
            The tokenizer and the model.

        Raises:
            ImportError: If the packages of the "news" extra are missing.
        """
        if self.parts is None:
            try:
                from torch import float32
                from transformers import (
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                )
            except ImportError as error:
                raise ImportError(
                    "The news model needs more packages: pip install 'hyperdrive[news]'"
                ) from error
            # Weights in any format but safetensors can run code when they load
            pinned = {"revision": self.revision, "trust_remote_code": False}
            tokenizer = AutoTokenizer.from_pretrained(self.name, **pinned)
            model = AutoModelForSequenceClassification.from_pretrained(
                self.name, use_safetensors=True, dtype=float32, **pinned
            )
            self.parts = tokenizer, model.eval()
        return self.parts

    def read(
        self, texts: Sequence[str], companies: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Judge both statements for each pair of a text and a company.

        Args:
            texts: News, such as headlines. The model reads about 350 words of each.
            companies: The company that each text is judged for.

        Returns:
            The chances that the good and the bad statement hold (one row for each
            text, two columns), and the model's inner features of the two (one row
            for each text), for a classifier on top.

        Raises:
            ValueError: If there is not one company for each text.
        """
        if len(texts) != len(companies):
            raise ValueError(f"{len(texts)} texts need as many companies.")
        tokenizer, model = self.load()
        from torch import inference_mode

        yes = next(
            place
            for place, label in model.config.id2label.items()
            if label.lower() == "entailment"
        )
        # Texts of like length share a batch, since each is padded to the longest
        order = sorted(range(len(texts)), key=lambda row: len(texts[row]))
        chances = np.zeros((len(texts), 2))
        features = np.zeros((len(texts), 2 * model.config.hidden_size))
        for first in range(0, len(order), self.batch):
            rows = order[first : first + self.batch]
            words = tokenizer(
                [texts[row] for row in rows for _ in self.statements],
                [
                    statement.format(company=companies[row])
                    for row in rows
                    for statement in self.statements
                ],
                # A long text loses its end, and the statement stays whole
                truncation="only_first",
                max_length=model.config.max_position_embeddings,
                padding=True,
                return_tensors="pt",
            )
            with inference_mode():
                output = model(**words, output_hidden_states=True)
            chance = output.logits.softmax(-1)[:, yes]
            chances[rows] = chance.numpy().reshape(len(rows), -1)
            # The first place of the last layer sums up the text and the statement
            inner = output.hidden_states[-1][:, 0]
            features[rows] = inner.numpy().reshape(len(rows), -1)
        return chances, features

    def get_scores(self, texts: Sequence[str], companies: Sequence[str]) -> np.ndarray:
        """Score each text for its company.

        Args:
            texts: News, such as headlines.
            companies: The company that each text is scored for.

        Returns:
            One number for each text, from -1 (bad for the company) to 1 (good): the
            chance that the news is good minus the chance that it is bad.
        """
        chances, _ = self.read(texts, companies)
        return chances[:, 0] - chances[:, 1]

    def read_articles(
        self, articles: pd.DataFrame, names: Mapping[str, str] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Judge each article for its company, by its title and how its text starts.

        Args:
            articles: Articles as for score_articles.
            names: Company name of each symbol (default: the symbol itself).

        Returns:
            The chances and the inner features, as from read.
        """
        names = names or {}
        companies = [names.get(symbol, symbol) for symbol in articles[C.SYMBOL]]
        return self.read(self._get_texts(articles), companies)

    def _get_texts(self, articles: pd.DataFrame) -> list[str]:
        """Join each title with the start of its summary, or else of its text."""
        empty = pd.Series("", index=articles.index)
        summary, content = (
            articles.get(column, empty).fillna("") for column in (C.SUMMARY, C.CONTENT)
        )
        body = summary.where(summary != "", content).str.slice(0, BODY)
        title = articles[C.TITLE].fillna("")
        both = (title != "") & (body != "")
        return (title + both.map({True: ". ", False: ""}) + body).tolist()

    def score_articles(
        self, articles: pd.DataFrame, names: Mapping[str, str] | None = None
    ) -> pd.DataFrame:
        """Score each article for its company, by its title and how its text starts.

        Args:
            articles: Articles with [SYMBOL, TITLE] columns, as from
                Polygon.get_news, with one row for each article and company. With a
                SUMMARY or a CONTENT column, its first letters are read too. They
                often say what the title leaves open, and take about twice the time.
            names: Company name of each symbol (default: the symbol itself). A
                title says "Apple" more often than "AAPL".

        Returns:
            The articles with a SCORE column, for Analyst.get_score_table.
        """
        chances, _ = self.read_articles(articles, names)
        return articles.assign(**{C.SCORE: chances[:, 0] - chances[:, 1]})

    def get_scorer(self, company: str) -> Scorer:
        """Get the scorer of one company, for Analyst.get_text_score.

        Args:
            company: Name of the company.

        Returns:
            Function that gives one score for each passage of a list.
        """
        return partial(self._score_passages, company)

    def _score_passages(self, company: str, passages: list[str]) -> list[float]:
        """Score passages that are all about one company."""
        return self.get_scores(passages, [company] * len(passages)).tolist()

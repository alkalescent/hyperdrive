"""A light classifier that learns a provider's sentiment labels from its news.

The labels come from the provider's own model. So each measure here is the agreement
with that provider. It does not show that a label is right or that it moves a price.

A backtest may only use news from after the last training day, NewsTrainer.last_day,
since the classifier has learned from everything up to then.
"""

from collections.abc import Mapping
from hashlib import sha256

import numpy as np
import pandas as pd

from . import Constants as C
from .NewsModel import NewsModel
from .Sentiment import TONES
from .Utils import extra

with extra("news"):
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, f1_score, log_loss
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.class_weight import compute_sample_weight

# Shares of the articles, from old to new, where validation and the last stretch start
CUTS = (0.7, 0.85)
# Two titles are near copies if they share this much of their runs of three words.
# One changed word in a title of six words or more leaves a near copy.
NEAR = 0.6
# How freely the classifier may fit, from least to most
STRENGTHS = (0.0001, 0.001, 0.01, 0.1)


class NewsTrainer:
    """Fits a small classifier on top of an open model that stays as it is.

    It learns from the inner features that the open model has for an article and a
    company. Reading the articles takes nearly all of the time.

    To keep a trained one, give it to FileWriter.save_pickle. The file leaves out the
    weights of the open model.

    Attributes:
        model: The open model.
        names: Company name of each symbol.
        classifier: The fitted classifier, or None before training.
        revision: What gives the scores, to store next to them.
        last_day: Last day in UTC of the news used to fit and to choose the classifier.
    """

    def __init__(
        self, model: NewsModel | None = None, names: Mapping[str, str] | None = None
    ) -> None:
        """Set up the trainer.

        Args:
            model: The open model (default: the pinned one).
            names: Company name of each symbol (default: the symbol itself).
        """
        self.model = model or NewsModel()
        self.names = names
        self.classifier: Pipeline | None = None
        self.revision = ""
        self.last_day: pd.Timestamp | None = None

    def split(self, articles: pd.DataFrame) -> list[pd.DataFrame]:
        """Split labeled articles by time, with no article or near copy in two parts.

        Each part starts with a new day, and all companies of an article are in the
        same part. An article whose title nearly repeats one of an earlier part is
        left out, so the later parts hold only news that is new.

        Args:
            articles: Articles with [TIME, SYMBOL, ARTICLE, TITLE, SENTIMENT] columns,
                as from Polygon.get_market_news. Rows without a title or one of the
                three labels are left out. The model reads a SUMMARY column too.

        Returns:
            The articles to train on, to validate on, and of the last stretch.

        Raises:
            ValueError: If a part is empty.
        """
        df = articles[articles[C.SENTIMENT].isin(TONES) & articles[C.TITLE].notna()]
        days = df.groupby(C.ARTICLE)[C.TIME].transform("min").dt.normalize()
        starts = [days.quantile(cut, interpolation="higher") for cut in CUTS]
        part = sum((days >= start).astype(int) for start in starts)
        parts = [df[part == 0]]
        for number in (1, 2):
            later, earlier = df[part == number], df[part < number]
            if later.empty or earlier.empty:
                raise ValueError("The labeled articles cover too few days to split.")
            parts.append(later[~self._has_copy(later[C.TITLE], earlier[C.TITLE])])
        if any(rows.empty for rows in parts):
            raise ValueError("A part has only copies of earlier articles.")
        return parts

    def _has_copy(self, titles: pd.Series, earlier: pd.Series) -> np.ndarray:
        """Tell which titles nearly repeat an earlier one."""
        hasher = HashingVectorizer(
            ngram_range=(3, 3), token_pattern=r"\S+", binary=True, alternate_sign=False
        )
        # With the marks, a title of one word has runs too
        old, new = (
            hasher.transform("< < " + texts + " > >")
            for texts in (earlier.drop_duplicates(), titles)
        )
        closest = [
            (new[first : first + 500] @ old.T).max(axis=1).toarray().ravel()
            for first in range(0, new.shape[0], 500)
        ]
        return np.concatenate(closest) >= NEAR

    def train(self, articles: pd.DataFrame) -> pd.DataFrame:
        """Fit the classifier, and compare it on the last stretch of time.

        The first part of the articles fits it and the second chooses how freely. The
        last stretch only gives the numbers returned here. To choose anything by them
        uses that stretch up, and last_day is then its last day.

        Args:
            articles: Articles as for split.

        Returns:
            DataFrame with the precision, recall, f1-score, and support (number of
            rows) of each label, for the trained classifier, the open model alone,
            and the commonest label of the first part given to every row. The recall
            of "weighted avg" is the share of labels that agree. The open model gets
            the label of its score's sign, or neutral below a size that is chosen on
            the second part.
        """
        parts = self.split(articles)
        seen, checked, unseen = (part[C.SENTIMENT].to_numpy(str) for part in parts)
        chances, features = zip(
            *(self.model.read_articles(part, self.names) for part in parts), strict=True
        )
        fits = [
            make_pipeline(
                StandardScaler(),
                # Each label counts the same, however common it is
                LogisticRegression(C=strength, class_weight="balanced", max_iter=1000),
            ).fit(features[0], seen)
            for strength in STRENGTHS
        ]
        # The size of a score counts too, so compare the chances and not the labels
        classifier = min(
            fits,
            key=lambda fit: log_loss(
                checked,
                fit.predict_proba(features[1]),
                labels=fit.classes_,
                sample_weight=compute_sample_weight("balanced", checked),
            ),
        )
        self.classifier = classifier
        self.last_day = parts[1][C.TIME].max().normalize()
        self.revision = self._get_revision(classifier)

        scores = [good - bad for good, bad in (part.T for part in chances)]
        # The open model gets the limit that suits these labels best
        limits = np.quantile(np.abs(scores[1]), np.linspace(0, 0.95, 20))
        limit = max(
            limits, key=lambda size: self._agree(checked, self._label(scores[1], size))
        )
        names, counts = np.unique(seen, return_counts=True)
        guesses = {
            "trained": classifier.predict(features[2]),
            "open model": self._label(scores[2], limit),
            "commonest label": np.full(len(unseen), names[counts.argmax()]),
        }
        reports = {
            name: classification_report(
                unseen, guess, labels=list(TONES), output_dict=True, zero_division=0
            )
            for name, guess in guesses.items()
        }
        return pd.concat(
            {
                name: pd.DataFrame(report).T.drop(index="accuracy")
                for name, report in reports.items()
            }
        )

    def _agree(self, labels: np.ndarray, guesses: np.ndarray) -> float:
        """Average the F1 score of the labels, so that a rare one counts as much."""
        return float(f1_score(labels, guesses, average="macro", zero_division=0))

    def _label(self, scores: np.ndarray, limit: float) -> np.ndarray:
        """Turn scores into labels, with neutral up to a size."""
        sides = [scores > limit, scores < -limit]
        return np.select(sides, ["positive", "negative"], "neutral")

    def _get_revision(self, classifier: Pipeline) -> str:
        """Name the fitted numbers together with the weights below them."""
        scaler, fit = (step for _, step in classifier.steps)
        numbers = (scaler.mean_, scaler.scale_, fit.coef_, fit.intercept_)
        digest = sha256(b"".join(part.tobytes() for part in numbers)).hexdigest()
        return f"{self.model.revision[:12]}+{digest[:12]}"

    def score_articles(self, articles: pd.DataFrame) -> pd.DataFrame:
        """Score each article for its company, by the same columns as in training.

        Args:
            articles: Articles with [SYMBOL, TITLE] columns, and SUMMARY or CONTENT
                if the articles to train on had it.

        Returns:
            The articles with a SCORE column from -1 to 1, for
            Analyst.get_score_table: the chance of the label positive minus that of
            negative.

        Raises:
            ValueError: If there is no trained classifier.
        """
        if self.classifier is None:
            raise ValueError("Train the classifier before it scores news.")
        _, features = self.model.read_articles(articles, self.names)
        tones = [TONES[label] for label in self.classifier.classes_]
        scores = self.classifier.predict_proba(features) @ tones
        return articles.assign(**{C.SCORE: scores})

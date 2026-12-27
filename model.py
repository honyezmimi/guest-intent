"""A prediction is a score. Routing is a separate product decision."""
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

TEAMS = dict(availability="Sales", complaint="Guest care", maintenance="Operations",
             refund="Finance", reschedule="Reservations")
MIN_SCORE = 0.55
MIN_GAP = 0.20


def examples(filename):
    for line in Path(__file__).with_name(filename).read_text(encoding="utf8").splitlines():
        label, texts = line.split("\t")
        for text in texts.split("|"):
            yield text, label


def train(extra=()):
    rows = list(examples("examples.tsv")) + list(extra)
    texts, labels = zip(*rows)
    # Character fragments capture shared spellings across short, informal messages.
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
        LogisticRegression(C=12, max_iter=500),
    ).fit(texts, labels)


def decide(scores):
    ranked = sorted(scores, key=scores.get, reverse=True)
    first, second = ranked[:2]
    reasons = []
    if scores[first] < MIN_SCORE:
        reasons.append("Low model score")
    if scores[first] - scores[second] < MIN_GAP:
        reasons.append("Close alternatives")
    if first in {"refund", "complaint"}:
        reasons.append("Staff sign-off required")
    return dict(intent=first, team=TEAMS[first], review=bool(reasons),
                reasons=reasons, scores=scores)


def predict(model, text):
    values = model.predict_proba([text])[0]
    return decide(dict(zip(model.classes_.tolist(), values.tolist())))

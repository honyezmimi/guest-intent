"""Export a frozen classifier for the static, no-server portfolio demo."""
import json
from pathlib import Path
from model import TEAMS, MIN_SCORE, MIN_GAP, examples, train


def export():
    vectorizer, classifier = train()
    data = dict(teams=TEAMS, minimum=MIN_SCORE, gap=MIN_GAP,
                labels=classifier.classes_.tolist(), intercept=classifier.intercept_.tolist(),
                features=vectorizer.get_feature_names_out().tolist(),
                idf=vectorizer.idf_.tolist(), weights=classifier.coef_.tolist(),
                tests=list(examples("holdout.tsv")))
    output = Path(__file__).with_name("docs") / "model.js"
    output.write_text("const model=" + json.dumps(data, separators=(",", ":")) + ";\n",
                      encoding="utf8")


if __name__ == "__main__":
    export()

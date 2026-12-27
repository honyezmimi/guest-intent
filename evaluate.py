"""Evaluate the reproducible base model separately from local feedback."""
import json
from sklearn.metrics import accuracy_score, f1_score
from model import examples, predict, train


def report(model):
    texts, truth = zip(*examples("holdout.tsv"))
    results = [predict(model, text) for text in texts]
    guesses = [r["intent"] for r in results]
    routed = [i for i, r in enumerate(results) if not r["review"]]
    return dict(total=len(truth), accuracy=round(accuracy_score(truth, guesses), 3),
                macro_f1=round(f1_score(truth, guesses, average="macro"), 3),
                routed=len(routed), reviewed=len(truth)-len(routed),
                routing_errors=sum(guesses[i] != truth[i] for i in routed),
                misses=[dict(message=t, expected=y, predicted=g)
                        for t, y, g in zip(texts, truth, guesses) if y != g])


if __name__ == "__main__":
    print(json.dumps(report(train()), indent=2))

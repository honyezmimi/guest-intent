# Guest Intent

**Who should handle this guest message?** A bilingual routing lab for English, Bahasa Melayu and mixed-language hospitality enquiries.

A guest writes *“Aircond bilik rosak”*. The classifier gives maintenance the highest score. A separate policy decides whether to suggest Operations automatically or ask a staff member to check. A refund always goes through review, even when the model is confident.

**Python · scikit-learn · FastAPI · SQLite** — Runs locally on CPU without an API key. All examples are fictional. No messages are sent or bookings changed.

## Try three decisions

| Paste into the demo | Top prediction | Model score | What happens |
|---|---|---:|---|
| Nak tukar tarikh booking | Reschedule | 84.5% | Suggest Reservations |
| Aircond bilik rosak | Maintenance | 66.8% | Suggest Operations |
| Where is my refund? | Refund | 87.2% | Ask Finance to check |

Try **My key snapped** next. The base model gets it wrong and requests review. This is why we measure the routing decision separately from the prediction.

## Run locally

Use Python 3.12 and Git. In a terminal, run

~~~sh
git clone https://github.com/honyezmimi/guest-intent.git
cd guest-intent
python -m venv .venv
~~~

Activate with `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` on macOS and Linux. Then run

~~~sh
python -m pip install -r requirements.txt
python -m uvicorn app:app
~~~

Open the [routing lab](http://127.0.0.1:8000) or [interactive API](http://127.0.0.1:8000/docs). Keep the default local address and one worker.

## How a message moves through the system

~~~mermaid
flowchart TD
  A[Guest message] --> B[Character TF-IDF]
  B --> C[Logistic regression]
  C --> D{Routing rules}
  D -->|Pass| E[Suggest department]
  D -->|Uncertain or sensitive| F[Request staff review]
  E --> G[Optional staff correction]
  F --> G
  G --> H[(Local SQLite)]
  H --> I[Manual retraining]
  I --> J[Compare test results]
~~~

1. **Represent text.** [model.py](model.py) splits words into overlapping fragments of 3–5 characters. Shared fragments help with informal spelling. TF-IDF gives less weight to fragments common across messages.
2. **Rank five intents.** Logistic regression learns weights from [90 hand-written training examples](examples.tsv). It fits quickly on a laptop and provides a reproducible baseline. Availability goes to Sales and complaints go to Guest care.
3. **Decide when to defer.** Request review if the top score is below 55%, its lead is below 20 percentage points, or the top class is refund or complaint. These are illustrative thresholds. Scores are uncalibrated and a misclassified sensitive request can still slip through.
4. **Learn from corrections.** Select the intended label, save it and click **Retrain locally**. [app.py](app.py) combines the original training rows with saved examples and replaces the in-memory model. Restarting restores the base model. Saved labels remain in `reviews.sqlite` for the next retrain.

## Evaluation

~~~sh
python evaluate.py
python -m unittest -v
~~~

| Base model on [30 held-out examples](holdout.tsv) | Result |
|---|---:|
| Correct top prediction | 26/30 |
| Accuracy | 86.7% |
| Macro F1, equal weight per intent | 0.873 |
| Eligible for automatic routing | 14/30 |
| Sent for review | 16/30 |
| Incorrect automatic routes | 0/14 |

All four errors were flagged for review in this small test. The model confused an extension request in Malay with a refund and predicted rescheduling for three messages about availability, a broken key and unanswered calls. [evaluate.py](evaluate.py) prints every miss.

The test set contains six synthetic messages per class. Similar vocabulary across splits may inflate results. Zero errors on 14 routes gives little evidence about real traffic. Exact test texts are blocked from feedback, but repeated tuning on these examples will bias the results. Collect a separate, consented test set before making performance claims.

## First coding exercise

Open [model.py](model.py) and find `MIN_SCORE`. Before editing it, predict what happens to *Aircond bilik rosak* if you raise the threshold from 0.55 to 0.70. Run `python evaluate.py` again. Which changed, prediction accuracy or the number of messages going to staff? Restore 0.55 before running the original tests.

## API and storage

| Endpoint | Purpose |
|---|---|
| POST /predict | Submit `{"text":"Ada bilik kosong?"}` to see scores, team and review reasons |
| POST /review | Save `{"text":"The handle snapped","label":"maintenance"}` |
| POST /retrain | Fit with local reviews and return updated evaluation metrics |
| GET /baseline | Inspect the original evaluation and failure cases |

Only saved reviews persist. Repeated reviews of the same case-insensitive text replace the previous feedback. SQLite avoids separate database setup. The small [web interface](index.html) uses browser JavaScript and the same API as the tests.

**Local learning project.** Use fictional data only. The app has no authentication, multi-user isolation or deployment safeguards. It assumes a single intent and always ranks the five known labels. Before any live pilot, add an unknown category, evaluate mixed intents, restrict retraining access and require independent validation before promoting a model.

Built with AI-assisted development for hands-on practice in model evaluation and product design.

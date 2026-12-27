# Guest Intent

**Who should handle this request?** Guest Intent reads an English message, recommends the right team and flags cases that need a person to check them. The same workflow can help teams manage requests in **hotels, serviced apartments, office buildings and airport terminals**.

[Try the interactive demo](https://honyezmimi.github.io/guest-intent/) · [See the model results](#evaluation)

## From a guest message to the right team

A guest writes *“The air conditioner is broken.”* Guest Intent identifies a maintenance issue and suggests Operations. A staff member handles the repair and replies to the guest.

```mermaid
flowchart TD
    A[Guest sends a message] --> B[Guest Intent AI]
    B -->|Maintenance| C[Operations]
    B -->|Refund| D[Finance]
    B -->|Change of dates| E[Reservations]
    B -->|Availability| F[Sales]
    B -->|Complaint| G[Guest Care]
```

The diagram shows **team recommendations**. The demo simulates routing. It does not forward messages, create tickets or reply to guests. Refund and complaint predictions always require staff review.

## Beyond hotels

A guest, tenant or terminal employee might all report a broken air conditioner. The team responsible depends on where the problem occurs.

| Setting | Example request | Suggested team |
|---|---|---|
| Serviced apartment | “The washing machine in Unit 12 is leaking.” | Property maintenance |
| Office building | “The meeting room on Level 4 is too warm.” | Facilities management |
| Airport terminal | “The tap near Gate B12 keeps dripping.” | Terminal maintenance |
| University residence | “My room key no longer works.” | Residence services |
| Shopping centre | “The food court bins are full.” | Cleaning services |

**Current scope.** The model was trained and tested on fictional hotel enquiries. To adapt it to another setting, define the local teams, label representative requests, retrain the model and test the routing rules with staff. The airport example covers routine building upkeep only. Emergency and safety-critical reports require established reporting procedures.

**Python · scikit-learn · FastAPI · SQLite** — Runs locally on CPU without an API key. All examples are fictional. No messages are sent or bookings changed.

## Try three decisions

| Paste into the demo | Top prediction | Model score | What happens |
|---|---|---:|---|
| Move my booking | Reschedule | 90.0% | Suggest Reservations |
| The air conditioner is broken | Maintenance | 92.8% | Suggest Operations |
| Where is my refund? | Refund | 89.3% | Ask Finance to check |

Try **My key snapped** next. The model guesses maintenance correctly but scores it at just 39.6%, so a person checks it. This is why we measure the routing decision separately from the prediction.

## Try the browser demo

Open the [interactive routing lab](https://honyezmimi.github.io/guest-intent/) or open `docs/index.html` directly after downloading the repository. No server, API key or installation is needed for this demo.

Try *Can we stay this Saturday?* The model reads it as a change to an existing stay. Our fictional guest wanted to know whether there was space. Raise the minimum score from 55% to 75% and watch the same message go to review.

| Policy on 40 fictional messages | Auto-routed | Staff reviews | Wrong automatic routes |
|---|---:|---:|---:|
| 55% minimum | 14 | 26 | 1 |
| 75% minimum | 9 | 31 | 0 |

The stricter setting caught one mistake at the cost of five additional reviews. These figures describe this sample only. A real team would need to compare the cost of review against the impact of sending a guest to the wrong department.

## Run the full app locally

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
2. **Rank five intents.** Logistic regression learns weights from [100 synthetic training examples](examples.tsv). It fits quickly on a laptop and provides a reproducible baseline. Availability goes to Sales and complaints go to Guest care.
3. **Decide when to defer.** Request review if the top score is below 55%, its lead is below 20 percentage points, or the top class is refund or complaint. These are illustrative thresholds. Scores are uncalibrated and a misclassified sensitive request can still slip through.
4. **Learn from corrections.** Select the intended label, save it and click **Retrain locally**. [app.py](app.py) combines the original training rows with saved examples and replaces the in-memory model. Restarting restores the base model. Saved labels remain in `reviews.sqlite` for the next retrain.

## Evaluation

~~~sh
python evaluate.py
python -m unittest test_app
~~~

| Base model on [40 held-out examples](holdout.tsv) | Result |
|---|---:|
| Correct top prediction | 38/40 |
| Accuracy | 95.0% |
| Macro F1, equal weight per intent | 0.950 |
| Eligible for automatic routing | 14/40 |
| Sent for review | 26/40 |
| Incorrect automatic routes | 1/14 |

One mistake passed the default routing rule. The other, *please send a plumber*, was classified as refund and held for review. [evaluate.py](evaluate.py) prints both failures.

The test set contains eight synthetic English messages per class. Similar vocabulary across splits may inflate results. The model assumes one intent per message and has no reliable language detector. It has never been validated on real guest traffic. Exact test texts are blocked from feedback, but repeated tuning on these examples will bias the results.

## First coding exercise

Find `MIN_SCORE` in [model.py](model.py). Predict what happens if you change it from 0.55 to 0.75. Run `python evaluate.py` again. Did the number of correct predictions change or just the number of staff reviews? Restore 0.55 afterwards.

## Reproduce the browser version

The static demo keeps messages on the device and uses a frozen model. [export_demo.py](export_demo.py) exports the learned weights and vocabulary. [predict.js](docs/predict.js) reproduces the Python feature calculation and scoring. Install Node.js alongside Python to run the parity test. No npm packages are needed.

~~~sh
python export_demo.py
python -m unittest -v
~~~

The parity test checks all five scores and the review decision on 125 inputs. To run only the Python app tests, use `python -m unittest test_app`.

## API and storage

| Endpoint | Purpose |
|---|---|
| POST /predict | Submit `{"text":"Any rooms available?"}` to see scores, team and review reasons |
| POST /review | Save `{"text":"The handle snapped","label":"maintenance"}` |
| POST /retrain | Fit with local reviews and return updated evaluation metrics |
| GET /baseline | Inspect the original evaluation and failure cases |

Only saved reviews persist. Repeated reviews of the same case-insensitive text replace the previous feedback. SQLite avoids separate database setup. The small [web interface](index.html) uses browser JavaScript and the same API as the tests.

**Local learning project.** Use fictional data only. The app has no authentication, multi-user isolation or deployment safeguards. It assumes a single intent and always ranks the five known labels. Before any live pilot, add an unknown category, evaluate mixed intents, restrict retraining access and require independent validation before promoting a model.

Built with AI-assisted development for hands-on practice in model evaluation and product design.

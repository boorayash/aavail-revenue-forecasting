# AAVAIL | 30-day revenue forecasts

Estimate the next 30 calendar days of revenue for the ten largest markets or the entire business. This AI-assisted educational implementation uses [AAVAIL training invoices](https://github.com/aavail/ai-workflow-capstone/tree/master/cs-train). The included daily totals contain no customer identifiers.

## Run locally

Use Python 3.12 from the project root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash run_tests.sh
python forecast.py
gunicorn -b 127.0.0.1:8080 --timeout 180 app:app
```

Alternatively run these commands with Docker. Building trains on the included aggregate and runs the test suite.

```sh
docker build -t aavail .
docker run --rm -p 127.0.0.1:8080:8080 aavail
```

## Review the API

```sh
curl localhost:8080/health
curl -H 'Content-Type: application/json' -d '{"country":"United Kingdom","date":"2019-08-01"}' localhost:8080/predict
curl -H 'Content-Type: application/json' -d '{"country":"all","date":"2019-08-01"}' localhost:8080/predict
curl localhost:8080/logs
curl localhost:8080/monitor
curl -X POST localhost:8080/train
```

Only the day immediately following observed history is supported. Use the ISO date and markets from GET /health. Invalid requests return 400. POST /train rebuilds from revenue.csv by default. Set DATA_DIR to a local invoice directory for retraining on new monthly files. Use one worker, keep this unauthenticated service local and persist state/ for durable logs. The monitor summarizes latency and errors over the last 100 requests and reports historical MAE. Live accuracy requires realized future revenue.

## Data and findings

To reproduce from JSON, run `python fetch.py` with curl installed, then `python forecast.py data`. The fetcher checks each file against the GitHub blob ID. Output goes to state/. The reports directory preserves the original evaluation. Tests use synthetic histories and temporary directories.

The 21 monthly files cover 28 November 2017 through 31 July 2019. Sum price or total_price once per row. UK revenue rounds to 3,521,514 out of 3,914,197 globally. The global series includes smaller markets. Treating unrecorded days as zero may understate demand during outages. Market ranking uses full history for reporting, so individual market results are conditional on that selection.

![Daily revenue](reports/daily.png)

Daily spikes make individual days a poor planning target. Rolling sums over 7, 30, 60 and 90 prior days capture recent demand. The change between adjacent months and a yearly sine/cosine pair encode trend and seasonality. Each label sums the next 30 days including its start date.

## Model selection

Compare Ridge and random forest by validation mean absolute error, then refit and score the winner against repeating the last 30 days. Validation and test each contain 30 consecutive forecast origins, with 29 origins purged before each split so training labels never cross the boundary. Overlapping forecasts within a split are correlated. Refit on all available labels for serving.

![Test MAE by market](reports/comparison.png)

Global Ridge won validation (21,614 versus 28,647 for persistence), but test MAE rose to 45,227 versus 23,153 for persistence. The API demonstrates the validation-selected model. Keep the simpler baseline for operational planning until more rolling evaluations justify switching. See [full results](reports/metrics.json).

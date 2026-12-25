from forecast import train, predict
from flask import Flask, request
from pathlib import Path
from datetime import datetime, timezone, date
import json, joblib, time, os


def create_app(root="state", folder=None):
    app = Flask(__name__)
    path = Path(root)
    log = path / "requests.jsonl"

    def load():
        return joblib.load(path / "model.joblib")

    @app.get("/health")
    def health():
        b = load()
        return dict(source=b["source"], date=b["date"], countries=list(b["models"]))

    @app.post("/train")
    def retrain():
        train(folder, path)
        return health()

    @app.post("/predict")
    def forecast():
        start = time.perf_counter()
        data = request.get_json(silent=True)
        result = {}
        try:
            if not isinstance(data, dict) or not all(
                isinstance(data.get(k), str) for k in ("country", "date")
            ):
                raise ValueError("Provide country and date")
            dt = date.fromisoformat(data["date"])
            if dt.isoformat() != data["date"]:
                raise ValueError("Use YYYY-MM-DD")
            b = load()
            result = dict(
                revenue=predict(b, data["country"], data["date"]),
                days=30,
                source=b["source"],
                date=data["date"],
                country=data["country"],
            )
            status = 200
        except ValueError as e:
            result = dict(error=str(e))
            status = 400
        with log.open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        runtime_ms=1000 * (time.perf_counter() - start),
                        status=status,
                        **result
                    )
                )
                + "\n"
            )
        return result, status

    @app.get("/logs")
    def logs():
        return (
            [json.loads(x) for x in log.read_text().splitlines()[-100:]]
            if log.exists()
            else []
        )

    @app.get("/monitor")
    def monitor():
        rows = logs()
        return dict(
            requests=len(rows),
            errors=sum(r["status"] != 200 for r in rows),
            mean_ms=sum(r["runtime_ms"] for r in rows) / max(len(rows), 1),
            backtest=load()["metrics"],
        )

    return app


app = create_app(folder=os.getenv("DATA_DIR", "revenue.csv"))

from pathlib import Path
import json, os
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def ingest(folder):
    frames = []
    for file in sorted(Path(folder).glob("*.json")):
        x = pd.DataFrame(json.loads(file.read_text()))
        x.columns = x.columns.str.lower()
        x = x.rename(columns={"total_price": "price"})
        x["date"] = pd.to_datetime(x[["year", "month", "day"]])
        x["country"] = x.country.str.strip()
        x["price"] = pd.to_numeric(x.price)
        if (
            x.country.fillna("").eq("").any()
            or not np.isfinite(x.price).all()
            or x.date.isna().any()
        ):
            raise ValueError(str(file))
        frames.append(x[["date", "country", "price"]])
    if not frames:
        raise ValueError("No invoice JSON files")
    d = pd.concat(frames)
    daily = (
        d.groupby(["date", "country"])
        .price.sum()
        .unstack(fill_value=0)
        .asfreq("D", fill_value=0)
    )
    daily = (
        daily[daily.sum().nlargest(10).index]
        .copy()
        .assign(all=d.groupby("date").price.sum().reindex(daily.index, fill_value=0))
    )
    return daily


def demo():
    rng = np.random.default_rng(42)
    t = np.arange(520)
    d = pd.DataFrame(
        {
            c: b
            * (
                1
                + t / 1500
                + 0.2 * np.sin(t * 2 * np.pi / 365)
                + 0.1 * np.cos(t * 2 * np.pi / 7)
                + rng.normal(0, 0.08, len(t))
            )
            for c, b in [("United Kingdom", 900), ("France", 400)]
        },
        index=pd.date_range("2023-01-01", periods=len(t)),
    )
    d["all"] = d.sum(axis=1)
    return d


def features(s):
    past = s.shift(1)
    x = pd.DataFrame({str(k): past.rolling(k).sum() for k in [7, 30, 60, 90]})
    x["trend"] = past.rolling(30).sum() - past.shift(30).rolling(30).sum()
    x["season"] = np.sin(2 * np.pi * x.index.dayofyear / 365.25)
    x["cos"] = np.cos(2 * np.pi * x.index.dayofyear / 365.25)
    return x


def predict(bundle, country, date):
    key = next(
        (k for k in bundle["models"] if k.casefold() == country.strip().casefold()),
        None,
    )
    if key is None:
        raise ValueError("Unknown market")
    x, model = bundle["models"][key]
    if date not in x.index:
        raise ValueError("Date outside forecast window")
    return float(model.predict(x.loc[[date]])[0])


def train(folder, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    d = (
        demo()
        if folder is None
        else (
            pd.read_csv(folder, index_col=0, parse_dates=True)
            if Path(folder).is_file()
            else ingest(folder)
        )
    )
    label = "Synthetic demo" if folder is None else "Invoice data"
    start = d.index[-1] + pd.Timedelta(days=1)
    bundle = dict(source=label, date=str(start.date()), models={}, metrics={})
    for c, s in d.items():
        s = s.reindex(s.index.union([start]))
        x = features(s).dropna()
        y = s.rolling(30).sum().shift(-29).reindex(x.index).dropna()
        if len(y) < 150:
            raise ValueError("Need at least 269 daily records")
        # Purge overlapping 30-day labels at both evaluation boundaries.
        a, b = y.index[:-119], y.index[-90:-60]
        test = y.index[-30:]
        candidates = {
            "Ridge": Ridge(alpha=10),
            "Forest": RandomForestRegressor(
                n_estimators=50, min_samples_leaf=4, random_state=42
            ),
        }

        def evaluate(fit, check):
            scores = {
                "Prior 30 days": float(
                    mean_absolute_error(y.loc[check], x.loc[check, "30"])
                )
            }
            for name, m in candidates.items():
                m.fit(x.loc[fit], y.loc[fit])
                scores[name] = float(
                    mean_absolute_error(y.loc[check], m.predict(x.loc[check]))
                )
            return scores

        val = evaluate(a, b)
        winner = min(candidates, key=val.get)
        scores = evaluate(y.index[:-59], test)
        bundle["metrics"][c] = dict(selected=winner, validation=val, test=scores)
        model = candidates[winner].fit(x.loc[y.index], y)
        bundle["models"][c] = (x.loc[start:], model)
    for name, frame, title, unit in [
        ("daily", d[["all"]], "Daily revenue across markets", "Revenue"),
        (
            "comparison",
            pd.DataFrame({k: v["test"] for k, v in bundle["metrics"].items()}).T,
            "30-day forecast errors on held-out dates",
            "Mean absolute error",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        frame.plot(
            ax=ax,
            kind="bar" if name == "comparison" else "line",
            color=["#16647a", "#e59938", "#51885e"],
            rot=30,
        )
        ax.set(
            title=label + " | " + title,
            ylabel=unit,
            xlabel="Market" if name == "comparison" else "Date",
        )
        fig.savefig(root / (name + ".png"))
        plt.close(fig)
    (root / "metrics.json").write_text(json.dumps(bundle["metrics"], indent=2))
    joblib.dump(bundle, root / "temp.joblib")
    os.replace(root / "temp.joblib", root / "model.joblib")
    return bundle


if __name__ == "__main__":
    import sys

    print(train(sys.argv[1] if len(sys.argv) > 1 else "revenue.csv", "state")["date"])

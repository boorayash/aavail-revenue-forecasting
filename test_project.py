import pytest, json
from app import create_app
from forecast import train, features, demo, ingest, predict


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("isolated")
    return root, train(None, root)


@pytest.fixture
def client(trained, tmp_path):
    import shutil

    shutil.copy(trained[0] / "model.joblib", tmp_path)
    return create_app(tmp_path).test_client()


def test_no_leakage():
    s = demo()["all"]
    x = features(s)
    s.iloc[-1] += 1000
    assert features(s).equals(x)


def test_ingest(tmp_path):
    (tmp_path / "a.json").write_text(
        json.dumps(
            [
                dict(year="2020", month="01", day=d, country="France", total_price=3)
                for d in [1, 1, 3]
            ]
        )
    )
    assert ingest(tmp_path)["all"].tolist() == [6, 0, 3]


def test_model(trained):
    b = trained[1]
    assert predict(b, "all", b["date"]) > 0
    assert len(b["metrics"]["all"]["test"]) == 3


@pytest.mark.parametrize("market", ["United Kingdom", "all"])
def test_api(client, market):
    dt = client.get("/health").json["date"]
    assert (
        client.post("/predict", json=dict(country=market, date=dt)).json["days"] == 30
    )


@pytest.mark.parametrize(
    "body",
    [
        {},
        [],
        dict(country="all", date="bad"),
        dict(country="XX", date="2024-06-04"),
        dict(country="all", date="2020-01-01"),
    ],
)
def test_invalid(client, body):
    assert client.post("/predict", json=body).status_code == 400


def test_logs(client):
    assert client.get("/logs").json == []
    client.post("/predict", json={})
    row = client.get("/logs").json[0]
    assert row["status"] == 400 and row["timestamp"] and row["runtime_ms"] >= 0
    assert client.get("/monitor").json["errors"] == 1


def test_train(client):
    assert client.post("/train").status_code == 200

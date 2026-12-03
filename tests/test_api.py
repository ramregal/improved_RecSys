from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_and_strategies() -> None:
    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json() == {"status": "ok"}

    strat_res = client.get("/strategies")
    assert strat_res.status_code == 200
    strategies = strat_res.json()
    for name in ["popular", "co_board", "content", "collaborative", "gen_sid"]:
        assert name in strategies


def test_pins_catalog_contains_semantic_ids() -> None:
    res = client.get("/pins")
    assert res.status_code == 200
    pins = res.json()
    assert len(pins) >= 10
    for pin in pins:
        assert "semantic_id" in pin
        assert isinstance(pin["semantic_id"], list)
        assert len(pin["semantic_id"]) == 3


from app.data import PINS


def test_all_strategies_return_valid_recommendations() -> None:
    sample_ids = [p["id"] for p in PINS[:2]]
    for strategy in ["popular", "co_board", "content", "collaborative", "gen_sid"]:
        res = client.post(
            "/recommend",
            json={
                "user_id": "u_1",
                "saved_pin_ids": sample_ids,
                "strategy": strategy,
                "top_k": 4,
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["strategy"] == strategy
        assert len(data["recommendations"]) <= 4
        rec_ids = [item["id"] for item in data["recommendations"]]
        for sid in sample_ids:
            assert sid not in rec_ids

def test_cold_start_and_category_filter() -> None:
    cold_res = client.post(
        "/recommend",
        json={
            "saved_pin_ids": [],
            "strategy": "gen_sid",
            "top_k": 3,
        },
    )
    assert cold_res.status_code == 200
    assert len(cold_res.json()["recommendations"]) == 3

    cat_res = client.post(
        "/recommend",
        json={
            "saved_pin_ids": [201],
            "category": "food",
            "strategy": "content",
            "top_k": 3,
        },
    )
    assert cat_res.status_code == 200
    for rec in cat_res.json()["recommendations"]:
        assert rec["category"] == "food"


def test_offline_metrics_and_validation_errors() -> None:
    metrics_res = client.get("/metrics/offline?k=3")
    assert metrics_res.status_code == 200
    body = metrics_res.json()
    assert body["k"] == 3
    assert len(body["results"]) == 5

    bad_k = client.post("/recommend", json={"top_k": 0})
    assert bad_k.status_code == 422

    bad_cat = client.post("/recommend", json={"category": "nonexistent_category"})
    assert bad_cat.status_code == 400
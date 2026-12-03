from fastapi import FastAPI, HTTPException, Query

from app.data import PINS
from app.metrics import evaluate_all_strategies
from app.models import engine
from app.schemas import (
    OfflineEvalResponse,
    RecommendRequest,
    RecommendResponse,
    StrategyName,
)

app = FastAPI(
    title="Pinterest Generative & Classic RecSys API",
    version="2.0.0",
    description=(
        "Recommendation service for a Pinterest‑like platform:"
        "heuristics (popular, co_board), classical approaches (content, collaborative)"
        "and generative retrieval based on Semantic IDs (gen_sid)."
    ),
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/strategies")
def get_strategies() -> list[str]:
    return [s.value for s in StrategyName]


@app.get("/pins")
def list_pins(category: str | None = None) -> list[dict]:
    result = []
    for pin in PINS:
        if category and pin["category"].lower() != category.lower():
            continue
        result.append({**pin, "semantic_id": list(engine.item_sids[pin["id"]])})
    return result


@app.post("/recommend", response_model=RecommendResponse)
def recommend_pins(payload: RecommendRequest) -> RecommendResponse:
    if payload.category is not None:
        known_categories = {p["category"].lower() for p in PINS}
        if payload.category.lower() not in known_categories:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown category '{payload.category}'. Available: {sorted(known_categories)}",
            )

    context_ids, pred_sids, recs = engine.recommend(
        user_id=payload.user_id,
        saved_pin_ids=payload.saved_pin_ids,
        category=payload.category,
        strategy=payload.strategy,
        top_k=payload.top_k,
    )

    return RecommendResponse(
        strategy=payload.strategy,
        context_pin_ids=context_ids,
        predicted_next_sids=pred_sids,
        recommendations=recs,
    )


@app.get("/metrics/offline", response_model=OfflineEvalResponse)
def offline_metrics(k: int = Query(default=3, ge=1, le=10)) -> OfflineEvalResponse:
    return evaluate_all_strategies(engine=engine, k=k)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
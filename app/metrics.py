import math
from app.models import PinterestRecSysEngine
from app.schemas import OfflineEvalResponse, StrategyMetrics, StrategyName


def evaluate_all_strategies(engine: PinterestRecSysEngine, k: int = 3) -> OfflineEvalResponse:

    valid_sequences = [seq for seq in engine.all_board_sequences if len(seq) >= 2]
    total_catalog = len(engine.pins)
    results: list[StrategyMetrics] = []

    for strategy in StrategyName:
        hits = 0
        ndcg_sum = 0.0
        unique_recommended: set[int] = set()

        for seq in valid_sequences:
            history = seq[:-1]
            target_id = seq[-1]

            _, _, recs = engine.recommend(
                user_id=None,
                saved_pin_ids=history,
                category=None,
                strategy=strategy,
                top_k=k,
            )
            rec_ids = [r.id for r in recs]
            unique_recommended.update(rec_ids)

            if target_id in rec_ids:
                hits += 1
                rank = rec_ids.index(target_id) + 1
                ndcg_sum += 1.0 / math.log2(rank + 1)

        n_eval = max(len(valid_sequences), 1)
        results.append(
            StrategyMetrics(
                strategy=strategy.value,
                recall_at_k=round(hits / n_eval, 4),
                ndcg_at_k=round(ndcg_sum / n_eval, 4),
                catalog_coverage=round(len(unique_recommended) / max(total_catalog, 1), 4),
            )
        )

    return OfflineEvalResponse(
        k=k,
        evaluated_boards=len(valid_sequences),
        results=results,
    )
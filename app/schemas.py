from enum import Enum
from pydantic import BaseModel, Field


class StrategyName(str, Enum):
    popular = "popular"              # Эвристика 1: популярные пины
    co_board = "co_board"            # Эвристика 2: часто сохраняют в одну доску
    content = "content"              # Классика 1: Content-based по тегам/палитре/категории
    collaborative = "collaborative"  # Классика 2: Item-based Collaborative Filtering
    gen_sid = "gen_sid"              # SOTA 2025-2026: Generative Retrieval на Semantic IDs


class RecommendRequest(BaseModel):
    user_id: str | None = Field(default=None, description="ID пользователя Pinterest")
    saved_pin_ids: list[int] = Field(
        default_factory=list,
        description="Упорядоченная история сохранённых/просмотренных пинов в текущей сессии",
    )
    category: str | None = Field(
        default=None,
        description="Фильтр по категории (interior, food, tattoos, fashion, photography)",
    )
    strategy: StrategyName = Field(
        default=StrategyName.gen_sid,
        description="Алгоритм рекомендаций",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Число рекомендаций")


class RecommendedPin(BaseModel):
    id: int
    title: str
    category: str
    palette: str
    tags: list[str]
    semantic_id: list[int]
    score: float
    reason: str


class RecommendResponse(BaseModel):
    strategy: StrategyName
    context_pin_ids: list[int]
    predicted_next_sids: list[list[int]] = Field(
        default_factory=list,
        description="Предсказанные целевые Semantic IDs (заполняется для стратегии gen_sid)",
    )
    recommendations: list[RecommendedPin]


class StrategyMetrics(BaseModel):
    strategy: str
    recall_at_k: float
    ndcg_at_k: float
    catalog_coverage: float


class OfflineEvalResponse(BaseModel):
    k: int
    evaluated_boards: int
    results: list[StrategyMetrics]
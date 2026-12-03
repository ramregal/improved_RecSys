from collections import Counter, defaultdict
from typing import Any
import numpy as np

from app.data import PINS, USER_BOARDS
from app.schemas import RecommendedPin, StrategyName


class ResidualQuantizerSID:
    """
    Building hierarchical Semantic IDs (RQ-codebook) for pins:
    1. Forms a joint representation of the pin (category + tags + palette + collaborative context of the boards).
    2. Trains L levels of codebooks (Residual K-Means) for step-by-step quantization of residuals.
    3. Assigns to each pin a discrete tuple of tokens SID = (c_1, c_2, ..., c_L).
    """

    def __init__(
        self,
        pins: list[dict[str, Any]],
        user_boards: dict[str, list[dict[str, Any]]],
        num_levels: int = 3,
        codebook_size: int = 6,
        n_iters: int = 15,
        seed: int = 42,
    ) -> None:
        self.pins = pins
        self.user_boards = user_boards
        self.num_levels = num_levels
        self.codebook_size = min(codebook_size, len(pins))
        self.n_iters = n_iters
        self.rng = np.random.default_rng(seed)

        self.vocab = self._build_vocab()
        self.tok_to_idx = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.item_embeddings = self._build_joint_embeddings()
        self.codebooks = self._fit_residual_codebooks(self.item_embeddings)
        self.item_sids: dict[int, tuple[int, ...]] = self._encode_all()

    def _build_vocab(self) -> list[str]:
        tokens: set[str] = set()
        for pin in self.pins:
            tokens.add(f"cat:{pin['category']}")
            tokens.add(f"pal:{pin['palette']}")
            for tag in pin["tags"]:
                tokens.add(f"tag:{tag}")
        for boards in self.user_boards.values():
            for board in boards:
                tokens.add(f"board:{board['board_id']}")
        return sorted(tokens)

    def _build_joint_embeddings(self) -> np.ndarray:
        pin_to_boards: dict[int, list[str]] = defaultdict(list)
        for boards in self.user_boards.values():
            for board in boards:
                for pid in board["pin_ids"]:
                    pin_to_boards[pid].append(board["board_id"])

        dim = len(self.vocab)
        mat = np.zeros((len(self.pins), dim), dtype=np.float32)
        for row, pin in enumerate(self.pins):
            mat[row, self.tok_to_idx[f"cat:{pin['category']}"]] = 1.6
            mat[row, self.tok_to_idx[f"pal:{pin['palette']}"]] = 1.1
            for tag in pin["tags"]:
                mat[row, self.tok_to_idx[f"tag:{tag}"]] = 1.0
            for b_id in pin_to_boards.get(pin["id"], []):
                mat[row, self.tok_to_idx[f"board:{b_id}"]] = 0.8

            norm = np.linalg.norm(mat[row])
            if norm > 0:
                mat[row] /= norm
        return mat

    def _fit_kmeans_level(self, residuals: np.ndarray) -> np.ndarray:
        n_samples, dim = residuals.shape
        init_idx = self.rng.choice(n_samples, size=self.codebook_size, replace=False)
        centroids = residuals[init_idx].copy()

        for _ in range(self.n_iters):
            # Расстояние от каждого остатка до центроидов кодовой книги
            dists = np.linalg.norm(residuals[:, None, :] - centroids[None, :, :], axis=2)
            assignments = np.argmin(dists, axis=1)

            new_centroids = centroids.copy()
            for c in range(self.codebook_size):
                mask = assignments == c
                if np.any(mask):
                    new_centroids[c] = residuals[mask].mean(axis=0)
            if np.allclose(new_centroids, centroids, atol=1e-5):
                break
            centroids = new_centroids
        return centroids

    def _fit_residual_codebooks(self, embeddings: np.ndarray) -> list[np.ndarray]:
        residual = embeddings.copy()
        codebooks: list[np.ndarray] = []
        for _ in range(self.num_levels):
            cb = self._fit_kmeans_level(residual)
            dists = np.linalg.norm(residual[:, None, :] - cb[None, :, :], axis=2)
            nearest = np.argmin(dists, axis=1)
            residual = residual - cb[nearest]
            codebooks.append(cb)
        return codebooks

    def _encode_all(self) -> dict[int, tuple[int, ...]]:
        sids: dict[int, tuple[int, ...]] = {}
        for idx, pin in enumerate(self.pins):
            residual = self.item_embeddings[idx].copy()
            codes: list[int] = []
            for cb in self.codebooks:
                dists = np.linalg.norm(cb - residual, axis=1)
                best_code = int(np.argmin(dists))
                codes.append(best_code)
                residual = residual - cb[best_code]
            sids[pin["id"]] = tuple(codes)
        return sids


class PinterestRecSysEngine:

    def __init__(
        self,
        pins: list[dict[str, Any]],
        user_boards: dict[str, list[dict[str, Any]]],
    ) -> None:
        self.pins = pins
        self.pins_by_id: dict[int, dict[str, Any]] = {p["id"]: p for p in pins}
        self.user_boards = user_boards
        self.max_saves = max((p["saves_count"] for p in pins), default=1)

        self.pin_to_boards: dict[int, set[str]] = defaultdict(set)
        self.all_board_sequences: list[list[int]] = []
        for boards in user_boards.values():
            for board in boards:
                seq = [pid for pid in board["pin_ids"] if pid in self.pins_by_id]
                if seq:
                    self.all_board_sequences.append(seq)
                for pid in seq:
                    self.pin_to_boards[pid].add(board["board_id"])


        self.rq_sid = ResidualQuantizerSID(pins=pins, user_boards=user_boards)
        self.item_sids = self.rq_sid.item_sids
        self.sid_transitions: dict[tuple[int, ...], Counter[tuple[int, ...]]] = defaultdict(Counter)
        self.prefix_transitions: dict[tuple[int, ...], Counter[tuple[int, ...]]] = defaultdict(Counter)
        self._fit_sid_sequence_model()

    def _fit_sid_sequence_model(self) -> None:
        for seq in self.all_board_sequences:
            for i in range(len(seq) - 1):
                cur_sid = self.item_sids[seq[i]]
                next_sid = self.item_sids[seq[i + 1]]
                self.sid_transitions[cur_sid][next_sid] += 1
                self.prefix_transitions[cur_sid[:2]][next_sid] += 1

    def resolve_user_sequence(self, user_id: str | None, saved_pin_ids: list[int]) -> list[int]:
        raw: list[int] = []
        if user_id and user_id in self.user_boards:
            for board in self.user_boards[user_id]:
                raw.extend(board["pin_ids"])
        raw.extend(saved_pin_ids)

        seen: set[int] = set()
        ordered: list[int] = []
        for pid in raw:
            if pid in self.pins_by_id and pid not in seen:
                seen.add(pid)
                ordered.append(pid)
        return ordered

    def _filter_candidates(self, category: str | None, exclude_ids: set[int]) -> list[dict[str, Any]]:
        res = []
        for pin in self.pins:
            if pin["id"] in exclude_ids:
                continue
            if category and pin["category"].lower() != category.lower():
                continue
            res.append(pin)
        return res

    def _prefix_match(self, sid_a: tuple[int, ...], sid_b: tuple[int, ...]) -> float:
        matched = 0
        for a, b in zip(sid_a, sid_b):
            if a == b:
                matched += 1
            else:
                break
        return matched / max(len(sid_a), 1)

    def _to_schema(self, pin: dict[str, Any], score: float, reason: str) -> RecommendedPin:
        return RecommendedPin(
            id=pin["id"],
            title=pin["title"],
            category=pin["category"],
            palette=pin["palette"],
            tags=pin["tags"],
            semantic_id=list(self.item_sids[pin["id"]]),
            score=round(float(score), 4),
            reason=reason,
        )

    def recommend(
        self,
        user_id: str | None = None,
        saved_pin_ids: list[int] | None = None,
        category: str | None = None,
        strategy: StrategyName = StrategyName.gen_sid,
        top_k: int = 5,
    ) -> tuple[list[int], list[list[int]], list[RecommendedPin]]:
        context_ids = self.resolve_user_sequence(user_id, saved_pin_ids or [])
        exclude_ids = set(context_ids)
        candidates = self._filter_candidates(category=category, exclude_ids=exclude_ids)


        if strategy == StrategyName.popular:
            ranked = sorted(candidates, key=lambda p: p["saves_count"], reverse=True)
            recs = [
                self._to_schema(
                    p,
                    score=p["saves_count"] / self.max_saves,
                    reason=f"Популярный пин ({p['saves_count']} сохранений)",
                )
                for p in ranked[:top_k]
            ]
            return context_ids, [], recs


        if strategy == StrategyName.co_board:
            co_counts: Counter[int] = Counter()
            for seq in self.all_board_sequences:
                seq_set = set(seq)
                if seq_set & exclude_ids:
                    for pid in seq:
                        if pid not in exclude_ids:
                            co_counts[pid] += 1

            scored: list[tuple[dict[str, Any], float, str]] = []
            for p in candidates:
                cnt = co_counts.get(p["id"], 0)
                if cnt > 0:
                    scored.append((p, float(cnt), f"Часто добавляют в ту же доску ({cnt} совп.)"))
            scored.sort(key=lambda x: (x[1], x[0]["saves_count"]), reverse=True)

            if len(scored) < top_k:
                used = {p["id"] for p, _, _ in scored}
                for p in sorted(candidates, key=lambda item: item["saves_count"], reverse=True):
                    if p["id"] not in used:
                        scored.append((p, p["saves_count"] / (2 * self.max_saves), "Fallback: популярный пин"))
                    if len(scored) >= top_k:
                        break

            return context_ids, [], [self._to_schema(p, s, r) for p, s, r in scored[:top_k]]


        if strategy == StrategyName.content:
            tag_profile: Counter[str] = Counter()
            cat_profile: Counter[str] = Counter()
            pal_profile: Counter[str] = Counter()

            for pid in context_ids:
                pin = self.pins_by_id[pid]
                cat_profile[pin["category"]] += 1
                pal_profile[pin["palette"]] += 1
                for tag in pin["tags"]:
                    tag_profile[tag] += 1

            scored = []
            for p in candidates:
                tag_score = sum(tag_profile.get(t, 0) for t in p["tags"])
                cat_score = 1.5 * cat_profile.get(p["category"], 0)
                pal_score = 1.0 * pal_profile.get(p["palette"], 0)
                total = float(tag_score + cat_score + pal_score)
                if total > 0:
                    scored.append((p, total, "Совпадение тегов, категории и палитры"))

            scored.sort(key=lambda x: (x[1], x[0]["saves_count"]), reverse=True)
            if not scored:
                scored = [
                    (p, p["saves_count"] / self.max_saves, "Холодный старт: популярный пин")
                    for p in sorted(candidates, key=lambda item: item["saves_count"], reverse=True)
                ]

            return context_ids, [], [self._to_schema(p, s, r) for p, s, r in scored[:top_k]]


        if strategy == StrategyName.collaborative:
            scored = []
            for cand in candidates:
                cand_boards = self.pin_to_boards.get(cand["id"], set())
                sim = 0.0
                for seed_id in context_ids:
                    seed_boards = self.pin_to_boards.get(seed_id, set())
                    union = cand_boards | seed_boards
                    if union:
                        sim += len(cand_boards & seed_boards) / len(union)
                if sim > 0:
                    scored.append((cand, sim, "Item-based CF: похожие доски пользователей"))

            scored.sort(key=lambda x: (x[1], x[0]["saves_count"]), reverse=True)
            if not scored:
                scored = [
                    (p, p["saves_count"] / self.max_saves, "Fallback: популярный пин")
                    for p in sorted(candidates, key=lambda item: item["saves_count"], reverse=True)
                ]

            return context_ids, [], [self._to_schema(p, s, r) for p, s, r in scored[:top_k]]


        context_sids = [self.item_sids[pid] for pid in context_ids]
        predicted_sid_scores: Counter[tuple[int, ...]] = Counter()

        for pos, sid in enumerate(context_sids):
            recency_weight = (pos + 1) / max(len(context_sids), 1)
            for nxt_sid, cnt in self.sid_transitions.get(sid, Counter()).items():
                predicted_sid_scores[nxt_sid] += 1.5 * recency_weight * float(cnt)
            for nxt_sid, cnt in self.prefix_transitions.get(sid[:2], Counter()).items():
                predicted_sid_scores[nxt_sid] += 0.7 * recency_weight * float(cnt)

        predicted_next_sids = [list(sid) for sid, _ in predicted_sid_scores.most_common(3)]

        scored_gen: list[tuple[dict[str, Any], float, str]] = []
        for cand in candidates:
            cand_sid = self.item_sids[cand["id"]]
            gen_transition_score = predicted_sid_scores.get(cand_sid, 0.0)
            hierarchical_prefix_score = max(
                (self._prefix_match(cand_sid, c_sid) for c_sid in context_sids),
                default=0.0,
            )
            pop_prior = cand["saves_count"] / self.max_saves
            total_score = (
                1.4 * gen_transition_score
                + 0.9 * hierarchical_prefix_score
                + 0.25 * pop_prior
            )

            if gen_transition_score > 0:
                reason = f"Gen-SID: сгенерирован переход в Semantic ID {list(cand_sid)}"
            elif hierarchical_prefix_score > 0:
                reason = f"Gen-SID: совпадение иерархического префикса SID {list(cand_sid)}"
            else:
                reason = f"Gen-SID (холодный старт): априорный скор для SID {list(cand_sid)}"

            scored_gen.append((cand, total_score, reason))

        scored_gen.sort(key=lambda x: x[1], reverse=True)
        recs = [self._to_schema(p, s, r) for p, s, r in scored_gen[:top_k]]
        return context_ids, predicted_next_sids, recs


engine = PinterestRecSysEngine(pins=PINS, user_boards=USER_BOARDS)
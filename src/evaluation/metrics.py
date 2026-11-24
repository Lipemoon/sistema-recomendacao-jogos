import math

def precision_at_k(
    recommended_items: list,
    relevant_items: set,
    k: int
) -> float:
    """Calcula a Precision@K."""

    if k <= 0:
        raise ValueError("k deve ser maior que zero.")

    top_k = recommended_items[:k]

    if not top_k:
        return 0.0

    hits = sum(
        item in relevant_items
        for item in top_k
    )

    return hits / len(top_k)


def recall_at_k(
    recommended_items: list,
    relevant_items: set,
    k: int
) -> float:
    """Calcula a Recall@K."""

    if k <= 0:
        raise ValueError("k deve ser maior que zero.")

    if not relevant_items:
        return 0.0

    top_k = recommended_items[:k]

    hits = sum(
        item in relevant_items
        for item in top_k
    )

    return hits / len(relevant_items)


def ndcg_at_k(
    recommended_items: list,
    relevant_items: set,
    k: int
) -> float:
    """Calcula a NDCG@K com relevância binária."""

    if k <= 0:
        raise ValueError("k deve ser maior que zero.")

    top_k = recommended_items[:k]

    dcg = sum(
        1 / math.log2(position + 2)
        for position, item in enumerate(top_k)
        if item in relevant_items
    )

    ideal_hits = min(len(relevant_items), k)

    if ideal_hits == 0:
        return 0.0

    idcg = sum(
        1 / math.log2(position + 2)
        for position in range(ideal_hits)
    )

    return dcg / idcg
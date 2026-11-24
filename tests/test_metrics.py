import pytest

from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k
)

def test_precision_at_k():
    recommendations = ["A", "B", "C"]
    relevant = {"A", "C"}

    result = precision_at_k(
        recommendations,
        relevant,
        2
    )

    assert result == 0.5

def test_recall_at_k():
    recommendations = ["A", "B", "C"]
    relevant = {"A", "C"}

    result = recall_at_k(
        recommendations,
        relevant,
        2
    )

    assert result == 0.5

def test_ndcg_at_k():
    recommendations = ["A", "B", "C"]
    relevant = {"A", "C"}

    result = ndcg_at_k(
        recommendations,
        relevant,
        3
    )

    assert 0 < result <= 1

def test_precision_rejects_zero():
    with pytest.raises(ValueError):
        precision_at_k(["A"], {"A"}, 0)
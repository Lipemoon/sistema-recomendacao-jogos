import pandas as pd

from src.models.collaborative import CollaborativeRecommender
from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k
)

def evaluate_collaborative(
    train: pd.DataFrame,
    test: pd.DataFrame,
    k: int = 10
):
    """
    Avalia o modelo colaborativo utilizando Precision@K,
    Recall@K e NDCG@K.
    """

    model = CollaborativeRecommender()

    print("Treinando modelo colaborativo...")
    model.fit(train)

    print("Calculando recomendações para os usuários...")

    results = []
    recommended_catalog = set()
    users_with_recommendations = 0
    total_recommendations = 0
    relevant_by_user = (
        test[test["recommend"].astype(str).str.lower() == "true"]
        .groupby("user_id")["item_id"]
        .apply(lambda items: set(items.astype(str)))
    )

    for user_id, relevant_items in relevant_by_user.items():

        user_id = str(user_id)

        if user_id not in model.user_item_matrix.index:
            continue

        recommendations = model.recommend(
            user_id=user_id,
            top_n=k
        )

        recommended_items = (
            recommendations["item_id"].astype(str).tolist()
        )
        recommended_catalog.update(recommended_items)

        if recommended_items:
            users_with_recommendations += 1

        total_recommendations += len(recommended_items)

        results.append({
            "user_id": user_id,
            "precision": precision_at_k(
                recommended_items,
                relevant_items,
                k
            ),
            "recall": recall_at_k(
                recommended_items,
                relevant_items,
                k
            ),
            "ndcg": ndcg_at_k(
                recommended_items,
                relevant_items,
                k
            )
        })

    results_df = pd.DataFrame(results)

    if results_df.empty:
        raise ValueError(
            "Nenhum usuário pôde ser avaliado."
        )

    metrics = {
    "precision@k": results_df["precision"].mean(),
    "recall@k": results_df["recall"].mean(),
    "ndcg@k": results_df["ndcg"].mean(),
    "users_evaluated": len(results_df),
    "users_with_recommendations": users_with_recommendations,
    "users_without_recommendations": (
        len(results_df) - users_with_recommendations
    ),
    "total_recommendations": total_recommendations,
    "unique_recommended_games": len(recommended_catalog),
    "catalog_coverage": (
        len(recommended_catalog) /
        len(model.item_similarity.columns)
    )
}

    return metrics, results_df

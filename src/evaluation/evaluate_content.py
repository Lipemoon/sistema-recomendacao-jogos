import pandas as pd

from src.models.content_based import ContentBasedRecommender
from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k
)

def evaluate_content_based(
    train: pd.DataFrame,
    test: pd.DataFrame,
    games: pd.DataFrame,
    k: int = 10
):
    if k <= 0:
        raise ValueError("k deve ser maior que zero.")

    model = ContentBasedRecommender()

    print("Treinando modelo baseado em conteúdo...")
    model.fit(games)

    print("Preparando histórico dos usuários...")

    train_data = train.copy()
    test_data = test.copy()

    train_data["user_id"] = train_data["user_id"].astype(str)
    train_data["item_id"] = train_data["item_id"].astype(str)

    test_data["user_id"] = test_data["user_id"].astype(str)
    test_data["item_id"] = test_data["item_id"].astype(str)

    train_positive = train_data[
        train_data["recommend"].astype(str).str.lower() == "true"
    ]

    test_positive = test_data[
        test_data["recommend"].astype(str).str.lower() == "true"
    ]

    history_by_user = (
        train_positive.groupby("user_id")["item_id"]
        .apply(list)
        .to_dict()
    )

    all_train_items_by_user = (
        train_data.groupby("user_id")["item_id"]
        .apply(set)
        .to_dict()
    )

    relevant_by_user = (
        test_positive.groupby("user_id")["item_id"]
        .apply(set)
        .to_dict()
    )

    catalog_ids = set(model.games["id"].astype(str))

    print("Calculando recomendações e métricas...")

    results = []
    recommended_catalog = set()

    users_without_history = 0
    users_without_relevant_games = 0
    users_with_recommendations = 0
    total_recommendations = 0
    relevant_games_without_metadata = 0

    for user_id, relevant_items in relevant_by_user.items():

        history = history_by_user.get(user_id, [])

        history = [
            item_id for item_id in history
            if item_id in catalog_ids
        ]

        if not history:
            users_without_history += 1
            continue

        relevant_items_in_catalog = relevant_items.intersection(catalog_ids)

        relevant_games_without_metadata += (
            len(relevant_items) - len(relevant_items_in_catalog)
        )

        if not relevant_items_in_catalog:
            users_without_relevant_games += 1
            continue

        excluded_items = all_train_items_by_user.get(user_id, set())

        recommendations = model.recommend_for_history(
            game_ids=history,
            top_n=k,
            exclude_ids=excluded_items
        )

        recommended_items = (
            recommendations["id"].astype(str).tolist()
        )

        recommended_catalog.update(recommended_items)

        if recommended_items:
            users_with_recommendations += 1

        total_recommendations += len(recommended_items)

        results.append({
            "user_id": user_id,
            "precision": precision_at_k(
                recommended_items,
                relevant_items_in_catalog,
                k
            ),
            "recall": recall_at_k(
                recommended_items,
                relevant_items_in_catalog,
                k
            ),
            "ndcg": ndcg_at_k(
                recommended_items,
                relevant_items_in_catalog,
                k
            )
        })

    results_df = pd.DataFrame(results)

    if results_df.empty:
        raise ValueError(
            "Nenhum usuário pôde ser avaliado pelo modelo baseado em conteúdo."
        )

    metrics = {
        "precision@k": results_df["precision"].mean(),
        "recall@k": results_df["recall"].mean(),
        "ndcg@k": results_df["ndcg"].mean(),

        "users_evaluated": len(results_df),
        "users_without_history": users_without_history,
        "users_without_relevant_games": users_without_relevant_games,

        "users_with_recommendations": users_with_recommendations,
        "users_without_recommendations": (
            len(results_df) - users_with_recommendations
        ),

        "total_recommendations": total_recommendations,
        "unique_recommended_games": len(recommended_catalog),

        "catalog_coverage": (
            len(recommended_catalog) / len(model.games)
        ),

        "catalog_size": len(model.games),
        "relevant_games_without_metadata": relevant_games_without_metadata
    }

    return metrics, results_df

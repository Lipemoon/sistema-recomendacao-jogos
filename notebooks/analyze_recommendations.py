import pandas as pd

from src.data.load_data import load_csv
from src.utils.config import DATA_PROCESSED_DIR
from src.evaluation.split import leave_one_out_split
from src.models.collaborative import CollaborativeRecommender
from src.models.content_based import ContentBasedRecommender

print("Carregando dados...")

interactions = load_csv(
    DATA_PROCESSED_DIR / "steam_interactions.csv"
)

games = load_csv(
    DATA_PROCESSED_DIR / "steam_games_processed.csv"
)

print("Separando treinamento e teste...")

train, test = leave_one_out_split(
    interactions,
    random_state=42
)

train["user_id"] = train["user_id"].astype(str)
train["item_id"] = train["item_id"].astype(str)

test["user_id"] = test["user_id"].astype(str)
test["item_id"] = test["item_id"].astype(str)

games["id"] = games["id"].astype(str)

print("\nTreinando modelo colaborativo...")

collaborative_model = CollaborativeRecommender()
collaborative_model.fit(train)

print("Treinando modelo baseado em conteúdo...")

content_model = ContentBasedRecommender()
content_model.fit(games)

catalog_ids = set(content_model.games["id"])

test_positive = test[
    test["recommend"].astype(str).str.lower() == "true"
]

history_positive = train[
    train["recommend"].astype(str).str.lower() == "true"
]

users_with_history = set(
    history_positive["user_id"]
)

users_with_relevant_games = set(
    test_positive[
        test_positive["item_id"].isin(catalog_ids)
    ]["user_id"]
)

common_users = sorted(
    users_with_history.intersection(users_with_relevant_games)
)

selected_users = common_users[:5]

print("\nUsuários selecionados:", selected_users)


def get_game_names(game_ids):
    selected_games = games[
        games["id"].isin([str(item) for item in game_ids])
    ]

    return selected_games[
        ["id", "app_name"]
    ].drop_duplicates("id")

for user_id in selected_users:

    print("\n" + "=" * 70)
    print("USUÁRIO:", user_id)
    print("=" * 70)

    user_train = train[
        train["user_id"] == user_id
    ]

    user_history = user_train[
        user_train["recommend"].astype(str).str.lower() == "true"
    ]["item_id"].tolist()

    all_interacted = set(
        user_train["item_id"]
    )

    relevant_items = set(
        test_positive[
            test_positive["user_id"] == user_id
        ]["item_id"]
    )

    print("\n=== HISTÓRICO POSITIVO ===")

    history_names = get_game_names(user_history)

    print(history_names.head(10).to_string(index=False))

    print("\n=== JOGOS RESERVADOS PARA TESTE ===")

    relevant_names = get_game_names(relevant_items)

    print(relevant_names.to_string(index=False))

    print("\n=== RECOMENDAÇÕES COLABORATIVAS ===")

    if user_id in collaborative_model.user_item_matrix.index:

        collaborative_recommendations = (
            collaborative_model.recommend(
                user_id=user_id,
                top_n=10
            )
        )

        print(
            collaborative_recommendations.to_string(index=False)
        )

    else:
        print("Usuário sem histórico no modelo colaborativo.")

    print("\n=== RECOMENDAÇÕES BASEADAS EM CONTEÚDO ===")

    content_history = [
        item for item in user_history
        if item in catalog_ids
    ]

    content_recommendations = (
        content_model.recommend_for_history(
            game_ids=content_history,
            top_n=10,
            exclude_ids=all_interacted
        )
    )

    print(
        content_recommendations[
            ["id", "app_name", "similarity"]
        ].to_string(index=False)
    )

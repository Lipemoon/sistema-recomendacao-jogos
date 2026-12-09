from src.data.load_data import load_csv
from src.models.collaborative import recommend_for_user
from src.utils.config import DATA_PROCESSED_DIR

print("Carregando interações...")

interactions = load_csv(
    DATA_PROCESSED_DIR / "steam_interactions.csv"
)

print("Carregando catálogo de jogos...")

games = load_csv(
    DATA_PROCESSED_DIR / "steam_games_processed.csv"
)

games["id"] = games["id"].astype(str)

print("\n=== DIMENSÕES DA BASE ===")
print("Total de interações:", len(interactions))
print("Usuários distintos:", interactions["user_id"].nunique())
print("Jogos distintos:", interactions["item_id"].nunique())

print("\n=== DISTRIBUIÇÃO DAS AVALIAÇÕES ===")
print(interactions["recommend"].value_counts(dropna=False))

positive_counts = (
    interactions[interactions["recommend"] == True]
    .groupby("user_id")["item_id"]
    .nunique()
)

eligible_users = positive_counts[
    positive_counts >= 10
]

if eligible_users.empty:
    raise ValueError(
        "Não foram encontrados usuários com pelo menos 10 avaliações positivas."
    )

selected_user = eligible_users.index[0]
print("\n=== USUÁRIO SELECIONADO ===")
print("ID:", selected_user)

print("\nGerando recomendações...")

recommendations = recommend_for_user(
    interactions=interactions,
    user_id=selected_user,
    top_n=50
)

print("\n=== JOGOS JÁ AVALIADOS PELO USUÁRIO ===")

user_games = interactions[
    interactions["user_id"].astype(str) == str(selected_user)
]

print("Total de jogos avaliados:", user_games["item_id"].nunique())
print("Avaliações positivas:", (user_games["recommend"] == True).sum())
print("Avaliações negativas:", (user_games["recommend"] == False).sum())

print("\n=== JOGOS RECOMENDADOS ===")

recommendations["item_id"] = (
    recommendations["item_id"].astype(str)
)

games["id"] = games["id"].astype(str)

recommendations_named = recommendations.merge(
    games[["id", "app_name", "genres", "specs"]],
    left_on="item_id",
    right_on="id",
    how="left"
)
additional_content = (
    recommendations_named["app_name"]
    .fillna("")
    .str.contains(
        r"\b(?:soundtrack|ost|dlc)\b",
        case=False,
        regex=True
    )
    |
    recommendations_named["specs"]
    .fillna("")
    .str.contains(
        r"\bDownloadable Content\b",
        case=False,
        regex=True
    )
)

recommendations_named = recommendations_named[
    ~additional_content
].copy()

recommendations_named["genres"] = (
    recommendations_named["genres"]
    .fillna("Não informado")
)

recommendations_named = recommendations_named.head(10)

recommendations_named = recommendations_named[
    ["item_id", "app_name", "genres", "score"]
]

print("\n=== JOGOS RECOMENDADOS ===")
print(recommendations_named.to_string(index=False))

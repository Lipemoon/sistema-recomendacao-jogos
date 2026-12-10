from src.data.load_data import load_csv
from src.models.collaborative import CollaborativeRecommender
from src.utils.config import DATA_PROCESSED_DIR

def main():

    print("=" * 55)
    print("FILTRAGEM COLABORATIVA")
    print("=" * 55)

    print("\nCarregando interações...")

    interactions = load_csv(
        DATA_PROCESSED_DIR / "steam_interactions.csv"
    )

    print("Carregando catálogo de jogos...")

    games = load_csv(
        DATA_PROCESSED_DIR / "steam_games_processed.csv"
    )

    interactions["user_id"] = interactions["user_id"].astype(str)
    interactions["item_id"] = interactions["item_id"].astype(str)
    games["id"] = games["id"].astype(str)

    print("\nTreinando modelo colaborativo...")

    model = CollaborativeRecommender()
    model.fit(interactions)

    print("Modelo treinado com sucesso!")

    print("\n=== DIMENSÕES DA BASE ===")

    print("Total de interações:", len(interactions))
    print("Usuários distintos:", interactions["user_id"].nunique())
    print("Jogos distintos:", interactions["item_id"].nunique())
    print("Jogos com metadados:", games["id"].nunique())

    print("\n=== DISTRIBUIÇÃO DAS AVALIAÇÕES ===")

    print(interactions["recommend"].value_counts(dropna=False))

    positive_total = (interactions["recommend"] == True).sum()
    negative_total = (interactions["recommend"] == False).sum()

    print("\nTotal de avaliações positivas:", positive_total)
    print("Total de avaliações negativas:", negative_total)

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

    print("\n=== USUÁRIOS DISPONÍVEIS ===")

    print(
        eligible_users.sort_values(ascending=False)
        .head(20)
        .to_string()
    )

    selected_user = input("\nDigite o ID do usuário que deseja utilizar: ").strip()

    if selected_user not in eligible_users.index:
        raise ValueError(
            "Usuário não encontrado ou com menos de 10 avaliações positivas."
        )

    print("\n=== USUÁRIO SELECIONADO ===")

    print("ID:", selected_user)
    print("Quantidade de avaliações positivas:",
          positive_counts[selected_user])

    user_games = interactions[
        interactions["user_id"] == selected_user
    ].copy()

    positive_history = user_games[
        user_games["recommend"] == True
    ]

    negative_history = user_games[
        user_games["recommend"] == False
    ]

    print("\n=== HISTÓRICO DO USUÁRIO ===")

    print("Total de jogos avaliados:",
          user_games["item_id"].nunique())

    print("Avaliações positivas:",
          positive_history["item_id"].nunique())

    print("Avaliações negativas:",
          negative_history["item_id"].nunique())

    print("\nJogos recomendados pelo usuário:")

    history_named = positive_history.merge(
        games[["id", "app_name"]],
        left_on="item_id",
        right_on="id",
        how="left"
    )

    print(
        history_named[
            ["item_id", "app_name"]
        ].drop_duplicates("item_id").head(15).to_string(index=False)
    )

    print("\n=== PROCESSAMENTO DO MODELO ===")

    print("Técnica: filtragem colaborativa")
    print("Abordagem: relações entre jogos")
    print("Histórico utilizado: avaliações positivas")
    print("Quantidade solicitada: 50 recomendações")

    print("\nGerando recomendações...")

    recommendations = model.recommend(
        user_id=selected_user,
        top_n=50
    )

    if recommendations is None or recommendations.empty:
        print("\nNenhuma recomendação foi encontrada.")
        return

    recommendations["item_id"] = (
        recommendations["item_id"].astype(str)
    )

    print("\nRecomendações geradas pelo modelo:",
          len(recommendations))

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

    removed_count = additional_content.sum()

    recommendations_named = recommendations_named[
        ~additional_content
    ].copy()

    print("\n=== FILTRAGEM DOS RESULTADOS ===")

    print("Recomendações antes dos filtros:", len(recommendations))
    print("DLCs e soundtracks removidos:", removed_count)
    print("Recomendações restantes:", len(recommendations_named))

    recommendations_named["app_name"] = (
        recommendations_named["app_name"]
        .fillna("Nome não encontrado no catálogo")
    )

    recommendations_named["genres"] = (
        recommendations_named["genres"]
        .fillna("Não informado")
    )

    recommendations_named = recommendations_named.head(10)

    print("\n=== TOP 10 JOGOS RECOMENDADOS ===")

    if recommendations_named.empty:
        print("Nenhum jogo disponível após os filtros.")

    else:
        for position, (_, game) in enumerate(
            recommendations_named.iterrows(), start=1
        ):

            print(f"\n{position}. {game['app_name']}")
            print("ID:", game["item_id"])
            print("Gêneros:", game["genres"])
            print("Pontuação:", round(float(game["score"]), 4))

    print("\n" + "=" * 55)
    print("          FIM DA DEMONSTRAÇÃO")
    print("=" * 55)


if __name__ == "__main__":
    main()

from src.data.load_data import load_csv
from src.models.content_based import ContentBasedRecommender
from src.utils.config import DATA_PROCESSED_DIR

def main():

    games_path = DATA_PROCESSED_DIR / "steam_games_processed.csv"

    print("=" * 55)
    print("       FILTRAGEM BASEADA EM CONTEÚDO")
    print("=" * 55)

    print("\nCarregando catálogo...")
    games = load_csv(games_path)

    print("Treinando modelo...")
    model = ContentBasedRecommender()
    model.fit(games)

    print("\n=== INFORMAÇÕES DO CATÁLOGO ===")

    print("Jogos no catálogo original:", len(games))
    print("Jogos após os filtros:", len(model.games))
    print("Jogos removidos:", len(games) - len(model.games))

  
    print("\n=== INVESTIGAÇÃO DOS FILTROS ===")

    soundtrack_ost_dlc = games["app_name"].fillna("").astype(str).str.contains(
        r"\b(?:soundtrack|ost|dlc)\b",
        case=False,
        regex=True
    )

    downloadable_content = games["specs"].fillna("").astype(str).str.contains(
        r"\bDownloadable Content\b",
        case=False,
        regex=True
    )

    removed_by_name = soundtrack_ost_dlc.sum()
    removed_by_specs = downloadable_content.sum()
    removed_by_both = (soundtrack_ost_dlc & downloadable_content).sum()
    removed_total = (soundtrack_ost_dlc | downloadable_content).sum()

    print("Removidos pelo nome:", removed_by_name)
    print("Removidos pelas especificações:", removed_by_specs)
    print("Atendem às duas condições:", removed_by_both)
    print("Total de registros que atendem aos filtros:", removed_total)

    print("\nExemplos removidos apenas pelo nome:")

    removed_only_by_name = games[
        soundtrack_ost_dlc & ~downloadable_content
    ]

    print(
        removed_only_by_name[
            ["id", "app_name", "genres", "specs"]
        ].head(10).to_string(index=False)
    )

    print("\nExemplos removidos pelas especificações:")

    removed_by_specs_df = games[downloadable_content]

    print(
        removed_by_specs_df[
            ["id", "app_name", "genres", "specs"]
        ].head(10).to_string(index=False)
    )


    print("\n=== QUALIDADE DOS METADADOS ===")

    metadata_columns = [
        "genres",
        "tags",
        "specs",
        "developer",
        "publisher"
    ]

    for column in metadata_columns:

        values = (
            model.games[column]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        empty_count = values.eq("").sum()
        percentage = empty_count / len(model.games) * 100

        print(
            f"{column}: {empty_count} registros vazios "
            f"({percentage:.2f}%)"
        )


    print("\n=== PROCESSAMENTO TF-IDF ===")

    print("Características utilizadas:")
    print("Nome, gêneros, tags, especificações,")
    print("desenvolvedora e distribuidora.")

    print(
        "Dimensões da matriz TF-IDF:",
        model.game_matrix.shape
    )

    print(
        "Quantidade de termos identificados:",
        len(model.vectorizer.get_feature_names_out())
    )

    print("Representação: matriz esparsa TF-IDF")

    print("\n=== SELEÇÃO DO JOGO ===")

    game_name = input(
        "Digite o nome do jogo que deseja utilizar: "
    ).strip()

    selected_games = model.games[
        model.games["app_name"].str.casefold() == game_name.casefold()
    ]

    if selected_games.empty:
        print("Jogo não encontrado no catálogo do modelo.")
        return

    selected_game = selected_games.iloc[0]
    game_id = str(selected_game["id"])

    print("\n=== JOGO SELECIONADO ===")

    print("Nome:", selected_game["app_name"])
    print("ID:", game_id)

    print("\nCaracterísticas do jogo:")

    print("Gêneros:", selected_game["genres"])
    print("Tags:", selected_game["tags"])
    print("Especificações:", selected_game["specs"])

    print(
        "\nExiste no catálogo do modelo:",
        game_id in model.game_indices
    )

    recommendations = model.recommend(
        game_id=game_id,
        top_n=10
    )

    print("\n=== JOGOS RECOMENDADOS ===")

    if recommendations.empty:
        print("Nenhuma recomendação encontrada.")

    else:
        for position, (_, game) in enumerate(
            recommendations.iterrows(), start=1
        ):

            print(f"\n{position}. {game['app_name']}")
            print("ID:", game["id"])
            print("Gêneros:", game["genres"])
            print("Tags:", game["tags"])
            print("Especificações:", game["specs"])
            print("Similaridade:", game["similarity"])

    print("\n=== INVESTIGAÇÃO DAS CARACTERÍSTICAS ===")

    same_features = games[
        (games["genres"].fillna("") == selected_game["genres"]) &
        (games["tags"].fillna("") == selected_game["tags"]) &
        (games["specs"].fillna("") == selected_game["specs"])
    ]

    print(
        "Jogos com os mesmos gêneros, tags e especificações:",
        len(same_features)
    )

    print("\nExemplos:")

    print(
        same_features[
            ["id", "app_name", "genres", "tags", "specs"]
        ].head(10).to_string(index=False)
    )

    print("\nQuantidade de jogos por gênero:")

    print(
        model.games["genres"]
        .value_counts()
        .head(10)
        .to_string()
    )

    print("\n" + "=" * 55)
    print("       FIM DA DEMONSTRAÇÃO")
    print("=" * 55)


if __name__ == "__main__":
    main()

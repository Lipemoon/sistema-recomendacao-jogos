from src.data.load_data import load_csv
from src.models.content_based import ContentBasedRecommender
from src.utils.config import DATA_PROCESSED_DIR

def main():
    games_path = (
        DATA_PROCESSED_DIR / "steam_games_processed.csv"
    )

    print("Carregando catálogo...")
    games = load_csv(games_path)

    print("Treinando modelo...")
    model = ContentBasedRecommender()
    model.fit(games)

#     selected_game = games[
#     games["app_name"].str.contains(
#         "Counter-Strike",
#         case=False,
#         na=False
#     )
# ].iloc[0]
    stardew = games[
    games["app_name"].str.strip().str.casefold() == "stardew valley"
]

    if stardew.empty:
        raise ValueError("Stardew Valley não foi encontrado no catálogo.")

    selected_game = stardew.iloc[0]

    print("\n=== DIAGNÓSTICO DO CATÁLOGO ===")

    game_id = str(selected_game["id"])

    print("ID selecionado:", repr(game_id))

    print(
    "Existe no catálogo original:",
    (games["id"].astype(str) == game_id).any()
    )

    print(
    "Existe no catálogo do modelo:",
    (model.games["id"].astype(str) == game_id).any()
)

    print("\nJogo no catálogo original:")
    print(
    games[games["id"].astype(str) == game_id][
        ["id", "app_name", "genres", "tags", "specs"]
    ].to_string(index=False)
    )

    print("\nJogo no catálogo do modelo:")
    print(
    model.games[model.games["id"].astype(str) == game_id][
        ["id", "app_name", "genres", "tags", "specs"]
    ].to_string(index=False)
    )

    
    print("\n=== JOGO SELECIONADO ===")
    print("Nome:", selected_game["app_name"])
    print("ID:", selected_game["id"])

    recommendations = model.recommend(
        game_id=selected_game["id"],
        top_n=10
    )

    print("\n=== JOGOS RECOMENDADOS ===")
    for _, game in recommendations.iterrows():
        print("\nJogo:", game["app_name"])
        print("Gêneros:", game["genres"])
        print("Tags:", game["tags"])
        print("Categorias:", game["specs"])
        print("Similaridade:", game["similarity"])

    #Investiga jogos com as mesmas características do selecionado
    same_features = games[
        (games["genres"] == selected_game["genres"]) &
        (games["tags"] == selected_game["tags"]) &
        (games["specs"] == selected_game["specs"])
    ]

    print("\n=== INVESTIGAÇÃO DAS CARACTERÍSTICAS ===")
    print("Jogos com os mesmos gêneros, tags e categorias:",
          len(same_features))

    print("\nExemplos:")
    print(
        same_features[
            ["id", "app_name", "genres", "tags", "specs"]
        ].head(15).to_string(index=False)
    )

    print("\nQuantidade de jogos por gênero:")
    print(
        games["genres"]
        .value_counts()
        .head(10)
        .to_string()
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
        empty_count = (
            model.games[column]
            .fillna("")
            .astype(str)
            .str.strip()
            .eq("")
            .sum()
        )

    percentage = (empty_count / len(model.games)) * 100

    print(
        f"{column}: {empty_count} registros vazios "
        f"({percentage:.2f}%)"
    )

    print("\nTotal de jogos no catálogo original:", len(games))
    print("Total de jogos após a filtragem:", len(model.games))
    print("Total de jogos removidos:", len(games) - len(model.games))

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

    print("Removidos pelo nome:", soundtrack_ost_dlc.sum())
    print("Removidos pelas especificações:", downloadable_content.sum())
    print("Removidos pelas duas condições:",(soundtrack_ost_dlc & downloadable_content).sum())

    print("\n=== EXEMPLOS REMOVIDOS PELAS ESPECIFICAÇÕES ===")

    removed_by_specs = games[downloadable_content]

    print(removed_by_specs[["id", "app_name", "genres", "specs"]].head(30).to_string(index=False))

    print("\n=== EXEMPLOS REMOVIDOS APENAS PELO NOME ===")

    removed_only_by_name = games[
        soundtrack_ost_dlc & ~downloadable_content
    ]

    print(removed_only_by_name[["id", "app_name", "genres", "specs"]].head(30).to_string(index=False))

          
    print("\n=== QUALIDADE DOS METADADOS ===")

    def verificar_campo(column):
        values = (
            model.games[column]
            .fillna("")
            .astype(str)
            .str.strip()
        ) 
        empty_count = values.eq("").sum()
        percentage = empty_count / len(model.games) * 100
        print(f"{column}: {empty_count} registros vazios "f"({percentage:.2f}%)")

    verificar_campo("genres")
    verificar_campo("tags")
    verificar_campo("specs")
    verificar_campo("developer")
    verificar_campo("publisher")

    print("\nTotal de jogos no catálogo original:", len(games))
    print("Total de jogos após a filtragem:", len(model.games))
    print("Total de jogos removidos:", len(games) - len(model.games))

if __name__ == "__main__":
    main()

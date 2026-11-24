# from src.data.load_data import load_json_gz
# from src.data.preprocess import expand_reviews
# from src.utils.config import DATA_RAW_DIR, DATA_PROCESSED_DIR

# def main():
#     reviews_path = DATA_RAW_DIR / "steam_reviews.json.gz"

#     print("Carregando avaliações...")
#     reviews = load_json_gz(reviews_path)

#     print("Transformando avaliações...")
#     interactions = expand_reviews(reviews)

#     print("\n=== AVALIAÇÕES PROCESSADAS ===")
#     print("Dimensões:", interactions.shape)
#     print("Colunas:", interactions.columns.tolist())

#     print("\nPrimeiros registros:")
#     print(interactions.head())

#     print("\n=== DISTRIBUIÇÃO DAS RECOMENDAÇÕES ===")
#     print(interactions["recommend"].value_counts(dropna=False))

#     print("\n=== VALORES AUSENTES ===")
#     print(interactions.isnull().sum())

#     DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

#     output_path = DATA_PROCESSED_DIR / "steam_interactions.csv"
#     interactions.to_csv(output_path, index=False, encoding="utf-8")

#     print(f"\nArquivo salvo em: {output_path}")

#     print("\n=== ANÁLISE DE QUALIDADE DAS INTERAÇÕES ===")

#     print("Usuários únicos:", interactions["user_id"].nunique())
#     print("Jogos únicos:", interactions["item_id"].nunique())

#     duplicates = interactions.duplicated(
#         subset=["user_id", "item_id"]
#     ).sum()

#     print("Interações duplicadas:", duplicates)

#     print(
#         "Tipos de recomendação:",
#         interactions["recommend"].map(type).value_counts().to_dict()
#     )

#     print("\n=== QUANTIDADE DE AVALIAÇÕES POR USUÁRIO ===")
#     print(interactions.groupby("user_id").size().describe())

#     print("\n=== QUANTIDADE DE AVALIAÇÕES POR JOGO ===")
#     print(interactions.groupby("item_id").size().describe())


#     print("\n=== INVESTIGAÇÃO DE DUPLICAÇÕES ===")

#     duplicated_rows = interactions[
#         interactions.duplicated(
#             subset=["user_id", "item_id"],
#             keep=False
#         )
#     ].sort_values(["user_id", "item_id"])

#     print("Total de linhas envolvidas em duplicações:",
#           len(duplicated_rows))

#     print("\nPrimeiros registros duplicados:")
#     print(
#         duplicated_rows[
#             ["user_id", "item_id", "recommend", "review"]
#         ].head(10).to_string(index=False)
#     )

#     duplicate_groups = (
#         duplicated_rows
#         .groupby(["user_id", "item_id"])
#         .agg(
#             quantidade=("recommend", "size"),
#             recomendacoes_diferentes=("recommend", "nunique")
#         )
#         .reset_index()
#     )

#     print("\nQuantidade de pares duplicados:",
#           len(duplicate_groups))

#     print(
#         "Pares com recomendações conflitantes:",
#         (duplicate_groups["recomendacoes_diferentes"] > 1).sum()
#     )

#     print(
#         "Pares com recomendações iguais:",
#         (duplicate_groups["recomendacoes_diferentes"] == 1).sum()
#     )

# if __name__ == "__main__":
#     main()



from src.data.load_data import load_json_gz
from src.data.preprocess import expand_reviews, prepare_games
from src.utils.config import DATA_RAW_DIR, DATA_PROCESSED_DIR


def main():
    reviews_path = DATA_RAW_DIR / "steam_reviews.json.gz"
    games_path = DATA_RAW_DIR / "steam_games.json.gz"

    print("Carregando avaliações...")
    reviews = load_json_gz(reviews_path)

    print("Preparando interações...")
    interactions = expand_reviews(reviews)

    interactions = interactions.drop_duplicates(
        subset=["user_id", "item_id"]
    )

    print("Carregando metadados...")
    games_raw = load_json_gz(games_path)

    print("Preparando catálogo de jogos...")
    games = prepare_games(games_raw)

    print("\n=== CATÁLOGO PREPARADO ===")
    print("Dimensões:", games.shape)
    print("Colunas:", games.columns.tolist())
    print(games.head(3).to_string(index=False))

    # Verifica a correspondência entre os IDs
    interaction_ids = set(interactions["item_id"])
    game_ids = set(games["id"])

    matched_ids = interaction_ids.intersection(game_ids)
    unmatched_ids = interaction_ids.difference(game_ids)

    print("\n=== CORRESPONDÊNCIA ENTRE BASES ===")
    print("Jogos nas avaliações:", len(interaction_ids))
    print("Jogos com metadados:", len(matched_ids))
    print("Jogos sem metadados:", len(unmatched_ids))

    coverage = (
        len(matched_ids) / len(interaction_ids) * 100
        if interaction_ids else 0
    )

    print(f"Percentual de cobertura: {coverage:.2f}%")

    # Salva os metadados preparados
    DATA_PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    games.to_csv(
        DATA_PROCESSED_DIR / "steam_games_processed.csv",
        index=False,
        encoding="utf-8"
    )

    interactions.to_csv(
        DATA_PROCESSED_DIR / "steam_interactions.csv",
        index=False,
        encoding="utf-8"
    )

    print("\nArquivos salvos com sucesso.")


if __name__ == "__main__":
    main()

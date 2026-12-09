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

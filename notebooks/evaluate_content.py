from src.data.load_data import load_csv
from src.utils.config import DATA_PROCESSED_DIR
from src.evaluation.split import leave_one_out_split
from src.evaluation.evaluate_content import evaluate_content_based

print("Carregando interações...")
interactions = load_csv(
    DATA_PROCESSED_DIR / "steam_interactions.csv"
)

print("Carregando catálogo de jogos...")
games = load_csv(
    DATA_PROCESSED_DIR / "steam_games_processed.csv"
)

print("Separando treinamento e teste...")
train, test = leave_one_out_split(
    interactions,
    random_state=42
)

print("\n=== AVALIAÇÃO DA FILTRAGEM BASEADA EM CONTEÚDO ===")

metrics, results = evaluate_content_based(
    train=train,
    test=test,
    games=games,
    k=10
)

print("\n=== RESULTADOS ===")

print(f"Usuários avaliados: {metrics['users_evaluated']}")
print(f"Precision@10: {metrics['precision@k']:.4f}")
print(f"Recall@10: {metrics['recall@k']:.4f}")
print(f"NDCG@10: {metrics['ndcg@k']:.4f}")

print("\n=== COBERTURA E RECOMENDAÇÕES ===")

print("Usuários sem histórico disponível:", metrics["users_without_history"])
print("Usuários sem jogo relevante no catálogo:", metrics["users_without_relevant_games"])
print("Jogos relevantes sem metadados:", metrics["relevant_games_without_metadata"])

print("Usuários com recomendações:", metrics["users_with_recommendations"])
print("Usuários sem recomendações:", metrics["users_without_recommendations"])

print("Total de recomendações:", metrics["total_recommendations"])
print("Jogos diferentes recomendados:", metrics["unique_recommended_games"])

print(f"Tamanho do catálogo: {metrics['catalog_size']}")
print(f"Cobertura do catálogo: {metrics['catalog_coverage']:.2%}")

print("\n=== PRIMEIROS RESULTADOS POR USUÁRIO ===")
print(results.head(10).to_string(index=False))

from src.data.load_data import load_csv
from src.utils.config import DATA_PROCESSED_DIR
from src.evaluation.split import leave_one_out_split
from src.evaluation.evaluate import evaluate_collaborative

print("Carregando interações...")

interactions = load_csv(
    DATA_PROCESSED_DIR / "steam_interactions.csv"
)

print("Separando treinamento e teste...")

train, test = leave_one_out_split(
    interactions,
    random_state=42
)

print("\n=== AVALIAÇÃO DA FILTRAGEM COLABORATIVA ===")

metrics, results = evaluate_collaborative(
    train=train,
    test=test,
    k=10
)

print("\n=== RESULTADOS ===")

print(f"Usuários avaliados: {metrics['users_evaluated']}")
print(f"Precision@10: {metrics['precision@k']:.4f}")
print(f"Recall@10: {metrics['recall@k']:.4f}")
print(f"NDCG@10: {metrics['ndcg@k']:.4f}")

print(
    "Usuários com recomendações:",
    metrics["users_with_recommendations"]
)

print(
    "Usuários sem recomendações:",
    metrics["users_without_recommendations"]
)

print(
    "Total de recomendações:",
    metrics["total_recommendations"]
)

print(
    "Jogos diferentes recomendados:",
    metrics["unique_recommended_games"]
)

print(
    f"Cobertura do catálogo: "
    f"{metrics['catalog_coverage']:.2%}"
)

print("\n=== PRIMEIROS RESULTADOS POR USUÁRIO ===")


print(results.head(10).to_string(index=False))

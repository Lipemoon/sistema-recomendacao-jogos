import json
import sys

# código para adicionar a pasta principal do projeto ao caminho de importação
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from pathlib import Path
from src.data.load_data import load_csv
from src.utils.config import DATA_PROCESSED_DIR
from src.evaluation.split import leave_one_out_split
from src.evaluation.evaluate import evaluate_collaborative
from src.evaluation.evaluate_content import evaluate_content_based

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

print("\n=== AVALIANDO FILTRAGEM COLABORATIVA ===")

collab_metrics, collab_results = evaluate_collaborative(
    train=train,
    test=test,
    k=10
)

print("\n=== AVALIANDO FILTRAGEM BASEADA EM CONTEÚDO ===")

content_metrics, content_results = evaluate_content_based(
    train=train,
    test=test,
    games=games,
    k=10
)

collab_results["user_id"] = (
    collab_results["user_id"].astype(str)
)

content_results["user_id"] = (
    content_results["user_id"].astype(str)
)

common_users = (
    set(collab_results["user_id"])
    & set(content_results["user_id"])
)

collab_common = collab_results[
    collab_results["user_id"].isin(common_users)
]

content_common = content_results[
    content_results["user_id"].isin(common_users)
]

print("\n=== COMPARAÇÃO JUSTA DOS MODELOS ===")

print("Usuários avaliados pelos dois modelos:", len(common_users))

comparison = {
    "Filtragem colaborativa": {
        "Precision@10": float(collab_common["precision"].mean()),
        "Recall@10": float(collab_common["recall"].mean()),
        "NDCG@10": float(collab_common["ndcg"].mean())
    },
    "Filtragem baseada em conteúdo": {
        "Precision@10": float(content_common["precision"].mean()),
        "Recall@10": float(content_common["recall"].mean()),
        "NDCG@10": float(content_common["ndcg"].mean())
    }
}

for model_name, metrics in comparison.items():

    print(f"\n{model_name}")

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")

print("\n=== COBERTURA DOS CATÁLOGOS ===")

collab_coverage = float(
    collab_metrics["catalog_coverage"]
)

content_coverage = float(
    content_metrics["catalog_coverage"]
)

print("Colaborativo:", f"{collab_coverage:.2%}")
print("Baseado em conteúdo:", f"{content_coverage:.2%}")

results = {
    "evaluated_users": len(common_users),

    "metrics": comparison,

    "catalog_coverage": {
        "Filtragem colaborativa": collab_coverage,
        "Filtragem baseada em conteúdo": content_coverage
    },

    "coverage_note": (
        "A cobertura foi obtida nas avaliações individuais de cada "
        "modelo, que podem considerar conjuntos diferentes de usuários. "
        "Por isso, não deve ser interpretada como uma comparação direta."
    )
}

output_path = DATA_PROCESSED_DIR / "comparison_results.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(
        results,
        file,
        ensure_ascii=False,
        indent=4
    )

print("\n=== RESULTADOS SALVOS ===")
print(output_path)

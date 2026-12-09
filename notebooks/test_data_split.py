from src.data.load_data import load_csv
from src.utils.config import DATA_PROCESSED_DIR
from src.evaluation.split import leave_one_out_split

print("Carregando interações...")

interactions = load_csv(
    DATA_PROCESSED_DIR / "steam_interactions.csv"
)

print("\nSeparando treinamento e teste...")

train, test = leave_one_out_split(
    interactions,
    random_state=42
)

print("\n=== DIVISÃO DA BASE ===")

print("Interações originais:", len(interactions))
print("Interações de treinamento:", len(train))
print("Interações de teste:", len(test))

print("\n=== USUÁRIOS ===")

print("Usuários originais:", interactions["user_id"].nunique())
print("Usuários no treinamento:", train["user_id"].nunique())
print("Usuários no teste:", test["user_id"].nunique())

print("\n=== AVALIAÇÕES POSITIVAS ===")

print(
    "Positivas no treinamento:",
    (train["recommend"] == True).sum()
)

print(
    "Positivas no teste:",
    (test["recommend"] == True).sum()
)

print("\n=== VERIFICAÇÃO ===")

print(
    "Usuários com avaliação positiva no teste:",
    test["user_id"].nunique()
)

print(
    "Usuários com pelo menos uma avaliação positiva no treinamento:",
    train[train["recommend"] == True]["user_id"].nunique()
)

test_users = set(test["user_id"].astype(str))

train_positive_users = set(
    train.loc[
        train["recommend"] == True,
        "user_id"
    ].astype(str)
)

users_without_positive_history = (
    test_users - train_positive_users
)

print(
    "\nUsuários do teste sem histórico positivo no treinamento:",
    len(users_without_positive_history)
)

train_pairs = set(
    zip(train["user_id"].astype(str), train["item_id"].astype(str))
)

test_pairs = set(
    zip(test["user_id"].astype(str), test["item_id"].astype(str))
)

print(
    "Interações duplicadas entre treinamento e teste:",
    len(train_pairs & test_pairs)
)
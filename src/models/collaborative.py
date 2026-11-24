import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

def recommend_for_user(
    interactions: pd.DataFrame,
    user_id,
    user_column: str = "user_id",
    item_column: str = "game_id",
    rating_column: str | None = None,
    positive_threshold: float | None = None,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Recomenda jogos utilizando filtragem colaborativa item-item.

    Se rating_column não for informado, cada interação será
    considerada como uma interação positiva.
    """

    required_columns = [user_column, item_column]

    if rating_column:
        required_columns.append(rating_column)

    missing_columns = [
        column for column in required_columns
        if column not in interactions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colunas ausentes: {', '.join(missing_columns)}"
        )

    if top_n <= 0:
        raise ValueError("top_n deve ser maior que zero.")

    data = interactions[required_columns].copy()
    data = data.dropna(subset=required_columns)

    if rating_column:
        data[rating_column] = pd.to_numeric(
            data[rating_column],
            errors="coerce"
        )
        data = data.dropna(subset=[rating_column])

        if positive_threshold is not None:
            data = data[
                data[rating_column] >= positive_threshold
            ]

    if user_id not in data[user_column].values:
        raise ValueError(
            f"Usuário sem interações positivas: {user_id}"
        )

    # Constrói a matriz usuário x jogo.
    if rating_column:
        user_item_matrix = data.pivot_table(
            index=user_column,
            columns=item_column,
            values=rating_column,
            aggfunc="mean",
            fill_value=0
        )
    else:
        data["_interaction"] = 1
        user_item_matrix = data.pivot_table(
            index=user_column,
            columns=item_column,
            values="_interaction",
            aggfunc="sum",
            fill_value=0
        )

    # Calcula a similaridade entre os jogos.
    item_similarity = cosine_similarity(
        user_item_matrix.T
    )

    similarity_df = pd.DataFrame(
        item_similarity,
        index=user_item_matrix.columns,
        columns=user_item_matrix.columns
    )

    # Recupera as interações do usuário selecionado.
    user_interactions = user_item_matrix.loc[user_id]

    # Calcula uma pontuação para cada jogo.
    scores = similarity_df.dot(user_interactions)

    # Remove jogos com os quais o usuário já interagiu.
    already_interacted = user_interactions[
        user_interactions > 0
    ].index

    scores = scores.drop(
        labels=already_interacted,
        errors="ignore"
    )

    recommendations = (
        scores.sort_values(ascending=False)
        .head(top_n)
        .reset_index()
    )

    recommendations.columns = [
        item_column,
        "score"
    ]

    return recommendations
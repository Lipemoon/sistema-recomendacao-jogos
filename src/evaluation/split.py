import pandas as pd

def leave_one_out_split(
    interactions: pd.DataFrame,
    user_column: str = "user_id",
    item_column: str = "item_id",
    recommend_column: str = "recommend",
    random_state: int = 42
):
    """
    Separa uma avaliação positiva de cada usuário elegível
    para formar o conjunto de teste.

    Cada usuário precisa ter pelo menos duas avaliações positivas.
    """

    required_columns = [
        user_column,
        item_column,
        recommend_column
    ]

    missing_columns = [
        column for column in required_columns
        if column not in interactions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colunas ausentes: {', '.join(missing_columns)}"
        )

    data = interactions.copy()

    data[recommend_column] = (
        data[recommend_column]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False
        })
    )

    data = data.dropna(
        subset=required_columns
    ).copy()

    positive = data[
        data[recommend_column] == True
    ]

    positive_counts = positive.groupby(
        user_column
    )[item_column].nunique()

    eligible_users = positive_counts[
        positive_counts >= 2
    ].index

    eligible_positive = positive[
        positive[user_column].isin(eligible_users)
    ]

    test = eligible_positive.groupby(
        user_column,
        group_keys=False
    ).sample(
        n=1,
        random_state=random_state
    )

    train = data.drop(
        index=test.index
    )

    return (
        train.reset_index(drop=True),
        test.reset_index(drop=True)
    )

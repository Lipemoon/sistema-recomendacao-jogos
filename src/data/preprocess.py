import pandas as pd

def remove_duplicates(
    dataframe: pd.DataFrame,
    subset: list[str] | None = None
) -> pd.DataFrame:
    """
    Remove registros duplicados do DataFrame.
    """

    return dataframe.drop_duplicates(
        subset=subset
    ).reset_index(drop=True)


def remove_empty_rows(
    dataframe: pd.DataFrame,
    required_columns: list[str]
) -> pd.DataFrame:
    """
    Remove registros que possuem valores vazios
    nas colunas obrigatórias.
    """

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colunas obrigatórias ausentes: "
            f"{', '.join(missing_columns)}"
        )

    return dataframe.dropna(
        subset=required_columns
    ).reset_index(drop=True)

def expand_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforma avaliações aninhadas em registros individuais
    e remove avaliações duplicadas do mesmo usuário para o mesmo jogo.
    """
    records = []

    for _, row in df.iterrows():
        reviews = row.get("reviews")

        if not isinstance(reviews, list):
            continue

        for review in reviews:
            if not isinstance(review, dict):
                continue

            records.append({
                "user_id": row["user_id"],
                "item_id": str(review.get("item_id", "")),
                "recommend": review.get("recommend"),
                "review": review.get("review", ""),
                "posted": review.get("posted", ""),
                "helpful": review.get("helpful", "")
            })

    result = pd.DataFrame(records)

    if not result.empty:
        result = result[result["item_id"] != ""]

        # Mantém apenas uma avaliação por usuário e jogo.
        result = result.drop_duplicates(
            subset=["user_id", "item_id"],
            keep="first"
        )

    return result

def prepare_games(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepara os metadados dos jogos para os algoritmos.
    Transforma listas de gêneros, tags e specs em texto.
    """

    games = df.copy()

    # Padroniza o identificador dos jogos
    games["id"] = games["id"].astype("string").str.strip()

    # Define o nome do jogo
    games["app_name"] = games["app_name"].fillna(
        games["title"]
    )

    # Campos que podem conter listas
    list_columns = ["genres", "tags", "specs"]

    for column in list_columns:
        games[column] = games[column].apply(
            lambda value: " ".join(value)
            if isinstance(value, list)
            else ""
        )

    # Campos textuais que serão mantidos
    selected_columns = [
        "id",
        "app_name",
        "genres",
        "tags",
        "specs",
        "developer",
        "publisher"
    ]

    games = games[selected_columns]

    # Remove registros sem identificador ou nome
    games = games.dropna(subset=["id", "app_name"])
    games = games[
        (games["id"] != "") &
        (games["app_name"] != "")
    ]

    # Remove jogos duplicados pelo identificador
    games = games.drop_duplicates(
        subset=["id"],
        keep="first"
    )

    return games.reset_index(drop=True)


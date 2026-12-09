import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

class ContentBasedRecommender:

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.games = None
        self.game_matrix = None
        self.similarity_matrix = None
        self.game_indices = {}

    def fit(self, games: pd.DataFrame):

        required_columns = [
            "id", "app_name", "genres", "tags", "specs"
        ]

        missing = [
            column for column in required_columns
            if column not in games.columns
        ]

        if missing:
            raise ValueError(
                f"Colunas ausentes: {missing}"
            )

        self.games = games.copy()

        self.games["id"] = (
            self.games["id"].astype(str)
        )

        additional_content = (
            self.games["app_name"].fillna("").str.contains(
                r"\b(?:soundtrack|ost|dlc)\b",
                case=False,
                regex=True
            )
            |
            self.games["specs"].fillna("").str.contains(
                r"\bDownloadable Content\b",
                case=False,
                regex=True
            )
        )

        self.games = self.games[
            ~additional_content
        ].reset_index(drop=True)

        feature_columns = [
            "genres",
            "tags",
            "specs",
            "developer",
            "publisher"
        ]

        for column in feature_columns:
            if column not in self.games.columns:
                self.games[column] = ""

            self.games[column] = (
                self.games[column]
                .fillna("")
                .astype(str)
            )

        self.games["app_name"] = (
            self.games["app_name"]
            .fillna("")
            .astype(str)
        )

        self.games["features"] = (
            self.games["app_name"] + " " +
            self.games["genres"] + " " +
            self.games["tags"] + " " +
            self.games["specs"] + " " +
            self.games["developer"] + " " +
            self.games["publisher"]
        )

        self.game_matrix = self.vectorizer.fit_transform(
            self.games["features"]
        )

        self.game_indices = {
            game_id: index
            for index, game_id in enumerate(self.games["id"])
        }

        self.similarity_matrix = None

        return self

    def recommend_for_history(
        self,
        game_ids,
        top_n=10,
        exclude_ids=None
    ):

        if self.game_matrix is None:
            raise RuntimeError(
                "O modelo precisa ser treinado antes das recomendações."
            )

        if top_n <= 0:
            raise ValueError("top_n deve ser maior que zero.")

        game_ids = [
            str(game_id) for game_id in game_ids
        ]

        history_indices = [
            self.game_indices[game_id]
            for game_id in game_ids
            if game_id in self.game_indices
        ]

        history_indices = list(set(history_indices))

        if not history_indices:
            return pd.DataFrame(
                columns=[
                    "id", "app_name", "genres",
                    "tags", "specs", "similarity"
                ]
            )

        profile = self.game_matrix[
            history_indices
        ].mean(axis=0)

        profile = csr_matrix(profile)

        profile = normalize(profile)

        scores = (
            self.game_matrix @ profile.T
        ).toarray().ravel()

        excluded = set(game_ids)

        if exclude_ids is not None:
            excluded.update(
                str(game_id) for game_id in exclude_ids
            )

        excluded_indices = [
            self.game_indices[game_id]
            for game_id in excluded
            if game_id in self.game_indices
        ]

        scores[excluded_indices] = 0

        valid_indices = np.flatnonzero(scores > 0)

        if len(valid_indices) == 0:
            return pd.DataFrame(
                columns=[
                    "id", "app_name", "genres",
                    "tags", "specs", "similarity"
                ]
            )

        limit = min(top_n, len(valid_indices))

        selected = valid_indices[
            np.argpartition(
                scores[valid_indices],
                -limit
            )[-limit:]
        ]

        selected = selected[
            np.argsort(scores[selected])[::-1]
        ]

        recommendations = self.games.iloc[
            selected
        ][
            ["id", "app_name", "genres", "tags", "specs"]
        ].copy()

        recommendations["similarity"] = [
            round(float(scores[index]), 4)
            for index in selected
        ]

        return recommendations.reset_index(drop=True)

    def recommend(self, game_id, top_n=10):

        return self.recommend_for_history(
            game_ids=[game_id],
            top_n=top_n
        )

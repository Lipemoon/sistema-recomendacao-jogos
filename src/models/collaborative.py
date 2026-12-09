
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity

class CollaborativeRecommender:

    def __init__(self):
        self.user_item_matrix = None
        self.item_similarity = None
        self.interactions = None

    def fit(self, interactions: pd.DataFrame):
        required_columns = [
            "user_id",
            "item_id",
            "recommend"
        ]

        missing_columns = [
            column for column in required_columns
            if column not in interactions.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Colunas ausentes: {', '.join(missing_columns)}"
            )

        data = interactions[required_columns].copy()

        data = data.dropna(
            subset=required_columns
        )

        data["user_id"] = data["user_id"].astype(str)
        data["item_id"] = data["item_id"].astype(str)

        data["recommend"] = (
            data["recommend"]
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

        data = data.dropna(subset=["recommend"])

        self.interactions = data

        positive_data = data[
            data["recommend"] == True
        ].copy()

        positive_data["_interaction"] = 1

        self.user_item_matrix = positive_data.pivot_table(
            index="user_id",
            columns="item_id",
            values="_interaction",
            aggfunc="max",
            fill_value=0
        )

        self.item_similarity = cosine_similarity(
            self.user_item_matrix.T
        )

        self.item_similarity = pd.DataFrame(
            self.item_similarity,
            index=self.user_item_matrix.columns,
            columns=self.user_item_matrix.columns
        )

        return self

    def recommend(self, user_id, top_n=10):

        if self.user_item_matrix is None:
            raise RuntimeError(
                "O modelo precisa ser treinado antes das recomendações."
            )

        if top_n <= 0:
            raise ValueError("top_n deve ser maior que zero.")

        user_id = str(user_id)

        if user_id not in self.user_item_matrix.index:
            raise ValueError(
                f"Usuário sem avaliações positivas: {user_id}"
            )

        user_interactions = self.user_item_matrix.loc[user_id]

        if user_interactions.sum() == 0:
            raise ValueError(
                f"Usuário sem avaliações positivas: {user_id}"
            )

        scores = self.item_similarity.dot(
            user_interactions
        )

        scores = scores / user_interactions.sum()

        already_interacted = self.interactions.loc[
            self.interactions["user_id"] == user_id,
            "item_id"
        ].unique()

        scores = scores.drop(
            labels=already_interacted,
            errors="ignore"
        )

        scores = scores[scores > 0]
        
        recommendations = (
            scores.sort_values(ascending=False)
            .head(top_n)
            .reset_index()
        )

        recommendations.columns = [
            "item_id",
            "score"
        ]

        return recommendations

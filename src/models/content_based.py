import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ContentBasedRecommender:

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.games = None
        self.game_matrix = None
        self.similarity_matrix = None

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

        # Remove produtos que são trilhas sonoras ou DLCs.
        # Não exclui jogos que possuem essas características nas tags.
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

        # Características utilizadas pelo modelo.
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

        # Combina as características textuais dos jogos.
        self.games["features"] = (
            self.games["app_name"] + " " +
            self.games["genres"] + " " +
            self.games["tags"] + " " +
            self.games["specs"] + " " +
            self.games["developer"] + " " +
            self.games["publisher"]
        )

        # Transforma os textos em vetores numéricos.
        self.game_matrix = self.vectorizer.fit_transform(
            self.games["features"]
        )

        # Calcula a similaridade entre os jogos.
        self.similarity_matrix = cosine_similarity(
            self.game_matrix
        )

        return self

    def recommend(self, game_id, top_n=10):
        if self.games is None:
            raise RuntimeError(
                "O modelo precisa ser treinado antes das recomendações."
            )

        game_id = str(game_id)

        matches = self.games.index[
            self.games["id"].astype(str) == game_id
        ].tolist()

        if not matches:
            raise ValueError(
                f"Jogo não encontrado no catálogo: {game_id}"
            )

        game_index = matches[0]

        similarities = list(
            enumerate(self.similarity_matrix[game_index])
        )

        # Remove o próprio jogo da lista.
        similarities = [
            item for item in similarities
            if item[0] != game_index
        ]

        similarities.sort(
            key=lambda item: item[1],
            reverse=True
        )

        recommendations = []

        for index, score in similarities[:top_n]:
            game = self.games.iloc[index]

            recommendations.append({
                "id": game["id"],
                "app_name": game["app_name"],
                "genres": game["genres"],
                "tags": game["tags"],
                "specs": game["specs"],
                "similarity": round(float(score), 4)
            })

        return pd.DataFrame(recommendations)

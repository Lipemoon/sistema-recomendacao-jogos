import streamlit as st

from src.data.load_data import load_csv
from src.utils.config import DATA_PROCESSED_DIR
from src.models.content_based import ContentBasedRecommender
from src.models.collaborative import CollaborativeRecommender
from src.evaluation.split import leave_one_out_split

@st.cache_data
def load_games():
    return load_csv(
        DATA_PROCESSED_DIR / "steam_games_processed.csv"
    )

@st.cache_data
def load_interactions():
    return load_csv(
        DATA_PROCESSED_DIR / "steam_interactions.csv"
    )

@st.cache_resource
def load_content_model():
    games = load_games()

    model = ContentBasedRecommender()
    model.fit(games)

    return model

@st.cache_resource
def load_collaborative_model():
    interactions = load_interactions()

    train, _ = leave_one_out_split(
        interactions,
        random_state=42
    )

    model = CollaborativeRecommender()
    model.fit(train)

    return model

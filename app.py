import streamlit as st
import pickle
import pandas as pd
import numpy as np
import requests
from pathlib import Path


# Page Configuration
st.set_page_config(
    page_title="Movie Recommender System",
    page_icon="🎬",
    layout="wide"
)


# Load Files
base_path = Path(__file__).resolve().parent

with open(base_path / "movies_dict.pkl", "rb") as file:
    movies_dict = pickle.load(file)

movies = pd.DataFrame(movies_dict).reset_index(drop=True)

with open(base_path / "similarity.pkl", "rb") as file:
    similarity = pickle.load(file)


# Convert similarity to NumPy
if isinstance(similarity, pd.DataFrame):
    similarity = similarity.to_numpy()
else:
    similarity = np.asarray(similarity)


# Validate similarity
if similarity.shape != (len(movies), len(movies)):
    st.error(
        f"Invalid similarity matrix: {similarity.shape}. "
        f"Expected ({len(movies)}, {len(movies)})."
    )
    st.stop()

try:
    similarity = similarity.astype(float)
except (ValueError, TypeError):
    st.error("Similarity matrix contains non-numeric values.")
    st.stop()

if not np.isfinite(similarity).all():
    st.error("Similarity matrix contains invalid values.")
    st.stop()


# Fetch Poster
@st.cache_data(show_spinner=False)
def fetch_poster(movie_id):

    token = st.secrets["TMDB_READ_ACCESS_TOKEN"]

    url = f"https://api.themoviedb.org/3/movie/{int(movie_id)}"

    headers = {
        "accept": "application/json",
        "Authorization": f"Bearer {token}"
    }

    try:
        response = requests.get(
            url,
            headers=headers,
            params={"language": "en-US"},
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        poster_path = data.get("poster_path")

        if poster_path:
            return "https://image.tmdb.org/t/p/w500" + poster_path

    except (requests.RequestException, ValueError):
        return None

    return None


# Recommendation Function
def recommend_movie(movie):

    movie_index = movies["title"].tolist().index(movie)

    distances = similarity[movie_index]

    movies_list = sorted(
        enumerate(distances),
        reverse=True,
        key=lambda x: x[1]
    )

    # Remove selected movie
    movies_list = [
        item for item in movies_list
        if item[0] != movie_index
    ][:5]

    recommended = []
    recommended_movie_posters = []

    for i in movies_list:

        index = i[0]

        movie_data = movies.iloc[index]

        recommended.append(movie_data["title"])

        poster = None

        if "movie_id" in movies.columns:
            movie_id = movie_data["movie_id"]

        elif "id" in movies.columns:
            movie_id = movie_data["id"]

        else:
            movie_id = None

        if movie_id is not None and pd.notna(movie_id):
            poster = fetch_poster(movie_id)

        recommended_movie_posters.append(poster)

    return recommended, recommended_movie_posters


# Streamlit Interface
st.title("🎬 Movie Recommender System")

st.write("Discover movies similar to your favourites!")

selected_movie = st.selectbox(
    "Select a movie",
    movies["title"].tolist()
)


if st.button("Recommend"):

    recommended_names, recommended_posters = recommend_movie(
        selected_movie
    )

    st.subheader("Recommended Movies")

    columns = st.columns(5)

    for col, name, poster in zip(
        columns,
        recommended_names,
        recommended_posters
    ):

        with col:

            st.markdown(f"**{name}**")

            if poster:
                st.image(poster, width="stretch")
            else:
                st.info("Poster unavailable")
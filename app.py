import streamlit as st
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------
# PAGE CONFIG
# --------------------------------

st.set_page_config(
    page_title="Netflix AI Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>

/* Main Background */

.main {
    background-color: #0E1117;
    color: white;
}

/* Title */

h1 {
    color: #E50914;
    text-align: center;
    font-size: 50px;
    font-weight: bold;
}

/* Text Input */

.stTextInput > div > div > input {
    background-color: #262730;
    color: white;
    border-radius: 10px;
    border: 1px solid #444;
    padding: 12px;
}

/* Button */

.stButton > button {
    background-color: #E50914;
    color: white;
    border-radius: 10px;
    border: none;
    height: 50px;
    width: 220px;
    font-size: 18px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #ff1f1f;
    color: white;
}

/* Recommendation Cards */

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 15px;
    border: 1px solid #333;
    background-color: #1c1c1c;
    padding: 10px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------
# LOAD DATA
# --------------------------------

movies = pickle.load(open('movies.pkl', 'rb'))

movies['title'] = movies['title'].astype(str)
movies['tags'] = movies['tags'].astype(str).str.lower()

# --------------------------------
# TF-IDF VECTORIZATION
# --------------------------------

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words='english',
    ngram_range=(1, 2)
)

vectors = vectorizer.fit_transform(
    movies['tags']
).toarray()

# --------------------------------
# COSINE SIMILARITY
# --------------------------------

similarity = cosine_similarity(vectors)

# --------------------------------
# RECOMMEND FUNCTION
# --------------------------------

def recommend(movie_name):

    movie_index = movies[
        movies['title'].str.lower() == movie_name.lower()
    ].index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []

    for i in movie_list:

        recommended_movies.append(
            movies.iloc[i[0]].title
        )

    return recommended_movies

# --------------------------------
# TITLE
# --------------------------------

st.title("🎬 Netflix AI Movie Recommender")

# --------------------------------
# DESCRIPTION
# --------------------------------

st.markdown("""

### 🍿 Search Movies By:

✅ Movie names  
✅ Genres  
✅ Emotions  
✅ Story types  
✅ Keywords  
✅ Movie moods  

### Example Searches

- dark thriller
- emotional love story
- superhero action
- fantasy adventure
- zombie apocalypse
- underwater fantasy
- romance
- horror mystery

""")

# --------------------------------
# USER INPUT
# --------------------------------

user_input = st.text_input(
    "💬 Describe the movie you want:",
    placeholder="Example: emotional sci-fi space adventure"
)

# --------------------------------
# BUTTON
# --------------------------------

if st.button("Recommend"):

    if user_input.strip() == "":

        st.warning("⚠ Please enter something.")

    else:

        user_input = user_input.lower()

        # --------------------------------
        # EXACT MOVIE MATCH
        # --------------------------------

        exact_match = movies[
            movies['title'].str.lower() == user_input
        ]

        # --------------------------------
        # MOVIE NAME RECOMMENDATION
        # --------------------------------

        if not exact_match.empty:

            movie_title = exact_match.iloc[0].title

            recommendations = recommend(movie_title)

        # --------------------------------
        # AI SEMANTIC SEARCH
        # --------------------------------

        else:

            user_vector = vectorizer.transform(
                [user_input]
            ).toarray()

            similarity_scores = cosine_similarity(
                user_vector,
                vectors
            )

            movie_indices = similarity_scores[
                0
            ].argsort()[::-1][:5]

            recommendations = []

            for idx in movie_indices:

                recommendations.append(
                    movies.iloc[idx].title
                )

        # --------------------------------
        # DISPLAY RESULTS
        # --------------------------------

        st.subheader("🎯 Recommended Movies")

        cols = st.columns(5)

        for i, movie in enumerate(recommendations):

            with cols[i]:

                with st.container(border=True):

                    st.markdown(
                        "<h1 style='text-align:center;'>🎬</h1>",
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f"<h4 style='text-align:center;'>{movie}</h4>",
                        unsafe_allow_html=True
                    )

# --------------------------------
# FOOTER
# --------------------------------

st.markdown("---")

st.caption(
    "🚀 AI Movie Recommendation System using NLP + TF-IDF + Cosine Similarity"
)
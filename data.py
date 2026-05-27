import pandas as pd
import ast
import pickle

from nltk.stem.porter import PorterStemmer

# --------------------------------
# LOAD DATASETS
# --------------------------------

movies = pd.read_csv('dataset/tmdb_5000_movies.csv')
credits = pd.read_csv('dataset/tmdb_5000_credits.csv')

# --------------------------------
# MERGE DATASETS
# --------------------------------

movies = movies.merge(credits, on='title')

# --------------------------------
# SELECT IMPORTANT COLUMNS
# --------------------------------

movies = movies[
    ['movie_id', 'title', 'overview',
     'genres', 'keywords', 'cast', 'crew']
]

# --------------------------------
# REMOVE NULL VALUES
# --------------------------------

movies.dropna(inplace=True)

# --------------------------------
# CONVERT JSON
# --------------------------------

def convert(text):

    L = []

    for i in ast.literal_eval(text):
        L.append(i['name'])

    return L

movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)

# --------------------------------
# TOP 3 CAST
# --------------------------------

def convert3(text):

    L = []
    counter = 0

    for i in ast.literal_eval(text):

        if counter < 3:

            L.append(i['name'])
            counter += 1

        else:
            break

    return L

movies['cast'] = movies['cast'].apply(convert3)

# --------------------------------
# FETCH DIRECTOR
# --------------------------------

def fetch_director(text):

    L = []

    for i in ast.literal_eval(text):

        if i['job'] == 'Director':

            L.append(i['name'])
            break

    return L

movies['crew'] = movies['crew'].apply(fetch_director)

# --------------------------------
# REMOVE SPACES
# --------------------------------

movies['genres'] = movies['genres'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies['keywords'] = movies['keywords'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies['cast'] = movies['cast'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies['crew'] = movies['crew'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

# --------------------------------
# TOKENIZE OVERVIEW
# --------------------------------

movies['overview'] = movies['overview'].apply(
    lambda x: x.split()
)

# --------------------------------
# CREATE WEIGHTED TAGS
# --------------------------------

movies['tags'] = (

    movies['overview'] +

    movies['genres'] * 3 +

    movies['keywords'] * 4 +

    movies['cast'] * 2 +

    movies['crew'] * 2
)

# --------------------------------
# NEW DATAFRAME
# --------------------------------

new_df = movies[
    ['movie_id', 'title', 'tags']
].copy()

# --------------------------------
# LIST TO STRING
# --------------------------------

new_df['tags'] = new_df['tags'].apply(
    lambda x: " ".join(x)
)

# --------------------------------
# LOWERCASE
# --------------------------------

new_df['tags'] = new_df['tags'].apply(
    lambda x: x.lower()
)

# --------------------------------
# STEMMING
# --------------------------------

ps = PorterStemmer()

def stem(text):

    y = []

    for i in text.split():
        y.append(ps.stem(i))

    return " ".join(y)

new_df['tags'] = new_df['tags'].apply(stem)

# --------------------------------
# SAVE PICKLE
# --------------------------------

pickle.dump(
    new_df,
    open('movies.pkl', 'wb')
)

print("movies.pkl created successfully!")
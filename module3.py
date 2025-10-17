import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('movies.csv')

# Filter out irrelevant fields
df = df.dropna(subset=['title', 'genre', 'director', 'actors', 'score', 'gross'])

# Process genre and actors as lists
df['genre'] = df['genre'].str.split('|')
df['actors'] = df['actors'].str.split('|')

# One-hot encoding
mlb_genre = MultiLabelBinarizer()
mlb_actors = MultiLabelBinarizer()
genre_encoded = pd.DataFrame(mlb_genre.fit_transform(df['genre']), columns=mlb_genre.classes_, index=df.index)
actors_encoded = pd.DataFrame(mlb_actors.fit_transform(df['actors']), columns=mlb_actors.classes_, index=df.index)
director_encoded = pd.get_dummies(df['director'])

# Normalize numeric features
scaler = MinMaxScaler()
numeric_features = pd.DataFrame(scaler.fit_transform(df[['score', 'gross']]), columns=['score', 'gross'], index=df.index)

# Combine all features
features = pd.concat([genre_encoded, actors_encoded, director_encoded, numeric_features], axis=1)

# Similarity
similarity_matrix = cosine_similarity(features)
similarity_df = pd.DataFrame(similarity_matrix, index=df['title'], columns=df['title'])

def get_top_similar(query, top_n=10):
    return similarity_df[query].sort_values(ascending=False)[1:top_n+1]  # skip self

query_movies = ["The Dark Knight", "Spirited Away", "The Shining"]
top_similar_movies = {movie: get_top_similar(movie) for movie in query_movies}

# Print top 10 similar movies for each query
for movie, similar in top_similar_movies.items():
    print(f"\nTop 10 movies similar to '{movie}':\n")
    print(similar)

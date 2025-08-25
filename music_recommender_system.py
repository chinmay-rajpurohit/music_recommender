# -*- coding: utf-8 -*-

!pip install kaggle -q

import os
import json

import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from wordcloud import WordCloud
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

"""# **DATA COLLECTION**"""

from google.colab import files
files.upload()

!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

!kaggle datasets download -d notshrirang/spotify-million-song-dataset

!unzip spotify-million-song-dataset.zip

df = pd.read_csv("spotify_millsongdata.csv")
df.head()

kaggle_config = json.load(open("kaggle.json"))
kaggle_config.keys()

os.environ['KAGGLE_USERNAME'] = kaggle_config['username']
os.environ['KAGGLE_KEY'] = kaggle_config['key']

!ls
df.shape
df.info()

df.isnull().sum()

top_artists = df['artist'].value_counts().head(10)
print("\nTop 10 Artists:")
print(top_artists)

df = df.sample(10000)

df = df.drop('link', axis=1).reset_index(drop=True)
df.shape

df.head()

"""# **WordCloud for song lyrics**"""

all_lyrics = " ".join(df['text'].dropna())
wordcloud = WordCloud(width=800, height=400, background_color="white").generate(all_lyrics)

plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.title("Most Common Words in Lyrics")
plt.show()

"""# **Data Preprocessing**"""

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

"""# **TEXT CLEANING PIPELINE**"""

def preprocess_text(text):
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

df['cleaned_text'] = df['text'].apply(preprocess_text)
df.head()

tfidf_vectorizer = TfidfVectorizer(max_features=5000)
tfidf_matrix = tfidf_vectorizer.fit_transform(df['cleaned_text'])

cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

"""# **Recommendation Function**"""

def recommend_songs(song_name, cosine_sim=cosine_sim, df=df, top_n=5):
    idx = df[df['song'].str.lower() == song_name.lower()].index
    if len(idx) == 0:
        return "Song not found in the dataset!"
    idx = idx[0]

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]

    song_indices = [i[0] for i in sim_scores]

    return df[['artist', 'song']].iloc[song_indices]

df["song"][2]

print("\nRecommendations for the song 'Blinded By Rainbows':")
recommendations = recommend_songs("For The First Time")
print(recommendations)

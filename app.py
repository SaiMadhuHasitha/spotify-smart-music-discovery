import pandas as pd
import gradio as gr
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("SpotifyFeatures.csv")

features = ['danceability','energy','loudness','tempo','valence']
X = df[features]

X = X.dropna()
df = df.loc[X.index]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=5, random_state=42)
df['cluster'] = kmeans.fit_predict(X_scaled)

cluster_summary = df.groupby('cluster')[['danceability','energy','tempo','valence']].mean()

cluster_mood = {}

for cluster, row in cluster_summary.iterrows():

    if row['energy'] > 0.7 and row['danceability'] > 0.6:
        cluster_mood[cluster] = "Party / Dance Mood"

    elif row['energy'] < 0.4 and row['tempo'] < 100:
        cluster_mood[cluster] = "Relax / Calm Mood"

    else:
        cluster_mood[cluster] = "Chill / Balanced Mood"


def recommend_songs(song_name):

    song_rows = df[df['track_name'] == song_name]

    if song_rows.empty:
        return "Song not found"

    song_cluster = song_rows.iloc[0]['cluster']
    mood = cluster_mood[song_cluster]

    recommendations = df[df['cluster']==song_cluster][['track_name','artist_name']].head(5)

    result = f"Detected Mood: {mood}\n\nRecommended Songs:\n"
    result += recommendations.to_string(index=False)

    return result


song_list = df['track_name'].dropna().unique().tolist()

interface = gr.Interface(
    fn=recommend_songs,
    inputs=gr.Dropdown(choices=song_list, label="Select Song"),
    outputs=gr.Textbox(label="Music Recommendations", lines=10),
    title="Spotify Smart Music Discovery System",
    description="Select a song to detect its mood and get similar song recommendations."
)

interface.launch()

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors

# Emotion-Based Feature Mapping
emotion_profiles = {
    "angry":     [0.85, 0.15, 0.9, 0.75, 0.85, 0.35, 0.88, 1, 5, 0.25],  
    "happy":     [0.9, 0.1, 0.75, 0.6, 0.6, 0.3, 0.9, 1, 7, 0.9],  
    "sad":       [0.25, 0.95, 0.25, 0.2, 0.2, 0.2, 0.4, 0, 2, 0.05],  
    "neutral":   [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1, 4, 0.5]  
}

# Assign Feature Weights
feature_weights = {
    "danceability": 0.7,
    "acousticness": 0.9,  
    "energy": 0.8,        
    "liveness": 0.5,
    "loudness": 0.6,
    "speechiness": 0.5,
    "tempo": 0.7,
    "mode": 0.5,
    "key": 0.3,
    "Valence": 1.0  
}

def recommend_songs(language, emotion):
    """Recommend 10 songs based on emotion and language."""
    if emotion not in emotion_profiles:
        raise ValueError("Invalid emotion! Choose from: angry, happy, sad, neutral")
    
    # Load dataset dynamically
    file_name = f"{language}_songs.csv"
    
    try:
        df = pd.read_csv(file_name)
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset {file_name} not found. Check if the file exists!")

    # Remove unnecessary columns
    drop_cols = ["singer_id", "released_date", "time_signature", "popularity", "Stream", "duration"]
    df = df.drop(columns=[col for col in drop_cols if col in df.columns], errors="ignore")

    # Define numeric features
    features = ["danceability", "acousticness", "energy", "liveness", "loudness", 
                "speechiness", "tempo", "mode", "key", "Valence"]

    # Fill missing values for numeric columns
    df[features] = df[features].apply(lambda x: x.fillna(x.mean()), axis=0)

    # Normalize numerical features
    scaler = MinMaxScaler()
    df[features] = scaler.fit_transform(df[features])

    # Apply feature weighting
    for feature, weight in feature_weights.items():
        df[feature] *= weight

    # Train KNN Model
    knn = NearestNeighbors(n_neighbors=20, metric="euclidean")  
    knn.fit(df[features])

    # Get emotion feature vector
    emotion_vector = np.array(emotion_profiles[emotion]).reshape(1, -1)
    
    # Find 20 nearest songs
    distances, indices = knn.kneighbors(emotion_vector)
    
    # Get song recommendations
    recommendations = df.iloc[indices[0]][["song_name", "singer", "language"]]

    # Shuffle and return a random 10
    return recommendations.sample(10, random_state=np.random.randint(0, 1000))


import streamlit as st
from deepface import DeepFace
import cv2
from PIL import Image
import numpy as np
import requests
import tempfile
import random
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences

# Streamlit page settings
st.set_page_config(page_title="Mood & Weather-Based Music Recommendation", layout="centered")
st.title("🎵 Mood Based Music Recommendation System 🎶")

# Step 1: Emotion & Weather Recognition
st.header("Step 1: Provide Your Mood & Weather Input")
input_type = st.radio("Choose your input method:", ["Upload an Image", "Capture from Camera", "Choose an Emoji", "Select Weather Mood"])

# Function to detect emotion using DeepFace with improved recognition
def detect_emotion(image):
    with st.spinner("Analyzing your mood..."):
        analysis = DeepFace.analyze(image, actions=['emotion'], enforce_detection=True, detector_backend='retinaface')
        dominant_emotion = analysis[0]['dominant_emotion']
        return dominant_emotion

mood = None
weather = None

if input_type == "Upload an Image":
    uploaded_file = st.file_uploader("Upload an image of your face")
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        image_np = np.array(image)
        mood = detect_emotion(image_np)
        st.success(f"Detected Mood: {mood}")

elif input_type == "Capture from Camera":
    captured_image = st.camera_input("Capture an image")
    if captured_image:
        temp_file = tempfile.NamedTemporaryFile(delete=False)
        temp_file.write(captured_image.getbuffer())
        image = cv2.imread(temp_file.name)
        image = cv2.flip(image, 1)  # Mirror the video feed
        st.image(image, caption="Mirrored Captured Image", use_column_width=True, channels="BGR")
        mood = detect_emotion(image)
        st.success(f"Detected Mood: {mood}")

elif input_type == "Choose an Emoji":
    mood = st.selectbox("Select your mood emoji:", ["😊 Happy", "😢 Sad", "😡 Angry", "😌 Relaxed"]).split()[1]
    st.success(f"Selected Mood: {mood}")

elif input_type == "Select Weather Mood":
    weather = st.selectbox("Select the weather mood:", ["Sunny", "Rainy", "Windy", "Stormy"])
    st.success(f"Selected Weather: {weather}")

# Weather-based mood adjustments
if weather:
    if weather == "Sunny":
        weather = mood or random.choice(["mass", "chill"])
    elif weather in ["Stormy", "Windy"]:
        weather = mood or random.choice(["love", "melodious"])
    elif weather == "Rainy":
        weather = mood or "rainy"

# Step 2: Language and Artist Preference
st.header("Step 2: Specify Your Preferences")
language = st.selectbox("Choose your preferred language:", ["Any", "Telugu", "Hindi", "English", "Tamil", "Malayalam"])
artist_preference = st.text_input("Enter your favorite artist (optional):")

# Step 3: BiRNN model for song recommendation
def build_birnn_model(input_dim, output_dim):
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(input_dim=input_dim, output_dim=128, input_length=100),
        tf.keras.layers.Bidirectional(tf.keras.layers.SimpleRNN(64, return_sequences=True)),
        tf.keras.layers.Bidirectional(tf.keras.layers.SimpleRNN(32)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(output_dim, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# Fetch and recommend songs
def fetch_songs_youtube(mood, weather, language, artist):
    api_key = st.secrets["youtube"]["api_key"]
    search_query = f"{mood or ''} {weather or ''} music {language} {artist}".strip()
    api_url = f"https://www.googleapis.com/youtube/v3/search?part=snippet&q={search_query}&type=video&videoCategoryId=10&key={api_key}&maxResults=20"

    try:
        response = requests.get(api_url)
        response.raise_for_status()
        data = response.json()
        video_results = data.get("items", [])
        if not video_results:
            return []

        songs = []
        for item in video_results:
            if item["id"].get("videoId"):
                title = item["snippet"]["title"].lower()
                if all(x not in title for x in ["shorts", "speech", "playlist", "jukebox", "god", "bhakti"]):
                    songs.append({
                        "title": item["snippet"]["title"],
                        "video_url": f"https://www.youtube.com/embed/{item['id']['videoId']}",
                        "channel": item["snippet"]["channelTitle"]
                    })

        unique_songs = {song["title"]: song for song in songs}.values()
        return list(unique_songs)

    except requests.exceptions.HTTPError as http_err:
        st.error(f"HTTP error occurred: {http_err}")
        return []
    except Exception as e:
        st.error(f"An error occurred: {e}")
        return []

# Step 4: Display Recommended Songs
st.header("Step 3: Recommended Songs")
if (mood or weather) and st.button("Get Songs"):
    songs = fetch_songs_youtube(mood, weather, language, artist_preference)
    if songs:
        st.success(f"Top {len(songs)} songs for mood '{mood or 'Not Specified'}' and weather '{weather or 'Not Specified'}':")
        for song in songs:
            st.markdown(f"""
            <div style="margin: 10px 0; background-color: black; padding: 10px; border-radius: 10px; border: 1px solid #ddd;">
                <strong>{song['title']} - {song['channel']}</strong><br>
                <iframe width="560" height="315" src="{song['video_url']}" frameborder="0" allow="accelerometer; autoplay; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.warning("No songs found. Try different inputs.")
else:
    st.info("Please provide mood and/or weather input to get song recommendations.")

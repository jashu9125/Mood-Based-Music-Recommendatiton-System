import streamlit as st
from PIL import Image
import cv2
import numpy as np
import emoji
from recommend import recommend_songs
import tempfile
from deepface import DeepFace
# from emo import predict_emotion
import time
import cv2
import torch
from transformers import ViTForImageClassification, ViTImageProcessor
from PIL import Image


# Main app configuration
st.set_page_config(page_title="Emotion & Weather Detection", layout="wide")

# Sidebar navigation
st.sidebar.title("Navigation")
pages = ["Live Webcam Detection", "Image Upload Detection", "Emoji Input Detection", "Weather Prediction"]
page = st.sidebar.radio("Go to", pages)

deepface_to_emotion = {
    "angry": "angry",
    "disgust": "angry",
    "fear": "neutral",
    "happy": "happy",
    "sad": "sad",
    "surprise": "neutral",
    "neutral": "neutral"
}

model_name = "trpakov/vit-face-expression"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ViTForImageClassification.from_pretrained(model_name).to(device)
processor = ViTImageProcessor.from_pretrained(model_name)


def predict_emotion(frame):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        predicted_class = logits.argmax(-1).item()
    
    return model.config.id2label[predicted_class]


def process_image(image):
    """Detect emotion from an uploaded image using DeepFace."""
    try:
        # Save image temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
            image.save(temp_file.name)
        
        # Analyze emotion using DeepFace
        result = DeepFace.analyze(temp_file.name, actions=['emotion'], enforce_detection=False)

        # Extract the dominant emotion
        detected_emotion = result[0]['dominant_emotion']

        # Map to our defined emotions
        return deepface_to_emotion.get(detected_emotion, "neutral")

    except Exception as e:
        return "Error detecting emotion"

# Function to process emoji (placeholder)
def process_emoji(emoji_input):
    # Add your emoji-based detection logic here
    return f"Emotion from {emoji_input}: Positive"  # Example output

# Function to process weather (placeholder)
def process_weather(weather):
    # Add your weather-based prediction logic here
    return f"Prediction for {weather}: Feeling Sunny"  # Example output

# Page 1: Live Webcam Detection
if page == "Live Webcam Detection":
    st.title("📷 Live Webcam Emotion Detection & Song Recommendation 🎶")
    st.write("Look at your webcam, hold an emotion for 2 seconds, and get song recommendations!")

    # Webcam Start/Stop Checkbox
    run = st.checkbox("Run Webcam")

    # Language Selection
    languages = ["Hindi", "Kannada", "Malayalam", "Tamil", "Telugu"]
    selected_language = st.selectbox("Select a Language", languages)

    FRAME_WINDOW = st.image([])

    if run:
        cap = cv2.VideoCapture(0)
        prev_emotion = None
        emotion_start_time = None

        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Can't access webcam. Please check your camera settings.")
                break

            # Detect emotion from the current frame
            detected_emotion = predict_emotion(frame)

            # Check if emotion is consistent for 2 seconds
            if detected_emotion == prev_emotion:
                if emotion_start_time and (time.time() - emotion_start_time >= 2):
                    st.success(f"🎭 **Final Emotion Captured:** {detected_emotion.capitalize()}")
                    
                    # Stop webcam detection
                    run = False  
                    cap.release()
                    
                    # Get song recommendations
                    songs = recommend_songs(selected_language, detected_emotion)
                    st.write(f"🎶 **Recommended {selected_language} Songs:**")
                    st.dataframe(songs)  # Display recommendations
                    
                    break  # Stop loop after capturing the emotion

            else:
                emotion_start_time = time.time()  # Reset timer
                prev_emotion = detected_emotion

            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(frame, f"Emotion: {detected_emotion.capitalize()}", (30, 50),
                    font, 1, (0, 255, 0), 2, cv2.LINE_AA)

            # Convert frame for display
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            FRAME_WINDOW.image(frame_rgb)
        

        cap.release()
    else:
        st.write("Check the box to start webcam detection")

# Page 2: Image Upload Detection
elif page == "Image Upload Detection":
    # Streamlit Page for Image-Based Emotion Detection
    st.title("📸 Image-Based Emotion Detection & Song Recommendation 🎶")
    st.write("Upload an image, detect emotions, and get song recommendations!")

    # Image Upload Section
    uploaded_file = st.file_uploader("Choose an image", type=['jpg', 'png', 'jpeg'])

    # Language Selection
    languages = ["Hindi", "Kannada", "Malayalam", "Tamil", "Telugu"]
    selected_language = st.selectbox("Select a Language", languages)

    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)

        # Detect Emotion
        detected_emotion = process_image(image)

        if detected_emotion != "Error detecting emotion":
            st.write(f"🎭 **Detected Emotion:** {detected_emotion.capitalize()}")

            # Get Song Recommendations
            songs = recommend_songs(selected_language, detected_emotion)
            st.write(f"🎶 **Recommended {selected_language} Songs:**")
            st.dataframe(songs)  # Display recommendations in table format
        else:
            st.error("Emotion detection failed. Try another image.")

# Page 3: Emoji Input Detection
elif page == "Emoji Input Detection":
    emoji_to_emotion = {
    "angry": ["😡", "😠", "🤬", "👿", "💢"],
    "happy": ["😊", "😁", "😃", "😆", "😍", "🥳", "😇", "👍", "🎉"],
    "sad": ["😢", "😭", "😞", "😔", "😟", "🥺", "💔"],
    "neutral": ["😐", "😑", "🤔", "😶", "🙃"]
}

    def process_emoji(emoji_input):
        """Classify emoji into an emotion category."""
        for emotion, emoji_list in emoji_to_emotion.items():
            if emoji_input in emoji_list:
                return emotion
        return None  # If not found

    # Streamlit Page for Emoji Input
    st.title("🎭 Emoji-based Emotion Detection 🎶")
    st.write("Enter an emoji to detect emotion & get song recommendations!")

    # Emoji Input Field
    emoji_input = st.text_input("Enter an emoji (e.g., 😊👍)", "")

    # Language Selection
    languages = ["Hindi", "Kannada", "Malayalam", "Tamil", "Telugu"]
    selected_language = st.selectbox("Select a Language", languages)

    if emoji_input:
        try:
            # Detect Emotion from Emoji
            detected_emotion = process_emoji(emoji_input)

            if detected_emotion:
                st.write(f"**Detected Emotion:** {detected_emotion.capitalize()} 😃")
                
                # Get Song Recommendations
                songs = recommend_songs(selected_language, detected_emotion)
                st.write(f"**Recommended {selected_language} Songs:** 🎶")
                st.dataframe(songs)  # Display recommendations in table format
            else:
                st.error("❌ Unable to classify the emoji! Try another one.")
        except Exception as e:
            st.error(f"⚠️ Error: {e}")

# Page 4: Weather Prediction
elif page == "Weather Prediction":
        # Weather-to-Emotion Mapping
    weather_to_emotion = {
        "Sunny": "happy",
        "Rainy": "sad",
        "Cloudy": "neutral",
        "Snowy": "sad",
        "Windy": "angry"
    }

    def process_weather(weather_condition):
        """Classify weather into an emotion category."""
        return weather_to_emotion.get(weather_condition, "neutral")  # Default to neutral if not found

    # Streamlit Page for Weather-Based Song Recommendation
    st.title("⛅ Weather-based Emotion & Song Recommendation 🎶")
    st.write("Select a weather condition to predict emotion & get song recommendations!")

    # Weather Input Selection
    weather_options = ["Sunny ☀️", "Rainy 🌧️", "Cloudy ☁️", "Snowy ❄️", "Windy 🌬️"]
    selected_weather = st.selectbox("Select Weather Condition", weather_options)

    # Language Selection
    languages = ["Hindi", "Kannada", "Malayalam", "Tamil", "Telugu"]
    selected_language = st.selectbox("Select a Language", languages)

    if st.button("Predict & Recommend Songs"):
        # Extract plain text weather (remove emoji)
        weather_condition = selected_weather.split(" ")[0]

        # Detect Emotion from Weather
        detected_emotion = process_weather(weather_condition)

        st.write(f"**Detected Emotion:** {detected_emotion.capitalize()} 🎭")

        # Get Song Recommendations
        songs = recommend_songs(selected_language, detected_emotion)
        st.write(f"🎶 **Recommended {selected_language} Songs:**")
        st.dataframe(songs)  # Display recommendations in table format

# Add some styling
st.markdown("""
    <style>
    .stApp {
        background-color: black;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
    }
    .stTextInput>label {
        font-size: 16px;
    }
    </style>
""", unsafe_allow_html=True)

# Footer
st.sidebar.markdown("---")
st.sidebar.write("Built with ❤️ using Streamlit")
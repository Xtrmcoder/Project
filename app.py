import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from flask import Flask, request, jsonify
from flask_cors import CORS
import threading
from collections import Counter

# --- Initialize Flask App and CORS ---
app = Flask(__name__)
CORS(app) # This is crucial for allowing the React client to connect

# --- Load Pre-trained Model and Vectorizer ---
model_lock = threading.Lock()
try:
    with model_lock:
        with open('model.pkl', 'rb') as model_file:
            model = pickle.load(model_file)
        with open('vectorizer.pkl', 'rb') as vectorizer_file:
            vectorizer = pickle.load(vectorizer_file)
except FileNotFoundError:
    print("FATAL ERROR: model.pkl or vectorizer.pkl not found.")
    exit()

# --- Text Preprocessing Function ---
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#','', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

# --- API Endpoint to make predictions ---
@app.route('/predict', methods=['POST'])
def predict():
    if not request.json or 'text' not in request.json:
        return jsonify({'error': 'Missing "text" key'}), 400

    user_text = request.json['text']
    
    with model_lock:
        # Sarcasm Prediction
        cleaned_text = clean_text(user_text)
        vectorized_text = vectorizer.transform([cleaned_text])
        prediction = model.predict(vectorized_text)
        probability = model.predict_proba(vectorized_text)
        
        # Keyword Extraction
        words = [word for word in re.findall(r'\b\w+\b', user_text.lower()) if word not in stop_words]
        top_keywords = [word for word, freq in Counter(words).most_common(5)]

    result_label = 'Sarcastic' if prediction[0] == 1 else 'Not Sarcastic'
    confidence = float(probability[0][prediction[0]])
    
    # Return data without sentiment
    return jsonify({
        'prediction': result_label, 
        'confidence': confidence,
        'keywords': top_keywords
    })

# --- Health Check Route ---
@app.route('/')
def home():
    return "Sarcasm Detection API is running."

# --- Run the App ---
if __name__ == '__main__':
    app.run(debug=True, port=5000)

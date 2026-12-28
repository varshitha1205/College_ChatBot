from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model
import pickle
import json
import random
import re

from nlp import bag_of_words, mostly_known

app = Flask(__name__)

# Messages about self-harm always get the crisis contacts, whatever the model predicts
CRISIS = re.compile(
    r"suicid|self[ -]?harm|\b(kill|hurt|harm|cut)(ing)? (myself|me)\b"
    r"|\b(want|going) to die\b|\bend my life\b", re.IGNORECASE)

# Load model and data
model = load_model('model/chatbot_model.h5')
with open('model/words.pkl', 'rb') as f:
    words = pickle.load(f)
with open('model/labels.pkl', 'rb') as f:
    labels = pickle.load(f)
with open('data/intents.json', encoding='utf-8') as file:
    intents = json.load(file)

# Chatbot prediction function
def predict_intent(text):
    if CRISIS.search(text):
        return "health"
    if not mostly_known(text, words):  # any prediction would be a guess
        return "unknown"
    bag = bag_of_words(text, words)
    prediction = model.predict(np.array([bag]))[0]
    max_index = np.argmax(prediction)
    tag = labels[max_index]
    return tag if prediction[max_index] > 0.7 else "unknown"

def get_response(tag):
    for intent in intents['intents']:
        if intent['tag'] == tag:
            return random.choice(intent['responses'])

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/get_response', methods=['POST'])
def get_chatbot_response():
    user_text = request.form.get('msg', '')
    tag = predict_intent(user_text)
    response = get_response(tag)
    return response

if __name__ == '__main__':
    # Set the environment variable FLASK_DEBUG=1 to enable debug mode locally
    app.run()

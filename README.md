# College Chatbot Project

A web-based chatbot on a sample college website, using TensorFlow, Flask, and other tools.

## Setup
1. Create virtual environment: `py -3.12 -m venv venv`
2. Activate it: `.\venv\Scripts\activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Run app: `python app.py`

A trained model is included. After editing `data/intents.json`, run `python train.py` and restart the app.

## Deployment
- Access at `http://127.0.0.1:5000/`.

## Tools
- TensorFlow: Model training
- Flask: Web server
- NumPy: Numerical operations
- Git: Version control

## Sample data
Harlan Ridge University is made up, and so are its fees, dates and contacts. Bot answers are in `data/intents.json` and the web page is `templates/index.html`, so change both when a detail changes. After changing any `patterns`, run `python train.py`; then restart the app.

from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.datasets import imdb
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi import Request

templates = Jinja2Templates(directory="templates")

VOCAB_SIZE = 10000
MAX_LEN = 200

app = FastAPI()

rnn_model = tf.keras.models.load_model("simple_rnn_model.h5")
lstm_model = tf.keras.models.load_model("lstm_model.h5")

# IMDB word index
word_index = imdb.get_word_index()

# Request body
class Review(BaseModel):
    text: str

# Function to encode review text into integer sequences
def encode_review(text):
    words = text.lower().split()
    encoded = [1] 
    print(f"Index for 'not': {word_index.get('not')}")
    for word in words:
        index = word_index.get(word, 2)
        
        if index + 3 < VOCAB_SIZE:
            encoded.append(index + 3)
        else:
            encoded.append(2)

    return pad_sequences([encoded], maxlen=MAX_LEN, padding="pre", truncating="post")



@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
def predict(review: Review):
    encoded = encode_review(review.text)

    rnn_score = float(rnn_model.predict(encoded)[0][0])
    lstm_score = float(lstm_model.predict(encoded)[0][0])

    rnn_label = "Positive" if rnn_score >= 0.5 else "Negative"
    lstm_label = "Positive" if lstm_score >= 0.5 else "Negative"

    return {
        "rnn_result": {
            "score": round(rnn_score, 4),
            "label": rnn_label
        },
        "lstm_result": {
            "score": round(lstm_score, 4),
            "label": lstm_label
        }
    }
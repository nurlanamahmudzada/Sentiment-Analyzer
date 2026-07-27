import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense, LSTM, Dropout, BatchNormalization, SpatialDropout1D, GlobalMaxPooling1D, Bidirectional
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping

VOCAB_SIZE = 10000
MAX_LEN = 200

def load_and_prepare_data():
    (x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)
    x_train = pad_sequences(x_train, maxlen=MAX_LEN, padding="pre", truncating="post")
    x_test = pad_sequences(x_test, maxlen=MAX_LEN, padding="pre", truncating="post")
    return (x_train, y_train), (x_test, y_test)

def build_simple_rnn():
    model = Sequential([
        Embedding(VOCAB_SIZE, 128, input_length=MAX_LEN),
        SimpleRNN(64, return_sequences=True, dropout=0.2),
        BatchNormalization(),
        SimpleRNN(32, dropout=0.2),
        BatchNormalization(),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid")
    ])
    return model

def build_lstm():
    model = Sequential([
        Embedding(VOCAB_SIZE, 128, input_length=MAX_LEN),
        SpatialDropout1D(0.3),
        Bidirectional(LSTM(64, return_sequences=True, dropout=0.3)),
        Bidirectional(LSTM(32, return_sequences=True, dropout=0.3)),
        GlobalMaxPooling1D(),
        Dense(32, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(1, activation="sigmoid")
    ])
    return model

def train_and_evaluate(model, name, x_train, y_train, x_val, y_val, x_test, y_test):
    print(f"\nTraining {name}...")
    
    lr = 0.0005 if "rnn" in name else 0.001
    
    model.compile(
        loss="binary_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        metrics=["accuracy"]
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    model.fit(
        x_train, y_train,
        epochs=10,
        batch_size=64,
        validation_data=(x_val, y_val),
        callbacks=[early_stop]
    )

    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"{name} Test Accuracy: {test_acc:.4f}")
    model.save(f"{name}.h5")

if __name__ == "__main__":
    (x_train, y_train), (x_test, y_test) = load_and_prepare_data()
    x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.2, random_state=42)

    # RNN
    rnn_model = build_simple_rnn()
    train_and_evaluate(rnn_model, "simple_rnn_model", x_train, y_train, x_val, y_val, x_test, y_test)

    # Advanced LSTM
    lstm_model = build_lstm()
    train_and_evaluate(lstm_model, "lstm_model", x_train, y_train, x_val, y_val, x_test, y_test)
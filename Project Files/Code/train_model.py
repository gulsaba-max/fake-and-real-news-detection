import json
import re
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data"
MODEL_DIR = PROJECT_ROOT / "Models"
RESULT_DIR = PROJECT_ROOT / "Results"
VOCAB_SIZE = 20000
SEQUENCE_LENGTH = 200
EMBEDDING_DIMENSION = 64
MAX_EPOCHS = 4
BATCH_SIZE = 128
RANDOM_SEED = 42


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"^.{0,100}?\(reuters\)\s*-?", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+|pic\.twitter\.com\S+|@\w+", " ", text)
    text = re.sub(r"\b(reuters|featured image|getty images)\b", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(text.split())


def load_dataset():
    fake_path = DATA_DIR / "Fake.csv"
    real_path = DATA_DIR / "True.csv"
    if not fake_path.exists() or not real_path.exists():
        raise FileNotFoundError(
            "Expected Data/Fake.csv and Data/True.csv. "
            "Extract the Kaggle Fake and Real News dataset into the Data folder."
        )

    fake = pd.read_csv(fake_path)
    real = pd.read_csv(real_path)
    source_rows = {"fake": int(len(fake)), "real": int(len(real))}
    required_columns = {"title", "text"}
    if not required_columns.issubset(fake.columns) or not required_columns.issubset(real.columns):
        raise ValueError("Both input CSV files must contain title and text columns.")

    fake["label"] = 0
    real["label"] = 1
    data = pd.concat([fake, real], ignore_index=True)
    data["title"] = data["title"].fillna("").astype(str)
    data["text"] = data["text"].fillna("").astype(str)
    data["article"] = (data["title"] + " " + data["text"]).map(clean_text)
    data = data[data["article"].str.split().str.len() >= 10]
    data = data.drop_duplicates(subset="article").reset_index(drop=True)
    if data["label"].nunique() != 2 or data.empty:
        raise ValueError("The cleaned dataset must contain examples for both labels.")
    data.attrs["source_rows"] = source_rows
    return data


def make_model(core_name, training_text, dropout_rate):
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=VOCAB_SIZE,
        output_mode="int",
        output_sequence_length=SEQUENCE_LENGTH,
        standardize=None,
    )
    vectorizer.adapt(training_text)

    inputs = tf.keras.Input(shape=(), dtype=tf.string, name="article_text")
    token_ids = vectorizer(inputs)
    padding_mask = tf.keras.ops.not_equal(token_ids, 0)
    values = tf.keras.layers.Embedding(
        VOCAB_SIZE,
        EMBEDDING_DIMENSION,
        mask_zero=False,
        name="word_embedding",
    )(token_ids)
    if core_name == "SimpleRNN":
        values = tf.keras.layers.SimpleRNN(64, name="simple_rnn")(
            values,
            mask=padding_mask,
        )
    else:
        values = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(64),
            name="bidirectional_lstm",
        )(values, mask=padding_mask)
    if dropout_rate:
        values = tf.keras.layers.Dropout(dropout_rate, name="dropout")(values)
    values = tf.keras.layers.Dense(32, activation="relu", name="dense_hidden")(values)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="real_probability")(values)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"{core_name}_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training(histories):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for model_name, history in histories.items():
        epochs = range(1, len(history["accuracy"]) + 1)
        axes[0].plot(epochs, history["accuracy"], marker="o", label=f"{model_name} train")
        axes[0].plot(epochs, history["val_accuracy"], marker="o", linestyle="--",
                     label=f"{model_name} validation")
        axes[1].plot(epochs, history["loss"], marker="o", label=f"{model_name} train")
        axes[1].plot(epochs, history["val_loss"], marker="o", linestyle="--",
                     label=f"{model_name} validation")
    axes[0].set_title("Training and validation accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[1].set_title("Training and validation loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Binary cross-entropy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "training_history.png", dpi=160)
    plt.close(fig)


def plot_model_comparison(metrics_by_model):
    metric_names = ("accuracy", "precision", "recall", "f1_score")
    labels = ("Accuracy", "Precision", "Recall", "F1")
    x = np.arange(len(labels))
    width = 0.8 / len(metrics_by_model)
    fig, axis = plt.subplots(figsize=(8, 4.8))
    for index, (model_name, metrics) in enumerate(metrics_by_model.items()):
        values = [metrics[name] for name in metric_names]
        offset = (index - (len(metrics_by_model) - 1) / 2) * width
        bars = axis.bar(x + offset, values, width, label=model_name.replace("_", " "))
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Held-out test score")
    axis.set_title("RNN and BiLSTM test-metric comparison")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)


def main():
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_dataset()
    train_validation, test_data = train_test_split(
        data,
        test_size=0.15,
        random_state=RANDOM_SEED,
        stratify=data["label"],
    )
    train_data, validation_data = train_test_split(
        train_validation,
        test_size=(0.15 / 0.85),
        random_state=RANDOM_SEED,
        stratify=train_validation["label"],
    )

    train_text = train_data["article"].to_numpy(dtype=str)
    validation_text = validation_data["article"].to_numpy(dtype=str)
    test_text = test_data["article"].to_numpy(dtype=str)
    train_labels = train_data["label"].to_numpy(dtype=np.float32)
    validation_labels = validation_data["label"].to_numpy(dtype=np.float32)
    test_labels = test_data["label"].to_numpy(dtype=np.int32)
    train_dataset = tf.data.Dataset.from_tensor_slices(
        (tf.constant(train_text.tolist(), dtype=tf.string), train_labels)
    ).shuffle(
        buffer_size=min(len(train_text), 10000),
        seed=RANDOM_SEED,
        reshuffle_each_iteration=True,
    ).batch(BATCH_SIZE)
    validation_dataset = tf.data.Dataset.from_tensor_slices(
        (tf.constant(validation_text.tolist(), dtype=tf.string), validation_labels)
    ).batch(BATCH_SIZE)
    test_tensor = tf.constant(test_text.tolist(), dtype=tf.string)

    metrics_by_model = {}
    histories = {}
    validation_scores = {}

    model_configurations = (
        ("SimpleRNN", "SimpleRNN", 0.4),
        ("BiLSTM", "BiLSTM", 0.4),
    )
    for model_name, core_name, dropout_rate in model_configurations:
        print(f"\nTraining {model_name}...")
        model = make_model(core_name, train_text, dropout_rate)
        model.summary()
        checkpoint_path = MODEL_DIR / f"{model_name}.keras"
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=1,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=checkpoint_path,
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
            ),
        ]
        start_time = time.perf_counter()
        history = model.fit(
            train_dataset,
            validation_data=validation_dataset,
            epochs=MAX_EPOCHS,
            callbacks=callbacks,
            shuffle=False,
            verbose=2,
        )
        training_seconds = round(time.perf_counter() - start_time, 2)
        histories[model_name] = {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        }
        validation_scores[model_name] = max(history.history["val_accuracy"])

        best_model = tf.keras.models.load_model(checkpoint_path, compile=False)
        probabilities = best_model.predict(
            test_tensor,
            batch_size=BATCH_SIZE,
            verbose=0,
        ).ravel()
        predictions = (probabilities >= 0.5).astype(np.int32)
        metrics_by_model[model_name] = {
            "accuracy": float(accuracy_score(test_labels, predictions)),
            "precision": float(precision_score(test_labels, predictions, zero_division=0)),
            "recall": float(recall_score(test_labels, predictions, zero_division=0)),
            "f1_score": float(f1_score(test_labels, predictions, zero_division=0)),
            "training_seconds": training_seconds,
            "best_validation_accuracy": float(validation_scores[model_name]),
            "best_epoch": int(np.argmax(history.history["val_accuracy"]) + 1),
            "dropout_rate": dropout_rate,
        }
        del best_model, model
        tf.keras.backend.clear_session()

    plot_training(histories)
    plot_model_comparison(metrics_by_model)
    comparison = pd.DataFrame(metrics_by_model).T
    comparison.to_csv(RESULT_DIR / "model_comparison.csv", index_label="model")

    selected_model = max(validation_scores, key=validation_scores.get)
    shutil.copy2(MODEL_DIR / f"{selected_model}.keras", MODEL_DIR / "fake_news_model.keras")
    deployed_model = tf.keras.models.load_model(MODEL_DIR / "fake_news_model.keras", compile=False)
    final_probabilities = deployed_model.predict(
        test_tensor,
        batch_size=BATCH_SIZE,
        verbose=0,
    ).ravel()
    final_predictions = (final_probabilities >= 0.5).astype(np.int32)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix(test_labels, final_predictions),
        display_labels=["Fake", "Real"],
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Test confusion matrix - {selected_model}")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    (RESULT_DIR / "classification_report.txt").write_text(
        classification_report(
            test_labels,
            final_predictions,
            target_names=["Fake", "Real"],
            digits=4,
            zero_division=0,
        ),
        encoding="utf-8",
    )
    train_data[["title", "label"]].sample(
        min(8, len(train_data)),
        random_state=RANDOM_SEED,
    ).to_csv(RESULT_DIR / "dataset_samples.csv", index=False)

    result = {
        "dataset_source": "Kaggle: Fake and Real News Dataset by clmentbisaillon",
        "source_url": "https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset",
        "dataset_rows_after_cleaning": int(len(data)),
        "source_rows": data.attrs["source_rows"],
        "class_counts": {
            "fake": int((data["label"] == 0).sum()),
            "real": int((data["label"] == 1).sum()),
        },
        "split_rows": {
            "training": int(len(train_data)),
            "validation": int(len(validation_data)),
            "testing": int(len(test_data)),
        },
        "split_percentages": {"training": 70, "validation": 15, "testing": 15},
        "selected_model": selected_model,
        "selected_model_test_metrics": metrics_by_model[selected_model],
        "models": metrics_by_model,
        "training_configuration": {
            "vocabulary_limit": VOCAB_SIZE,
            "sequence_length": SEQUENCE_LENGTH,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "batch_size": BATCH_SIZE,
            "maximum_epochs": MAX_EPOCHS,
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "loss": "binary_crossentropy",
            "dropout": 0.4,
            "early_stopping": "val_accuracy, patience=1",
            "random_seed": RANDOM_SEED,
        },
    }
    (MODEL_DIR / "model_metadata.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    (RESULT_DIR / "training_history.json").write_text(
        json.dumps(histories, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

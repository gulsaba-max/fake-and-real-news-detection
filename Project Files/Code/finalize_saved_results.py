import json
import shutil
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

try:
    from .train_model import (
        BATCH_SIZE,
        EMBEDDING_DIMENSION,
        MAX_EPOCHS,
        RANDOM_SEED,
        SEQUENCE_LENGTH,
        VOCAB_SIZE,
        load_dataset,
        plot_model_comparison,
        plot_training,
    )
except ImportError:
    from train_model import (
        BATCH_SIZE,
        EMBEDDING_DIMENSION,
        MAX_EPOCHS,
        RANDOM_SEED,
        SEQUENCE_LENGTH,
        VOCAB_SIZE,
        load_dataset,
        plot_model_comparison,
        plot_training,
    )


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "Models"
RESULT_DIR = PROJECT_ROOT / "Results"
MODEL_NAMES = ("SimpleRNN", "BiLSTM")


def main():
    history_path = RESULT_DIR / "training_history.json"
    if not history_path.exists():
        raise FileNotFoundError("Expected recorded epoch metrics in Results/training_history.json.")
    histories = json.loads(history_path.read_text(encoding="utf-8"))
    if any(name not in histories for name in MODEL_NAMES):
        raise ValueError("Training history must include both SimpleRNN and BiLSTM.")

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
    test_tensor = tf.constant(test_data["article"].tolist(), dtype=tf.string)
    test_labels = test_data["label"].to_numpy(dtype=np.int32)

    metrics_by_model = {}
    validation_scores = {}
    for model_name in MODEL_NAMES:
        model_path = MODEL_DIR / f"{model_name}.keras"
        if not model_path.exists():
            raise FileNotFoundError(f"Trained model checkpoint is missing: {model_path}")
        model_history = histories[model_name]
        validation_scores[model_name] = max(model_history["val_accuracy"])
        model = tf.keras.models.load_model(model_path, compile=False)
        probabilities = model.predict(test_tensor, batch_size=BATCH_SIZE, verbose=0).ravel()
        predictions = (probabilities >= 0.5).astype(np.int32)
        metrics_by_model[model_name] = {
            "accuracy": float(accuracy_score(test_labels, predictions)),
            "precision": float(precision_score(test_labels, predictions, zero_division=0)),
            "recall": float(recall_score(test_labels, predictions, zero_division=0)),
            "f1_score": float(f1_score(test_labels, predictions, zero_division=0)),
            "training_seconds": None,
            "best_validation_accuracy": float(validation_scores[model_name]),
            "best_epoch": int(np.argmax(model_history["val_accuracy"]) + 1),
            "dropout_rate": 0.4,
        }
        del model
        tf.keras.backend.clear_session()

    plot_training(histories)
    plot_model_comparison(metrics_by_model)
    pd.DataFrame(metrics_by_model).T.to_csv(
        RESULT_DIR / "model_comparison.csv",
        index_label="model",
    )

    selected_model = max(validation_scores, key=validation_scores.get)
    shutil.copy2(MODEL_DIR / f"{selected_model}.keras", MODEL_DIR / "fake_news_model.keras")
    selected = tf.keras.models.load_model(
        MODEL_DIR / "fake_news_model.keras",
        compile=False,
    )
    final_predictions = (
        selected.predict(test_tensor, batch_size=BATCH_SIZE, verbose=0).ravel() >= 0.5
    ).astype(np.int32)

    fig, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix(test_labels, final_predictions),
        display_labels=["Fake", "Real"],
    ).plot(ax=axis, cmap="Blues", colorbar=False)
    axis.set_title(f"Test confusion matrix - {selected_model}")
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

    metadata = {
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
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

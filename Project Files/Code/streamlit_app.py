import json
from pathlib import Path

import pandas as pd
import streamlit as st
import tensorflow as tf

if __package__:
    from .train_model import clean_text
else:
    from train_model import clean_text


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "Models" / "fake_news_model.keras"
METADATA_PATH = PROJECT_ROOT / "Models" / "model_metadata.json"
RESULTS_DIR = PROJECT_ROOT / "Results"

st.set_page_config(
    page_title="Fake News Detection",
    page_icon=":newspaper:",
    layout="wide",
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "The trained Keras model is missing. Run Code/train_model.py first."
        )
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def load_metadata():
    if not METADATA_PATH.exists():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


metadata = load_metadata()
st.title("Fake News Detection System")
st.write(
    "An RNN/LSTM text classifier that estimates whether an article resembles "
    "the labelled fake or real examples in its training dataset."
)
st.warning(
    "This is a research classifier, not a fact checker. A prediction does not "
    "establish whether an article or its claims are true."
)

check_tab, dataset_tab, evaluation_tab = st.tabs(
    ["Classify an article", "Dataset and model", "Evaluation"]
)

with check_tab:
    article = st.text_area(
        "News headline and article body",
        height=250,
        placeholder="Paste an English news headline and article...",
    )
    analyze = st.button("Analyze article", type="primary")

    if analyze:
        cleaned = clean_text(article)
        if len(cleaned.split()) < 30:
            st.warning("Enter at least 30 words containing English text.")
        else:
            try:
                model = load_model()
                probability_real = float(
                    model.predict(
                        tf.constant([cleaned], dtype=tf.string),
                        verbose=0,
                    ).reshape(-1)[0]
                )
                probability_fake = 1.0 - probability_real
                if probability_real >= 0.5:
                    st.success(
                        f"Model prediction: REAL-style text "
                        f"({probability_real:.1%} model score)"
                    )
                    st.progress(probability_real)
                else:
                    st.error(
                        f"Model prediction: FAKE-style text "
                        f"({probability_fake:.1%} model score)"
                    )
                    st.progress(probability_fake)
                st.caption(
                    f"Model scores - Real: {probability_real:.4f}; "
                    f"Fake: {probability_fake:.4f}. These scores are not "
                    "fact-verification probabilities."
                )
            except (OSError, ValueError, RuntimeError) as exc:
                st.error(f"The article could not be analyzed: {exc}")

with dataset_tab:
    st.subheader("Dataset")
    st.markdown(
        """
        **Source:** [Fake and Real News Dataset on Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

        The `Fake.csv` and `True.csv` files contain article titles, article
        bodies, subject categories and dates. The title and body are combined
        as the model input; labels are assigned from the source file (fake = 0,
        real = 1). The source data is mostly US political news from 2016-2017.
        """
    )
    if metadata:
        counts = metadata["class_counts"]
        st.write(
            f"Cleaned records: **{metadata['dataset_rows_after_cleaning']:,}** "
            f"(fake: {counts['fake']:,}; real: {counts['real']:,})."
        )
        st.write(f"Data split: {metadata['split_rows']}.")
    st.subheader("Model")
    st.write(
        "Keras TextVectorization (20,000-token vocabulary, sequence length 200) "
        "→ 64-dimensional embedding → recurrent layer → optional 0.4 dropout "
        "→ 32-unit ReLU dense layer → one sigmoid output. Experiments compare "
        "SimpleRNN and BiLSTM with the same dropout and training configuration."
    )
    if metadata:
        selected = metadata["selected_model"]
        selected_dropout = metadata["models"][selected]["dropout_rate"]
        st.write(
            f"Selected model: **{selected}** "
            f"(dropout: {selected_dropout:.1f})."
        )
    sample_path = RESULTS_DIR / "dataset_samples.csv"
    if sample_path.exists():
        st.subheader("Training-set sample records")
        st.dataframe(
            pd.read_csv(sample_path),
            use_container_width=True,
            hide_index=True,
        )

with evaluation_tab:
    st.subheader("Held-out test results")
    if metadata:
        selected = metadata["selected_model"]
        score = metadata["selected_model_test_metrics"]
        st.write(f"Model selected using validation accuracy: **{selected}**")
        columns = st.columns(4)
        for column, key, label in zip(
            columns,
            ("accuracy", "precision", "recall", "f1_score"),
            ("Accuracy", "Precision", "Recall", "F1 score"),
        ):
            column.metric(label, f"{score[key]:.2%}")
        st.dataframe(pd.DataFrame(metadata["models"]).T, use_container_width=True)
        for image_name in (
            "training_history.png",
            "model_comparison.png",
            "confusion_matrix.png",
        ):
            image_path = RESULTS_DIR / image_name
            if image_path.exists():
                st.image(str(image_path), caption=image_name.replace("_", " "))
    else:
        st.info("Train the models to generate evaluation metrics and graphs.")

st.caption(
    "For educational use only. Check important claims against independent, "
    "reputable sources."
)

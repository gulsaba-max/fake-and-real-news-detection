import csv
import json
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT.parent / "Reports"
MODEL_DIR = PROJECT_ROOT / "Models"
RESULTS_DIR = PROJECT_ROOT / "Results"
OUTPUT_PATH = REPORTS_DIR / "CSC342_Fake_News_Detection_Report.pdf"
SCREENSHOT_PATH = PROJECT_ROOT / "Screenshots" / "local_app.png"
GITHUB_REPOSITORY_URL = "https://github.com/malaikaahmad9998-rgb/fake-and-real-news-dection"


def paragraph(text, style):
    return Paragraph(text, style)


def section(story, number, title, text, styles):
    story.append(paragraph(f"{number:02d}. {escape(title)}", styles["SectionHeading"]))
    story.append(paragraph(escape(text).replace("\n", "<br/>"), styles["BodyText"]))
    story.append(Spacer(1, 8))


def metric_table(rows, widths=None):
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#18324b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#aab7c4")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f7")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def add_image(story, path, caption, styles, max_width=6.4 * inch, max_height=4.8 * inch):
    if not path.exists():
        return
    image = Image(str(path))
    scale = min(max_width / image.imageWidth, max_height / image.imageHeight, 1)
    image.drawWidth = image.imageWidth * scale
    image.drawHeight = image.imageHeight * scale
    story.extend([image, paragraph(escape(caption), styles["Caption"]), Spacer(1, 10)])


def build_report():
    metadata_path = MODEL_DIR / "model_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError("Run Code/train_model.py before building the final report.")
    if not SCREENSHOT_PATH.exists():
        raise FileNotFoundError(
            "Capture the working local Streamlit app at Screenshots/local_app.png first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    selected = metadata["selected_model"]
    score = metadata["selected_model_test_metrics"]
    counts = metadata["class_counts"]
    split = metadata["split_rows"]
    cfg = metadata["training_configuration"]
    source_url = metadata["source_url"]
    simple_rnn = metadata["models"]["SimpleRNN"]
    bilstm = metadata["models"]["BiLSTM"]
    validation_delta = bilstm["best_validation_accuracy"] - simple_rnn["best_validation_accuracy"]
    f1_delta = bilstm["f1_score"] - simple_rnn["f1_score"]
    architecture_improvement = (
        f"Compared with SimpleRNN, the bidirectional LSTM changed best validation "
        f"accuracy by {validation_delta:+.2%} and held-out test F1 by {f1_delta:+.2%}. "
        "Both configurations used the same dropout and early-stopping policy."
    )

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=30,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#18324b"),
            spaceAfter=18,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=colors.HexColor("#18324b"),
            spaceBefore=8,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Caption",
            parent=styles["BodyText"],
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#536273"),
            alignment=TA_CENTER,
        )
    )

    story = [
        Spacer(1, 1.2 * inch),
        paragraph("01. TITLE PAGE", styles["SectionHeading"]),
        paragraph("FAKE NEWS DETECTION", styles["CoverTitle"]),
        paragraph("RNN and Bidirectional LSTM Text Classification", styles["Heading1"]),
        Spacer(1, 0.5 * inch),
        paragraph("CSC-342(L): Artificial Neural Networks and Deep Learning", styles["BodyText"]),
        paragraph("Program: BS Artificial Intelligence | Project type: Individual", styles["BodyText"]),
        paragraph("Student: Malaika Ahmad | Registration No.: 15568", styles["BodyText"]),
        paragraph("Course Instructor / Lab Engineer: Muhammad Salman", styles["BodyText"]),
        paragraph(
            "Assigned project category: RNN / LSTM Text Classification "
            "(confirmed by the student).",
            styles["BodyText"],
        ),
        paragraph("Report date: " + date.today().isoformat(), styles["BodyText"]),
        Spacer(1, 0.4 * inch),
        paragraph(
            "Final project report. Results in this document are read from the recorded "
            "training and held-out test outputs; this model classifies dataset style and "
            "does not establish the truth of a claim.",
            styles["BodyText"],
        ),
        PageBreak(),
    ]

    sections = [
        ("Abstract", f"This project trains and compares a SimpleRNN and a Bidirectional LSTM to classify news-article text as fake-style or real-style. The selected model, {selected}, achieved {score['accuracy']:.2%} test accuracy and {score['f1_score']:.2%} test F1 on a stratified, held-out test split."),
        ("Introduction", "This individual CSC-342(L) project builds a TensorFlow/Keras recurrent text classifier and Streamlit interface. The student confirmed the RNN/LSTM fake-news classification category. Recurrent networks process token sequences; a bidirectional LSTM also uses context in reverse sequence order."),
        ("Problem Statement", "News articles can be difficult to assess quickly. This project tests whether recurrent neural networks can learn patterns associated with the source dataset labels. It is an educational classification exercise and not an independent verification of the factual claims in an article."),
        ("Project Objectives", "Combine an article title and body; prepare a reproducible labelled corpus; use a stratified 70/15/15 training, validation, and test split; compare two recurrent architectures; report standard held-out metrics; and expose the selected model through a local web application."),
        ("Dataset Description and Source", f"The Fake and Real News Dataset by clmentbisaillon on Kaggle contains title, text, subject, and date. The supplied files contained {metadata['source_rows']['fake']:,} rows in Fake.csv and {metadata['source_rows']['real']:,} rows in True.csv. After cleaning and exact-text deduplication, {metadata['dataset_rows_after_cleaning']:,} records remained: {counts['fake']:,} fake and {counts['real']:,} real. The shared title/body text fields and two source labels suit a supervised binary text-classification experiment and provide enough records for separate training, validation, and test subsets. Source: {source_url}"),
        ("Data Preprocessing", "Missing titles and bodies are replaced with empty strings. Titles and bodies are joined, lowercased, URLs and selected source artifacts are removed, and text is restricted to English alphabetic tokens. Records with fewer than ten cleaned words and duplicate combined articles are excluded. Labels come from the source file (fake = 0; real = 1). The vocabulary is adapted on training text only."),
        ("Proposed Model Architecture", f"TextVectorization (vocabulary limit {cfg['vocabulary_limit']:,}; sequence length {cfg['sequence_length']}) feeds a {cfg['embedding_dimension']}-dimensional embedding and either SimpleRNN(64) or Bidirectional(LSTM(64)). Both configurations use 0.4 dropout and end with Dense(32, ReLU) and a one-unit sigmoid output. The vectorizer is saved inside each Keras model for consistent inference."),
        ("Model Implementation", "The implementation is in Code/train_model.py. It loads and validates the two CSV files, cleans and deduplicates combined title/body text, makes stratified splits, adapts the Keras vectorizer on training text, compares SimpleRNN and BiLSTM, saves the best validation checkpoints, and produces test metrics, graphs, and metadata. Code/streamlit_app.py loads the selected .keras model; app.py is the Streamlit entry point."),
        ("Training and Configuration", f"Both configurations use Adam (learning rate {cfg['learning_rate']}), binary cross-entropy, batch size {cfg['batch_size']}, dropout 0.4, and validation-accuracy checkpointing with early stopping configured. The stratified split contains {split['training']:,} training, {split['validation']:,} validation, and {split['testing']:,} test articles (70/15/15). Random seed: {cfg['random_seed']}. The test set is kept out of training and model selection. SimpleRNN completed three epochs; BiLSTM completed three epochs and its best checkpoint is from epoch 2. A separate no-dropout run did not complete and is excluded."),
        ("Model Improvement Techniques", f"The baseline SimpleRNN was improved by replacing its recurrent layer with a bidirectional LSTM, allowing sequence context to be processed in both directions. Dropout (0.4) regularizes both configurations, and early stopping monitors validation accuracy with patience 1 and restores the best weights. {architecture_improvement}"),
        ("Experimental Results", "The plotted history includes all completed epochs. The BiLSTM checkpoint at epoch 2 was retained because its third epoch had lower validation accuracy. Training wall-clock durations were not retained, so the results table marks them as unavailable. Best validation accuracy is reported alongside held-out test results; the test set is used only for final evaluation."),
        ("Model Comparison", "SimpleRNN and BiLSTM use the same cleaned dataset, split, vectorization limit, embedding, optimizer, dropout, and stopping policy. The comparison table and plot show the measured scores. The deployed model is selected using best validation accuracy; test metrics are reported afterward."),
        ("Evaluation Metrics and Discussion", f"Accuracy is the share of correct test predictions. Precision measures the proportion of predicted-real examples that are real; recall measures the proportion of real examples retrieved; F1 is their harmonic mean. Real is the positive class and the sigmoid threshold is 0.5. The selected model ({selected}) achieved test accuracy {score['accuracy']:.2%}, precision {score['precision']:.2%}, recall {score['recall']:.2%}, and F1 {score['f1_score']:.2%}. The confusion matrix and classification report below use the same held-out predictions."),
        ("Streamlit Application Screenshots", "The local Streamlit app accepts article text, applies the training cleaner, runs the saved model, and displays its score with a clear warning that it is not a fact checker. It also exposes dataset/model details and evaluation information. Run `streamlit run app.py` from the project root and open http://localhost:8501. The screenshot below records the working local interface."),
        ("GitHub Repository Link", f'Student-provided repository: <link href="{GITHUB_REPOSITORY_URL}" color="blue">{GITHUB_REPOSITORY_URL}</link>. Push the completed project to this repository before submission and verify that the uploaded files are visible.'),
        ("Live Deployment Link", "Not deployed. Streamlit Community Cloud requires a GitHub repository and the student's authorization. The local address http://localhost:8501 is not publicly accessible and is not represented as a live deployment."),
        ("Conclusion", f"The project implements the requested RNN/LSTM text-classification workflow, compares SimpleRNN and Bidirectional LSTM, saves a validation-selected Keras model, and connects it to a local Streamlit app. The selected model is {selected}; its held-out test results are summarized above. Dataset labels measure resemblance to this source corpus, not factual truth."),
        ("Limitations and Future Improvements", "The source data is concentrated in US political news from 2016-2017 and may contain source artifacts that make labels easier to learn than factual reliability. Exact-text deduplication does not guarantee publisher-level or temporal separation. Future work should evaluate publisher- or time-separated splits, add independently verified and more diverse sources, test out-of-domain examples, and calibrate confidence. Predictions can be wrong and must not be used as evidence that an article is true or false."),
        ("References", f"1. CSC-342 Final Term Project Instructions, supplied course handout. 2. clmentbisaillon, Fake and Real News Dataset, Kaggle: {source_url}. 3. TensorFlow/Keras API documentation: https://www.tensorflow.org/api_docs/python/tf/keras. 4. scikit-learn model evaluation documentation: https://scikit-learn.org/stable/modules/model_evaluation.html."),
    ]

    for number, (title, text) in enumerate(sections, start=2):
        section(story, number, title, text, styles)
        if number in (5, 9, 12, 15, 18):
            story.append(PageBreak())
        if number == 6:
            sample_path = RESULTS_DIR / "dataset_samples.csv"
            with sample_path.open(encoding="utf-8", newline="") as sample_file:
                samples = list(csv.DictReader(sample_file))
            sample_rows = [["Training-set sample title", "Source label"]]
            for sample in samples[:8]:
                sample_rows.append(
                    [
                        Paragraph(escape(sample["title"][:180]), styles["BodyText"]),
                        "Fake" if int(sample["label"]) == 0 else "Real",
                    ]
                )
            story.append(metric_table(sample_rows, widths=[5.7 * inch, 1.0 * inch]))
            story.append(
                paragraph(
                    "Table 1. Example titles sampled from the training split; labels are inherited from the source CSV.",
                    styles["Caption"],
                )
            )
        if number == 12:
            add_image(
                story,
                RESULTS_DIR / "training_history.png",
                "Figure 1. Training and validation accuracy/loss by epoch.",
                styles,
            )
        if number == 13:
            models = metadata["models"]
            rows = [
                [
                    "Configuration",
                    "Dropout",
                    "Val acc.",
                    "Test acc.",
                    "Precision",
                    "Recall",
                    "F1",
                    "Train s",
                ]
            ]
            for name in ("SimpleRNN", "BiLSTM"):
                item = models[name]
                rows.append(
                    [
                        name.replace("_", " "),
                        f"{item['dropout_rate']:.1f}",
                        f"{item['best_validation_accuracy']:.2%}",
                        f"{item['accuracy']:.2%}",
                        f"{item['precision']:.2%}",
                        f"{item['recall']:.2%}",
                        f"{item['f1_score']:.2%}",
                        (
                            f"{item['training_seconds']:.1f}"
                            if item.get("training_seconds") is not None
                            else "n/a"
                        ),
                    ]
                )
            story.append(metric_table(rows))
            add_image(
                story,
                RESULTS_DIR / "model_comparison.png",
                "Figure 2. Held-out test metrics for all three model configurations.",
                styles,
            )
        if number == 14:
            add_image(
                story,
                RESULTS_DIR / "confusion_matrix.png",
                f"Figure 3. Confusion matrix for the selected {selected} model on the test split.",
                styles,
            )
            report_path = RESULTS_DIR / "classification_report.txt"
            if report_path.exists():
                story.append(paragraph("Classification report", styles["Heading3"]))
                story.append(
                    paragraph(
                        "<font name='Courier' size='8'>"
                        + escape(report_path.read_text(encoding="utf-8")).replace("\n", "<br/>")
                        + "</font>",
                        styles["BodyText"],
                    )
                )
        if number == 15:
            add_image(story, SCREENSHOT_PATH, "Figure 4. Local Streamlit application evidence.", styles)
        if number == 10:
            story.extend(
                [
                    paragraph("Training configuration summary", styles["Heading3"]),
                    metric_table(
                        [
                            ["Setting", "Value"],
                            ["Vocabulary / sequence", f"{cfg['vocabulary_limit']:,} / {cfg['sequence_length']}"],
                            ["Embedding / batch size", f"{cfg['embedding_dimension']} / {cfg['batch_size']}"],
                            ["Epoch limit / stopping", f"{cfg['maximum_epochs']} / {cfg['early_stopping']}"],
                            ["Optimizer / loss", f"{cfg['optimizer']} / {cfg['loss']}"],
                        ],
                        widths=[2.0 * inch, 4.5 * inch],
                    ),
                ]
            )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#536273"))
        canvas.drawString(0.7 * inch, 0.45 * inch, "CSC-342(L) | Fake News Detection")
        canvas.drawRightString(7.8 * inch, 0.45 * inch, f"Page {document.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(OUTPUT_PATH),
        pagesize=letter,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="CSC-342 Fake News Detection Final Project Report",
        author="Malaika Ahmad",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Created {OUTPUT_PATH}")


if __name__ == "__main__":
    build_report()

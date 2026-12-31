# CSC-342 Fake News Detection

The repository keeps the application and code separate from the course report:

- [`Project Files/`](Project%20Files/README.md) contains the Streamlit app, Python source, trained BiLSTM model, results, and dataset instructions.
- [`Reports/`](Reports/CSC342_Fake_News_Detection_Report.pdf) contains the final course report PDF.

## Run locally

From `Project Files/`, install the dependencies and start the app:

```powershell
python -m pip install -r ..\requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`. The trained model is included. Raw Kaggle CSV files are intentionally not committed; download `Fake.csv` and `True.csv` and place them in `Project Files/Data/` only if you want to retrain.

The model classifies text patterns learned from the dataset labels; it is not a fact checker.

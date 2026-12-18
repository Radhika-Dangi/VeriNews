# Fake News Detection Using NLP (Hindi + English)

A beginner-friendly VS Code starter project for a bilingual fake-news text classifier.

## Important
This ZIP is a **project starter**, not a trained or validated fake-news detector. It does not include third-party datasets or a pretrained model. Add a properly sourced dataset, train the model, and evaluate it before using the interface. A model prediction is not proof that a news story is true or false.

## 1. Open in VS Code
Extract the ZIP, then open the `Fake-News-Detection` folder in VS Code.

## 2. Create and activate a virtual environment (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

## 3. Install libraries
```powershell
pip install -r requirements.txt
```

## 4. Prepare your dataset
Create `dataset/combined_news.csv` with these columns:

| text | label | language |
|---|---|---|
| News article text... | fake | en |
| समाचार का पूरा पाठ... | real | hi |

Allowed labels: `fake`, `real`  
Language values: `en`, `hi`

Use a reliable, legally usable dataset. Keep source information and document how labels were assigned. Avoid mixing datasets with incompatible label meanings.

## 5. Train the model
```powershell
python src/train_model.py
```
The trained pipeline will be saved to `models/fake_news_pipeline.joblib`.

## 6. Run the Streamlit app
```powershell
streamlit run app.py
```

## Project structure
```text
Fake-News-Detection/
├── dataset/
├── models/
├── src/
│   ├── __init__.py
│   ├── data_check.py
│   ├── preprocessing.py
│   └── train_model.py
├── app.py
├── requirements.txt
└── README.md
```

## Evaluation
The training script prints accuracy, precision, recall, F1-score, and a classification report. Check performance separately for Hindi and English as well; a combined score can hide language-specific weaknesses.

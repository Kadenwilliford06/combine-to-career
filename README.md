# Combine to Career

Predicts whether a drafted NFL player starts 7+ games in his first 2 seasons, using only combine data. Trains on the 2023 class and tests on the 2024 class.

> **`player_play.csv` is not in this repo.** It's ~147 MB, which is over GitHub's 100 MB limit. Put it in this folder before running the notebook.

## Files

| File | Description |
|---|---|
| `ChillersFinal12_10.ipynb` | Main notebook: builds the label, trains and compares the models, and saves `model.pkl` |
| `app.py` | Streamlit demo that predicts success from a prospect's combine numbers |
| `model.pkl` | Trained logistic regression and its preprocessing steps (created by the notebook) |
| `players.csv` | Draft info for 510 players |
| `combine_results.csv` | Combine measurements and NGS scores for the same players |
| `player_play.csv` | Play-by-play participation data, used to count starts *(not included)* |

## Run the notebook

**Colab:** upload the notebook and the 3 CSVs, then choose **Runtime → Run all**. The last cell downloads `model.pkl`.

**Local:**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook ChillersFinal12_10.ipynb   # then Kernel → Restart & Run All
```

## Run the app

Needs `model.pkl` in this folder.
```bash
pip install streamlit pandas numpy scikit-learn
streamlit run app.py   # opens http://localhost:8501
```
Use the same scikit-learn version to create and load `model.pkl`. If loading fails, rerun the notebook locally.

## Results (2024 test class)

| Model | Accuracy | F1 |
|---|---|---|
| Majority baseline | 0.61 | 0.00 |
| Random baseline | 0.52 | 0.44 |
| **Logistic regression (final)** | **0.73** | **0.66** |
| Random forest | 0.72 | 0.57 |
| Elastic net | 0.71 | 0.61 |
| Draft pick only | 0.81 | 0.77 |

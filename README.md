# Combine to Career

This project predicts whether a drafted NFL player starts 7 or more games in his first two seasons, using only combine data. It trains on the 2023 draft class and tests on the 2024 class.

Note: player_play.csv is not included in this repo. It is about 147 MB, which is over GitHub's 100 MB file limit. Put it in this folder before running the notebook.

Link to the data: https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data

Files:
1. ChillersFinal12_10.ipynb - This was our main notebook. It cleans and transforms the data, trains and compares the models, and saves the best one to model.pkl
2. model.pkl - This holds our trained logistic regression model
3. app.py - This is our interactive demo, which uses streamlit
4. players.csv - has draft info for 510 NFL players
5. combine_results.csv - has NFL Combine measurements and NGS scores for the same players
6. player_play.csv - has play-by-play participation data, used to count starts. It is not included.

Running the notebook:

(1) In Colab, upload the notebook and the three CSV files, then choose Runtime, then Run all. The last cell downloads model.pkl.

(2) To run locally, install the dependencies with pip install pandas numpy matplotlib seaborn scikit-learn jupyter. Then open the notebook with Jupyter Notebook ChillersFinal12_10.ipynb and choose Kernel, then Restart and Run All.

Running the app:

(1) The app needs model.pkl in this folder. Install the dependencies with pip install streamlit pandas numpy scikit-learn, then start it with streamlit run app.py. It opens at http://localhost:8501.


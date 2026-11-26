# NBA Win Predictor

A CISC 483 project that estimates the probability of the home team winning an NBA game. It uses historical game data to compare logistic regression and a PyTorch neural network, then compares model probabilities with odds from DraftKings, FanDuel, and Kalshi.

**Team:** Donald Lafferty, John Wisniewski, Tito Olubakinde

## Data and features

The dataset includes NBA regular season games from the 2019–20 through 2024–25 seasons, collected using `nba_api`.

Features include rolling win percentage, net rating, rest days, and season win percentage. Each game's features use only information available before that game.

The 2024–25 season is reserved for testing. Earlier seasons are used for training and validation.

## Project files

`01_fetch_data.py` collects game data and saves it to `data/raw_games.csv`.

`02_build_features.py` calculates the features for each game and saves them to `data/features.csv`.

`03_train_models.py` trains both models, saves them in `models/`, and generates `training_curve.png` for the neural network.

`04_evaluate.py` evaluates both models and a naive baseline on the 2024–25 season. It reports log loss, Brier score, AUC, and accuracy, and saves the results to `results.csv`.

`05_predict.py` predicts the home team's win probability for a matchup.

`nn_model.py` defines the neural network used by the training, evaluation, and prediction scripts.

## Setup

With Python installed, create a virtual environment and install the dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Training and evaluation

Run these scripts in order:

```bash
python 01_fetch_data.py
python 02_build_features.py
python 03_train_models.py
python 04_evaluate.py
```

The trained models are saved as `models/logistic_regression.joblib` and `models/neural_net.pt`. The neural network's training curve is saved as `training_curve.png`.

## Predict a matchup

Use NBA team abbreviations to specify the home and away teams:

```bash
python 05_predict.py --home BOS --away LAL
```

To choose a model explicitly:

```bash
python 05_predict.py --home DEN --away GSW --model logistic_regression
python 05_predict.py --home BOS --away LAL --model neural_net
```

## Models

### Logistic regression

The logistic regression model provides an interpretable baseline. It uses the LBFGS solver, with `max_iter` controlling the maximum number of optimization iterations.

### Neural network

The PyTorch model has 12 input features, hidden layers with 32 and 16 neurons, and one output. It uses ReLU activations and dropout with a rate of 0.2.

Training uses binary cross entropy loss and the Adam optimizer, with a learning rate of 0.001 and a batch size of 64. The training data is split into 85% for training and 15% for validation.

The model trains for up to 80 epochs. Early stopping ends training if validation loss does not improve for 12 consecutive epochs, and the best weights are restored before saving.

## Evaluation

Log loss is the primary metric because the goal is to predict win probabilities. Brier score, AUC, and accuracy provide additional ways to compare both models with the naive baseline.

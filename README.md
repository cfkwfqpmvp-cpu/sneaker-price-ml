# Machine Learning Price Modelling in an Illiquid Secondary Market

This project explores price formation in an illiquid secondary market
(sneaker reselling) using machine learning. I simulate a noisy market
environment with demand shocks and limited liquidity, then train and
evaluate a regression model to understand how well prices can be modelled
under these conditions.

The focus is on **market structure, evaluation, and model limitations**,
not on deploying a trading system or application.

---

## Motivation

Secondary markets such as sneaker reselling share characteristics with
crypto and other alternative assets:
- Thin liquidity
- Noisy price discovery
- Demand- and hype-driven volatility

This project treats sneaker resale prices as a proxy for studying how
machine learning performs in imperfect, regime-driven markets.

---

## Project Structure

- `data_preparation.py`  
  Generates and preprocesses a synthetic sneaker resale dataset,
  encoding demand, scarcity, and noise typical of illiquid markets.

- `model.py`  
  Trains and evaluates a machine-learning regression model to predict
  resale prices, reporting standard performance metrics.

- `sneakers.csv`  
  The generated dataset used for modelling.

---

## Data

The dataset is synthetically generated to reflect realistic market
behaviour rather than scraped from a live source. This allows controlled
experimentation while preserving key economic characteristics such as
volatility and demand shocks.

Each run of the data preparation script produces a consistent dataset
structure suitable for downstream modelling.

---

## Methodology

- Feature preparation from simulated market variables
- Train–test split for out-of-sample evaluation
- Machine learning regression using a neural network (MLPRegressor)
- Performance evaluation using:
  - Mean Absolute Error (MAE)
  - Root Mean Squared Error (RMSE)
  - R² (variance explained)

For reproducibility, the train–test split and model initialisation use
fixed random seeds.

---

## Results

On a dataset of 5,000 observations, the model achieves:

- MAE ≈ 20  
- RMSE ≈ 25  
- R² ≈ 0.83  

These results indicate that nonlinear models can capture a significant
portion of price variation while still exhibiting meaningful errors
during volatile or noisy periods.

---

## Interpretation and Limitations

The project demonstrates that machine learning can model price dynamics
reasonably well in illiquid markets, but performance is sensitive to noise
and regime changes.

This is a research exercise, not a trading strategy:
- No transaction costs or execution constraints are modelled
- No claims of profitability or alpha are made
- Results are intended for analytical insight rather than deployment

---

## How to Run

From the project directory:

```bash
python data_preparation.py
python model.py





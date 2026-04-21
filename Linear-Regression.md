---
title: "Linear Regression"
tags:
  - ml-fundamentals
  - regression
  - supervised-learning
date: 2026-04-21
related:
  - "[[Logistic-Regression]]"
  - "[[Gradient-Descent]]"
  - "[[Feature-Scaling]]"
  - "[[Neural-Networks]]"
source-count: 3
---

# Linear Regression

## What it is

Linear Regression is one of the oldest and most fundamental ML algorithms. Its job is to predict a **continuous numerical value** — a salary, a house price, a temperature reading, a stock value. Given some input features, it finds a formula of the form:

```
output = w₁×feature₁ + w₂×feature₂ + ... + wₙ×featureₙ + b
```

This is literally the equation of a line (in 2D) or a hyperplane (in higher dimensions). The algorithm's job is to find the best values of `w` (weights/coefficients) and `b` (bias/intercept) that make predictions as close to the actual values as possible.

If you have one feature (say, house size in square meters) and one target (house price), the algorithm finds the straight line that best fits a scatter plot of your data. If you have ten features, it finds a 10-dimensional plane.

As a programmer, think of it as **curve fitting** or **parameter estimation** — you have a function form (linear equation) and you're finding the best parameters for it. It's like `scipy.optimize.curve_fit` but specifically for straight lines.

The reason this matters: the world is full of approximately linear relationships. More experience → higher salary. Bigger house → higher price. More advertising spend → more sales. Linear Regression captures these relationships in an interpretable, efficient, and mathematically clean way.

## How it works

**Step 1 — Make a prediction**
For input features `[x₁, x₂, ..., xₙ]`, the prediction is:
```
ŷ = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
```

**Step 2 — Measure error (Loss Function)**
How wrong is the prediction? Use **Mean Squared Error (MSE)**:
```
MSE = (1/n) × Σ (actual - predicted)²
```
Squaring serves two purposes: makes all errors positive, and penalizes large errors more heavily than small ones. A prediction off by 10 is penalized 4× more than one off by 5 (100 vs 25).

**Step 3 — Find the best weights**
There are two approaches:

*Approach 1 — Closed-form (Normal Equation):*
```
w = (XᵀX)⁻¹ Xᵀy
```
This gives the exact optimal answer in one step. Works great for small datasets. Problem: computing matrix inverse is O(n³) — slow for large datasets.

*Approach 2 — Gradient Descent:*
Start with random weights. Calculate the gradient of MSE (how MSE changes if you nudge each weight slightly). Move weights in the direction that reduces MSE. Repeat. See [[Gradient-Descent]] for details.

**Interpreting coefficients:**
After training, each weight `w` tells you: "for every 1-unit increase in this feature, the prediction changes by `w` units." 

Example: if `w_bedrooms = 15,000` in a house price model, adding one bedroom is associated with $15,000 higher price (holding other features constant). This interpretability is one of Linear Regression's biggest advantages.

**R² Score — How well does the model fit?**
R² ranges 0 to 1. R² = 0.85 means the model explains 85% of the variance in the target. R² = 1 means perfect fit (probably overfitting). R² = 0 means the model is no better than just predicting the average.

## Why it matters

Linear Regression is the bedrock of supervised learning. It's taught first for good reasons:
1. **Interpretable** — you can read the weights and understand what drives predictions
2. **Fast** — trains in milliseconds even on large datasets
3. **Baseline** — always try it first; if it works well, you don't need a complex model
4. **Foundation** — Logistic Regression, Neural Networks, and most modern ML algorithms are extensions or generalizations of it

In production systems, Linear Regression is used more than people think — because it's fast, predictable, and doesn't need much data. For financial forecasting, medical dosage prediction, and operational planning, interpretability often matters more than squeezing out the last 2% accuracy.

The key limitation: it only models **linear** relationships. If house price grows exponentially with size, a straight line will be a poor fit. You can address this by adding polynomial features (x²), but at some point, more complex models are the right tool.

## Concrete examples

**Example 1: House price prediction**
Features: square footage (1200), bedrooms (3), age of house (10 years). Model learns: `price = 300×sqft + 15000×bedrooms - 2000×age + 50000`. For this house: `300×1200 + 15000×3 + (-2000×10) + 50000 = 360k + 45k - 20k + 50k = $435,000`. You can directly read "each square foot adds $300."

**Example 2: Salary prediction**
Years of experience as input, salary as output. A simple 1D linear regression finds a line through the scatter plot of experience vs salary. The slope of the line is the "salary per year of experience." A data scientist can see at a glance whether the relationship makes sense.

**Example 3: Advertising effectiveness**
TV advertising spend and product sales. Linear regression finds `sales = 7.03 × TV_spend + 7.03`. Each $1000 extra in TV ads correlates with 7 more units sold. The intercept (7.03) is baseline sales with zero advertising.

## Evidence from sources

The PDF (AI_4.3.pdf) by Dr. Raulji states: "Supervised ML has two types — Regression and Classification." Linear Regression is the primary regression technique. The backpropagation example in the PDF uses MSE as the loss function: `error = (target_output - predicted_output)²`, which is the same MSE used in Linear Regression.

AWS's comparison article clearly states Linear Regression "predicts a continuous numerical value" and uses "a weighted sum of input features" — matching the formula above. It gives the house price example as the canonical use case.

The scikit-learn documentation confirms the Normal Equation approach (closed-form solution) is available via `sklearn.linear_model.LinearRegression` and gradient descent via `sklearn.linear_model.SGDRegressor`.

> "Linear Regression is used for predicting continuous numerical values... The model tries to find a straight line (or a plane in higher dimensions) that best fits the data."
> — AWS, Linear vs Logistic Regression comparison

## Connections to other concepts

- [[Logistic-Regression]] — Logistic Regression wraps Linear Regression output through a sigmoid function to turn it into a classification probability
- [[Gradient-Descent]] — The primary training method for large datasets; finds optimal weights iteratively
- [[Feature-Scaling]] — StandardScaler is recommended before Linear Regression; unscaled features make coefficient interpretation misleading
- [[Neural-Networks]] — A neuron's computation (weighted sum + bias) is identical to Linear Regression; Neural Networks stack many linear regressions with activation functions between them

## Common misconceptions

- **Misconception:** Linear Regression can only work with two variables (x and y).
  **Reality:** It works with any number of input features (multivariate linear regression). The "linear" refers to how the features combine (always as a weighted sum), not how many there are.

- **Misconception:** R² close to 1 means the model is good.
  **Reality:** R² = 1 often means overfitting — the model memorized training data. Evaluate on held-out test data, not training data.

- **Misconception:** Linear Regression assumes all relationships are linear.
  **Reality:** You can add polynomial features (like x²) as extra columns, letting Linear Regression model nonlinear relationships while still using the same algorithm. This is called Polynomial Regression.

## Questions to explore

- What happens to a Linear Regression model when two features are highly correlated (multicollinearity)?
- When should you prefer Gradient Descent over the Normal Equation for training?
- What is Lasso and Ridge Regression, and why do they exist? (Hint: regularization prevents overfitting)

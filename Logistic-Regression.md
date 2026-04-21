---
title: Logistic Regression
tags:
  - ml-fundamentals
  - classification
  - supervised-learning
date: 2026-04-21
related:
  - "[[Linear-Regression]]"
  - "[[Gradient-Descent]]"
  - "[[ML-Fundamentals/Activation-Functions]]"
  - "[[Neural-Networks]]"
source-count: 3
---

# Logistic Regression

## What it is

Despite its name, Logistic Regression is a **classification** algorithm — not a regression one. The name is historical: it uses regression techniques internally but produces classification outputs. It answers questions like "Is this email spam or not?", "Will this patient have a heart attack?", "Is this transaction fraudulent?"

The key insight: instead of predicting a raw number (like Linear Regression does), Logistic Regression predicts a **probability** — a number between 0 and 1. "This email has a 92% probability of being spam." Then it applies a threshold (usually 0.5) to make the final classification: above 0.5 → positive class, below 0.5 → negative class.

The mechanism is simple: take the output of a linear equation, and squash it through a **sigmoid function** that maps any real number to the range [0, 1]:

```
Linear output: z = w₁x₁ + w₂x₂ + ... + b
Sigmoid squash: P = 1 / (1 + e^(-z))
```

If `z` is very large and positive → P ≈ 1 (definitely class 1). If `z` is very large and negative → P ≈ 0 (definitely class 0). If `z = 0` → P = 0.5 (completely uncertain).

Think of it like a "vote confidence" system. The linear part calculates a raw score (e.g., "this email scores +8.5 on the spam-o-meter"). The sigmoid converts that score into a meaningful probability (e.g., 99.98% likely spam). You can then decide: above 50%? Call it spam.

## How it works

**Step 1 — Compute linear combination (same as Linear Regression)**
```
z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
```

**Step 2 — Apply Sigmoid (the key difference)**
```
P(y=1|x) = σ(z) = 1 / (1 + e^(-z))
```
This output is always between 0 and 1 — it's a valid probability.

**Step 3 — Loss Function (Binary Cross-Entropy)**
Unlike Linear Regression which uses MSE, Logistic Regression uses **log-loss** (also called binary cross-entropy):
```
Loss = -[y × log(P) + (1-y) × log(1-P)]
```
Where `y` is the true label (0 or 1). This penalizes confident wrong predictions much more harshly than uncertain ones. If the model says P=0.99 for spam but the email is actually not spam, the loss is enormous: `-log(1-0.99) = -log(0.01) ≈ 4.6`.

**Step 4 — Train via Gradient Descent**
Minimize the log-loss across all training samples by adjusting weights. See [[Gradient-Descent]].

**Decision Boundary:**
After training, the model's "decision boundary" is the line (or plane) where P = 0.5, i.e., z = 0. Points on one side → class 1, points on the other → class 0. Logistic Regression learns a **linear decision boundary** — it works best when classes are linearly separable in feature space.

**Multi-class Extension:**
For more than 2 classes, use the **Softmax** function instead of Sigmoid (see [[ML-Fundamentals/Activation-Functions]]). This is called "Softmax Regression" or "Multinomial Logistic Regression."

## Why it matters

Logistic Regression is the **first classification algorithm** most practitioners try. It's fast, interpretable, and works surprisingly well on many real problems. Like Linear Regression, the weights tell you something meaningful: a weight of +2.5 on "contains the word 'free'" means that word is a strong positive signal for spam.

It's also the building block of Neural Networks: a single neuron with sigmoid activation *is* logistic regression. A Neural Network is essentially many logistic regressions stacked together.

In production ML systems, Logistic Regression is often deployed because:
- It's 100× faster to train than a neural network
- It's interpretable — you can explain any prediction
- It gives probabilities, not just binary labels — useful for risk scoring
- It updates easily with new data (online learning)

Used in: credit scoring, medical diagnosis, fraud detection, spam filtering, click-through rate prediction.

## Concrete examples

**Example 1: Spam email classification**
Features: word frequencies, presence of "free", email sender, subject line characteristics. Logistic Regression learns: emails with high "free" weight, unknown sender, urgent subject line → high z-score → sigmoid output near 1 → classified spam. You can inspect the weights to see which words most indicate spam.

**Example 2: Heart disease prediction**
Features: age, blood pressure, cholesterol, smoking status. The model outputs P(heart disease) = 0.73. This isn't just "yes/no" — it's a risk score. A cardiologist can set a threshold: "flag all patients with P > 0.6 for further testing." This threshold is a domain decision, not an algorithm decision.

**Example 3: House price > $500k (from AWS)**
Instead of predicting the exact price (Linear Regression), you want to know: is this house priced above $500,000? Logistic Regression takes the same features (size, bedrooms, location) and outputs the probability of the price exceeding the threshold. Same inputs, different framing, different algorithm.

## Evidence from sources

AWS's comparison article provides the clearest distinction: "Linear regression is used for predicting continuous numerical values. Logistic regression is used for predicting categorical outputs, mostly binary classification." The house price example directly contrasts the two algorithms' outputs on the same problem.

The PDF (AI_4.3.pdf) shows the sigmoid/logistic function in the context of neural network output layers: "Binary Classification Problem — Output Layer: Use Sigmoid Activation function. Loss Function: cross-entropy or logarithmic." This is exactly how Logistic Regression works as a single-neuron network.

The scikit-learn documentation confirms Logistic Regression uses log-loss (binary cross-entropy) and Gradient Descent (or L-BFGS) for optimization, with an optional `multi_class` parameter for Softmax-based multi-class classification.

> "Logistic regression uses a logistic function to model the probability that the dependent variable belongs to a particular category. The logistic function transforms the output to lie between 0 and 1."
> — AWS, Linear vs Logistic Regression comparison

## Connections to other concepts

- [[Linear-Regression]] — Logistic Regression = Linear Regression + Sigmoid; they share the same linear combination computation
- [[ML-Fundamentals/Activation-Functions]] — The Sigmoid is an activation function; Logistic Regression uses it as its output transformation
- [[Gradient-Descent]] — Training mechanism; minimizes log-loss by updating weights iteratively
- [[Neural-Networks]] — A single neuron with sigmoid activation is logistic regression; Neural Networks extend this to multiple layers
- [[Feature-Scaling]] — StandardScaler or similar is recommended before Logistic Regression; unscaled features slow down gradient descent convergence

## Common misconceptions

- **Misconception:** Logistic Regression is a regression algorithm.
  **Reality:** The name is historical. It's a classifier. The "regression" refers to the underlying technique, but the output is a class (or probability of a class).

- **Misconception:** Logistic Regression can only handle binary (2-class) problems.
  **Reality:** With Softmax (multinomial Logistic Regression), it handles any number of classes. `sklearn.linear_model.LogisticRegression` handles multi-class by default.

- **Misconception:** If classes aren't linearly separable, Logistic Regression fails completely.
  **Reality:** It will still produce a result, just with lower accuracy. With feature engineering (adding polynomial features, interaction terms) you can often make non-linear data work with Logistic Regression. Alternatively, use a more complex model.

## Questions to explore

- What does it mean to "adjust the classification threshold" in Logistic Regression, and when would you set it to 0.3 instead of 0.5?
- How does L1 vs L2 regularization affect Logistic Regression differently? (L1 for feature selection, L2 for weight shrinkage)
- Why does Logistic Regression fail on the XOR problem, and what does this reveal about its limitations?

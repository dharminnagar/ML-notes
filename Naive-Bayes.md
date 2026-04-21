---
title: "Naive Bayes"
tags:
  - ml-fundamentals
  - classification
  - probabilistic
  - naive-bayes
date: 2026-04-21
related:
  - "[[Laplace-Smoothing]]"
  - "[[Encoding]]"
  - "[[Decision-Trees]]"
source-count: 4
---

# Naive Bayes

## What it is

Naive Bayes is a classification algorithm based on a simple but powerful idea: **use probability to make decisions**. Given some input features (like the color, type, and origin of a car), it asks "what is the probability that this belongs to class X?" — and picks the class with the highest probability.

It's built on **Bayes' Theorem**, which is a mathematical formula for updating your belief about something based on new evidence. The "naive" part comes from a big assumption the algorithm makes: it treats every feature as **completely independent** of every other feature. In reality, features often influence each other — but even with this oversimplification, Naive Bayes works surprisingly well in practice.

Think of it like a spam filter. You want to know: given that an email contains the words "free," "prize," and "click" — is it spam? Naive Bayes calculates the probability of each word appearing in spam emails versus normal ones, multiplies them together (the "naive" independence assumption), and picks the label (spam/not-spam) with the higher probability.

This makes it especially good for **text classification** — spam detection, sentiment analysis, document categorization — because text data tends to be high-dimensional (lots of words as features) and Naive Bayes handles that well without needing tons of training data.

## How it works

Here's the actual algorithm, step by step:

**Step 1 — Calculate class probabilities (Prior)**
How often does each class appear in your training data?
`P(class) = count(class) / total samples`
Example: If 5 out of 10 cars were stolen, `P(Stolen=Yes) = 0.5`

**Step 2 — Calculate likelihoods**
For each feature value, how likely is it given each class?
`P(feature | class) = count(feature AND class) / count(class)`
Example: `P(Color=Red | Stolen=Yes) = 3/5 = 0.6`

**Step 3 — Apply Laplace Smoothing** (to avoid zero probabilities — see [[Laplace-Smoothing]])

**Step 4 — Multiply for each class (Chain Rule)**
`P(Yes | features) = P(Color=Red|Yes) × P(Type=SUV|Yes) × P(Origin=Domestic|Yes) × P(Yes)`

**Step 5 — Pick the class with highest probability**

In practice, probabilities are tiny numbers that get multiplied together, which can cause **numerical underflow** (the number becomes so small it rounds to zero). The fix: use **log probabilities** and add instead of multiply:
`log P(Yes|X) = log P(Color|Yes) + log P(Type|Yes) + ... + log P(Yes)`

## Why it matters

Naive Bayes is one of the fastest classification algorithms you can use. It requires very little training data, trains almost instantly, and makes predictions in real-time. For a programmer, it's like an O(n) algorithm — it scales linearly with data, not exponentially.

It's a go-to choice when you need something quick and interpretable — you can actually read the probabilities it learns and understand why it made a decision. Gmail's original spam filter used a variant of this approach. It's also used in medical diagnosis, news categorization, and sentiment analysis.

The biggest limitation: if features ARE correlated (e.g., "number of wheels" and "vehicle type" both tell you it's a car), Naive Bayes double-counts that information and becomes less accurate.

## Concrete examples

**Example 1: Car theft prediction**
Given a dataset of 10 cars with features (Color, Type, Origin) and labels (Stolen: Yes/No), you want to predict if a new Red SUV Domestic car will be stolen. Naive Bayes computes:
- `P(Yes | Red, SUV, Domestic) = 0.6 × 0.2 × 0.4 × 0.5 = 0.024`
- `P(No | Red, SUV, Domestic) = 0.4 × 0.6 × 0.6 × 0.5 = 0.072`
Since 0.024 < 0.072, the prediction is **Not Stolen**. (From the PDF example by Dr. Raulji)

**Example 2: Email spam filtering**
Training data has 1000 spam emails and 1000 normal emails. The word "free" appears in 800 spam emails and 50 normal ones. So `P("free"|spam) = 0.8` and `P("free"|normal) = 0.05`. When a new email contains "free," this massively tips the scales toward spam.

**Example 3: Sentiment analysis**
A movie review contains "excellent," "outstanding," "loved it." Each word has a high probability in positive reviews and low in negative reviews. Multiplied together, the algorithm correctly classifies the review as positive.

## Evidence from sources

The PDF by Dr. Raulji (AI_4.2.pdf) provides a complete worked example with a car theft dataset of 10 records. The algorithm explicitly uses the chain rule of probability: `P(Y|X) = P(X1|Y) × P(X2|Y) × ... × P(Y)`. The PDF notes that log probabilities are used to avoid numerical underflow — a practical implementation detail.

The scikit-learn documentation confirms Naive Bayes is particularly suited for high-dimensional data and text classification. IBM's Think article emphasizes that "maximum-likelihood training can be done by evaluating a closed-form expression (simply by counting observations)" — meaning there's no complex optimization needed, unlike most other ML algorithms.

The PDF also explicitly warns: avoid Naive Bayes when features are highly correlated, when features are complex/continuous (unless using Gaussian NB), or when accuracy is the primary goal over speed.

> "Considered best for Multiclass classifier compared to any other algorithm provided input features are independent of each other."
> — Dr. Raulji, AI_4.2.pdf

## The Three Variants

### Gaussian Naive Bayes
Use when features are **continuous numbers** (like temperature, height, price).

Instead of counting occurrences, it assumes the values for each class follow a **bell curve** (normal/Gaussian distribution). It calculates the mean and standard deviation of each feature per class, then uses the probability density formula:

```
prob_density = (1/σ√2π) × e^(-0.5 × ((x - μ)/σ)²)
```

Where `μ` = mean, `σ` = standard deviation. This gives the "likelihood" of seeing that value if the data belongs to that class.

**Use when:** Features are real-valued numbers (age, salary, sensor readings).

### Multinomial Naive Bayes
Use when features represent **counts or frequencies** — most commonly, word counts in documents.

Instead of a bell curve, it models the probability that a word appears a certain number of times given a class. This is the classic **text classification** variant.

**Use when:** Features are discrete counts (word frequencies, number of clicks, term frequency in documents). Works well with 2+ categories.

### Bernoulli Naive Bayes
Use when features are **binary** — yes/no, true/false, 0/1.

It doesn't care how many times a word appears — only whether it appeared at all. This is subtly different from Multinomial: if an email has the word "free" appearing 10 times vs 1 time, Multinomial treats these differently, Bernoulli treats them the same.

**Use when:** Features are boolean flags — word present/absent, feature on/off. Good for short texts or binary feature spaces.

### Summary Table

| Variant | Feature Type | Example Use Case |
|---|---|---|
| Gaussian | Continuous numbers | Medical measurements, sensor data |
| Multinomial | Word counts / frequencies | Document classification |
| Bernoulli | Binary (yes/no) | Spam detection (word present/absent) |

## Connections to other concepts

- [[Laplace-Smoothing]] — Required to fix zero-probability problem; without it, a single unseen feature value zeroes out the entire prediction
- [[Encoding]] — Categorical features must be encoded before Naive Bayes can process them
- [[Decision-Trees]] — Alternative classifier; Decision Trees handle correlated features better, Naive Bayes is faster
- [[Logistic-Regression]] — Another probabilistic classifier; Logistic Regression doesn't assume feature independence, so it's more accurate but slower to train

## Common misconceptions

- **Misconception:** "Naive" means the algorithm is simple/dumb.
  **Reality:** "Naive" refers specifically to the independence assumption, not the algorithm's capability. Despite the assumption, it often outperforms more complex algorithms on text data.

- **Misconception:** The algorithm gives exact probabilities.
  **Reality:** Because of the independence assumption, the absolute probabilities are often wrong — but the *relative ranking* (which class is more likely) is usually correct. That's all it needs for classification.

- **Misconception:** You can't use Naive Bayes on continuous data.
  **Reality:** Gaussian NB handles continuous data. The PDF notes this may not be the most precise approach (bell curve is a strong assumption), but it works.

## Questions to explore

- What happens when two features are perfectly correlated — does Naive Bayes completely break down, or just degrade gracefully?
- In text classification, why might Multinomial NB outperform Bernoulli NB for longer documents?
- How does Naive Bayes compare to Logistic Regression on the same task — when does one win?

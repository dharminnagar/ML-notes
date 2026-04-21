---
title: "KNN - K Nearest Neighbors"
tags:
  - ml-fundamentals
  - classification
  - supervised-learning
  - knn
date: 2026-04-21
related:
  - "[[Feature-Scaling]]"
  - "[[Decision-Trees]]"
  - "[[Naive-Bayes]]"
  - "[[Encoding]]"
source-count: 3
---

# KNN — K Nearest Neighbors

## What it is

K-Nearest Neighbors (KNN) is arguably the most intuitive ML algorithm. The idea: to classify a new data point, look at the K most similar data points in your training set and vote. The majority class among those K neighbors becomes the prediction.

That's literally the entire algorithm. No training step, no model to fit, no weights to learn. Just store your training data and at prediction time, find the closest K points and ask them to vote.

The analogy: you've moved to a new city and want to know which restaurant is best for dinner. You don't have a formula — you just ask your 5 nearest neighbors (people who live closest to you) for a recommendation and go with whatever 3 or more of them say. Your "model" is your neighbors, and the "prediction" is their majority vote.

KNN is called a **lazy learner** or **instance-based learner** because it doesn't learn a general model during training — it just memorizes all the training data and does the actual work at prediction time. This is the opposite of algorithms like Neural Networks or Logistic Regression, which compress all knowledge into weights during training and then discard the training data.

KNN can be used for both **classification** (majority vote) and **regression** (average of K neighbors' values).

## How it works

**Step 1 — Store training data**
No computation at training time. Just keep all (features, label) pairs in memory.

**Step 2 — For a new point, compute distance to every training point**
The most common distance metric is **Euclidean distance**:
```
distance(a, b) = √((a₁-b₁)² + (a₂-b₂)² + ... + (aₙ-bₙ)²)
```
This is the straight-line distance in n-dimensional space (the same Pythagorean theorem you know, extended to many dimensions).

Other distance metrics exist: Manhattan distance (sum of absolute differences), Cosine similarity (angle between vectors — popular in text).

**Step 3 — Sort by distance, take the K closest**
If K=3, find the 3 training points with smallest distance to your new point.

**Step 4 — Vote**
- Classification: whichever class appears most among K neighbors wins
- Regression: average the K neighbors' target values

**Choosing K:**
- K=1: Very sensitive to noise. One weird training point can flip the prediction. Overfits.
- Large K: Smooth decision boundaries. Less sensitive to individual points. May underfit.
- Typical starting point: `K = sqrt(total_samples)`. Always try odd K for binary classification (avoids ties).
- Best practice: Try multiple K values with cross-validation and pick the one with best test accuracy.

**Why Feature Scaling is CRITICAL:**
Euclidean distance is dominated by features with large ranges. If one feature is salary (50,000–200,000) and another is age (20–70), salary differences are ~3000× larger in raw numbers. A 30-year age difference contributes almost nothing to distance. After scaling, both features contribute equally. **Always scale before KNN.** (See [[Feature-Scaling]])

**Time complexity:**
- Training: O(1) — just store data
- Prediction: O(n×d) where n = number of training samples, d = features
- This makes KNN slow for large datasets — you compute distance to every training point for every prediction

## Why it matters

KNN is perfect for situations where:
- You have small to medium datasets
- You want to understand "what existing cases are most similar to this new one?"
- Your decision boundaries are complex and non-linear
- You need a quick baseline before implementing complex models

In recommender systems (Netflix: "users similar to you liked..."), KNN is the conceptual foundation. In medical diagnosis, finding similar patients can be literally the recommendation: "Patient A's presentation closely resembles 4 previous cases, 3 of which had condition X."

KNN's main weakness: it doesn't scale. With 10 million training samples and 100 features, every prediction requires 10 million distance computations. Approximate nearest neighbor algorithms (like FAISS, used by Facebook) solve this for production systems.

## Concrete examples

**Example 1: Movie recommendation**
Each user is represented as a vector of their ratings (features: action_rating, comedy_rating, drama_rating, ...). To recommend a movie to User A, find the K=5 users most similar in taste (nearest neighbors). Recommend movies they loved that User A hasn't seen yet. This is literally how early Netflix recommendations worked.

**Example 2: Handwritten digit recognition**
Each digit image is a vector of pixel values. To classify a new handwritten "7", find the K training images with most similar pixel patterns. If 4 of 5 nearest neighbors are labeled "7", predict 7. Highly effective for well-separated digit classes.

**Example 3: Fraud detection**
Each transaction is a vector of features (amount, location, time, merchant category). A new transaction at 3am for $5000 in a foreign country: are its K nearest neighbors labeled fraud or legitimate? If 7 of 10 nearest neighbors were fraud, flag it. This is effective because fraudulent transactions cluster in feature space.

## Evidence from sources

IBM's article on KNN describes it as "a non-parametric, supervised learning classifier, which uses proximity to make classifications or predictions about the grouping of an individual data point." The term "non-parametric" means it doesn't assume a specific data distribution — it learns from the data itself.

Analytics Vidhya confirms: "KNN predicts the label or value of a new data point by considering the labels or values of its K nearest neighbors in the training dataset." The article notes K selection is critical: "larger values of k reduce the effect of noise on classification, but make boundaries between classes less distinct."

Scikit-learn's documentation (`sklearn.neighbors.KNeighborsClassifier`) defaults to K=5, Euclidean distance, and recommends scaling before use.

> "The k-nearest neighbors (KNN) algorithm is a non-parametric, supervised learning classifier, which uses proximity to make classifications or predictions."
> — IBM, What is the k-nearest neighbors algorithm?

## Connections to other concepts

- [[Feature-Scaling]] — Critical prerequisite; without scaling, high-magnitude features dominate distance calculations
- [[Encoding]] — Categorical features must be encoded (OHE preferred) so they contribute correctly to Euclidean distance
- [[Decision-Trees]] — Alternative classifier; Decision Trees are faster at prediction time (O(log n) vs O(n)), but less intuitive
- [[Naive-Bayes]] — Another simple classifier; Naive Bayes is faster, KNN makes no distributional assumptions

## Common misconceptions

- **Misconception:** Larger K is always better (more neighbors = better vote).
  **Reality:** Very large K makes the model predict the majority class for everything — it underfits. Balance between variance (low K) and bias (high K).

- **Misconception:** KNN doesn't need training.
  **Reality:** KNN does "training" — it just happens at prediction time. The "training phase" stores data; the computational cost is deferred to prediction. This means KNN is slow to *predict* but instant to "train."

- **Misconception:** KNN works well on high-dimensional data.
  **Reality:** This is the **curse of dimensionality** — as dimensions increase, all points become approximately the same distance from each other. KNN degrades significantly with many features. Dimensionality reduction (PCA) often helps.

## Questions to explore

- What is the curse of dimensionality and why does it specifically hurt KNN?
- How do approximate nearest neighbor algorithms (FAISS, Annoy) make KNN scalable for millions of points?
- When would you use cosine similarity instead of Euclidean distance for KNN? (Hint: think about text data)

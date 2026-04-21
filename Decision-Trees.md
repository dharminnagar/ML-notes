---
title: "Decision Trees"
tags:
  - ml-fundamentals
  - classification
  - supervised-learning
  - decision-trees
date: 2026-04-21
related:
  - "[[Naive-Bayes]]"
  - "[[Linear-Regression]]"
  - "[[Gradient-Descent]]"
  - "[[Encoding]]"
source-count: 4
---

# Decision Trees

## What it is

A Decision Tree is an ML algorithm that works exactly like its name: it builds a tree of decisions. Starting from the root, it asks a series of yes/no questions about your data, branching left or right depending on the answer, until it reaches a leaf node that contains the final prediction.

If you've ever written a series of `if-else` statements to classify something, you've already written a decision tree by hand. The difference is that a Decision Tree **learns the best questions to ask from data**, rather than you having to figure them out manually.

The algorithm (called **CART** — Classification and Regression Trees) builds the tree by figuring out: *which question, asked at this point, will best divide my data into groups that are as "pure" as possible?* A "pure" group is one where almost all items belong to the same class — like a group that's 95% "spam" or 95% "not spam."

This makes Decision Trees extremely interpretable. Unlike neural networks (which are "black boxes"), you can literally read a Decision Tree and understand why it made a prediction: "It said spam because the email has 'prize' in the subject AND comes from an unknown domain."

## How it works

The key to building a Decision Tree is choosing which feature to split on at each node. The algorithm uses **Entropy** and **Information Gain** to make this choice.

### Entropy — Measuring Impurity

Entropy measures how "mixed up" a set of data is. High entropy = very mixed (uncertain). Low entropy = very pure (certain).

```
Entropy(S) = -P(yes) × log₂(P(yes)) - P(no) × log₂(P(no))
```

- If 50% yes and 50% no: `Entropy = -(0.5)×log₂(0.5) - (0.5)×log₂(0.5) = 1.0` (maximum uncertainty)
- If 100% yes: `Entropy = -(1.0)×log₂(1.0) - 0 = 0` (perfect certainty)
- If 33% yes, 67% no: `Entropy = -(0.33)×log₂(0.33) - (0.67)×log₂(0.67) ≈ 0.91`

Think of entropy as "how surprised would you be by a random sample from this set?" If the set is 100% spam, you're never surprised — entropy = 0. If it's 50/50, you're maximally uncertain — entropy = 1.

### Information Gain — Choosing the Best Split

Information Gain (IG) measures how much a particular split **reduces uncertainty**. You want to pick the feature that reduces entropy the most.

```
IG(feature) = Entropy(parent) - weighted average Entropy(children)
```

**Example — Weather dataset (play tennis or not?):**
- Parent entropy (overall play/no-play): 0.94
- If you split on "Weather" (Sunny/Overcast/Rainy):
  - E(Sunny) = some value
  - E(Overcast) = 0 (always play when overcast — pure!)
  - E(Rainy) = some value
  - Weighted average = P(Sunny)×E(Sunny) + P(Overcast)×0 + P(Rainy)×E(Rainy)
  - IG(Weather) = 0.94 - weighted average

Do this for every feature. Pick the feature with the **highest IG** as the root split. Then repeat recursively for each child branch.

### Gini Index — Alternative to Entropy

Instead of entropy, many implementations use **Gini Index**:
```
Gini = 1 - Σ P(class)²
```
It's faster to compute (no log function) and gives similar results. Scikit-learn's DecisionTreeClassifier uses Gini by default.

### The Full Algorithm Steps (from PDF)
1. Pick a feature (e.g., "Weather")
2. Find distinct values (Sunny, Overcast, Rainy)
3. Calculate probability of each value
4. Calculate entropy for each value's subset
5. Calculate weighted average entropy for the full feature
6. Calculate Information Gain = parent entropy - weighted average
7. Repeat for ALL features, pick the one with highest IG
8. That feature becomes the root node
9. Recurse for each branch (sub-tree)
10. Stop when entropy = 0 (pure node) or other stopping condition

### Stopping Conditions (Pruning)
Without limits, a Decision Tree will keep splitting until every leaf has exactly one sample — it perfectly memorizes training data but fails on new data (overfitting). Common stopping conditions:
- Max tree depth
- Minimum samples per leaf
- Minimum information gain threshold
"Pruning" is the process of removing branches that don't add much predictive value.

## Why it matters

Decision Trees are the foundation for some of the most powerful ML algorithms: **Random Forests** (many trees voting together) and **Gradient Boosted Trees** (XGBoost, LightGBM — trees trained sequentially to fix each other's mistakes). These ensemble methods win many real-world ML competitions.

The key advantages over other algorithms:
- **No scaling needed**: Decision Trees aren't affected by feature magnitude
- **Handles mixed data**: Works with both numeric and categorical features
- **Interpretable**: You can explain every prediction with a decision path
- **No encoding required for tree-based models**: Label encoding is fine

The main weakness: a single Decision Tree is prone to overfitting. That's why in practice, people use Random Forests or Gradient Boosting instead of a single tree.

## Concrete examples

**Example 1: Weather and tennis**
Classic example from machine learning textbooks. Features: Weather (Sunny/Overcast/Rain), Temperature (Hot/Mild/Cool), Humidity (High/Normal), Wind (Weak/Strong). Target: Play tennis? The tree might learn: "If Overcast → always play. If Sunny and Humidity=Normal → play. If Rain and Wind=Weak → play. Otherwise → don't play." Every branch is a human-readable rule.

**Example 2: Loan approval**
A bank has data on loan applicants: income, credit score, employment status, loan amount. A Decision Tree learns to split first on credit score (most informative), then on income, then on employment status. A loan officer can audit the tree and verify it's not discriminating based on irrelevant features.

**Example 3: Medical diagnosis**
Given symptoms (fever yes/no, cough yes/no, fatigue yes/no), the tree asks: "Fever > 38°C?" → Yes → "Cough present?" → Yes → "Diagnosis: likely flu." No → "Diagnosis: possible bacterial infection." The tree structure can be reviewed by doctors for reasonableness.

## Evidence from sources

The PDF (AI_4.2.pdf) by Dr. Raulji gives a complete description of CART: "Constructs binary tree from training data by evaluating attributes and value. It considers nodes as features of dataset, branches as decision rules and leaf node as outcome-value." The PDF provides the exact entropy formula and multi-step algorithm.

The GeeksforGeeks article confirms that Information Gain = "how much the uncertainty decreases after the split" and that "the feature with the highest Information Gain is chosen to make the decision."

Victor Zhou's blog (A Simple Explanation of Information Gain) provides the clearest conceptual framing: entropy is "how much variance the data has" and a completely predictable set (all one class) has entropy = 0.

> "Decision tree classification uses entropy and information gain to build optimal classification models — the feature with the highest Information Gain is chosen to make the split decision."
> — Dr. Raulji, AI_4.2.pdf

## Connections to other concepts

- [[Naive-Bayes]] — Alternative classifier; Naive Bayes uses probability, Decision Trees use information theory; Decision Trees handle correlated features better
- [[Gradient-Descent]] — Decision Trees don't use gradient descent; they find splits analytically (by computing information gain directly)
- [[Encoding]] — Label encoding is acceptable for Decision Trees; OHE not necessary
- [[Feature-Scaling]] — Not needed for Decision Trees; splits are based on thresholds, not arithmetic on values
- [[Linear-Regression]] — For regression tasks, CART can also be used; "R" in CART stands for Regression

## Common misconceptions

- **Misconception:** Decision Trees always overfit and are impractical.
  **Reality:** A single deep tree overfits, but with pruning (max_depth, min_samples_leaf) they generalize well. And their ensemble variants (Random Forest, XGBoost) are among the most powerful algorithms in practice.

- **Misconception:** Entropy and Gini always pick the same splits.
  **Reality:** They usually agree, but occasionally differ. Gini is faster to compute. For most practical purposes, the choice doesn't significantly affect accuracy.

- **Misconception:** Decision Trees require normalized/scaled data.
  **Reality:** They do not. A split "is age > 35?" works identically whether age is in years (35) or in decades (3.5). Scaling doesn't affect tree structure.

## Questions to explore

- What is the maximum possible depth of a tree with N training samples, and why?
- How does a Random Forest use many Decision Trees together to reduce overfitting?
- What is "feature importance" in a Decision Tree, and how is it calculated?

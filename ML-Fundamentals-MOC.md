---
title: "ML Fundamentals — Map of Content"
tags:
  - research
  - moc
  - ml-fundamentals
date: 2026-04-21
sources:
  - "AI_4.2.pdf — Dr. Raulji, Machine Learning Algorithms"
  - "AI_4.3.pdf — Dr. Raulji, Artificial Neural Networks"
  - "scikit-learn documentation — https://scikit-learn.org/stable/modules/naive_bayes.html"
  - "IBM — KNN — https://www.ibm.com/think/topics/knn"
  - "IBM — Backpropagation — https://www.ibm.com/think/topics/backpropagation"
  - "AWS — Linear vs Logistic Regression — https://aws.amazon.com/compare/the-difference-between-linear-regression-and-logistic-regression/"
  - "Analytics Vidhya — One Hot Encoding — https://www.analyticsvidhya.com/blog/2020/03/one-hot-encoding-vs-label-encoding-using-scikit-learn/"
  - "DataCamp — Activation Functions — https://www.datacamp.com/tutorial/introduction-to-activation-functions-in-neural-networks"
  - "GeeksforGeeks — Decision Trees — https://www.geeksforgeeks.org/machine-learning/decision-tree-introduction-example/"
---

# ML Fundamentals

## Overview

This folder covers the core supervised machine learning algorithms, starting from the mathematical foundations (probability, optimization) through classical algorithms (Naive Bayes, Decision Trees, KNN, Regression) to modern neural networks. These notes are written for someone with programming/CS knowledge but no prior ML background — every concept is explained with analogies to programming ideas you already know. The central tension in ML is always the same: **simpler models are faster and more interpretable but less expressive; complex models learn more but need more data and compute**.

## Notes in this folder

| Note | What it covers |
|---|---|
| [[Naive-Bayes]] | Probabilistic classifier using Bayes' theorem; 3 variants (Gaussian, Multinomial, Bernoulli) |
| [[Laplace-Smoothing]] | Fix for zero-probability problem in Naive Bayes; adds small count to all categories |
| [[Encoding]] | Converting categorical features (strings) to numbers for ML algorithms |
| [[Feature-Scaling]] | Normalizing numeric features so they contribute equally; Standard, MinMax, Robust |
| [[Decision-Trees]] | Tree of if-else rules learned from data using entropy and information gain |
| [[Linear-Regression]] | Predicting continuous values by fitting a straight line through data |
| [[Logistic-Regression]] | Binary/multi-class classification using sigmoid-transformed linear output |
| [[Neural-Networks]] | Layered neurons with backpropagation; foundation of deep learning |
| [[KNN]] | Classify by finding K most similar training examples and majority-voting |
| [[Gradient-Descent]] | Iterative optimization algorithm that trains most ML models |
| [[ML-Fundamentals/Activation-Functions]] | Non-linear functions between neural network layers (ReLU, Sigmoid, Softmax) |
| [[ML-Fundamentals/Key-Quotes]] | All verbatim quotes from AI_4.2.pdf, AI_4.3.pdf, and web sources |
| [[ML-Fundamentals/Mindmap]] | Visual overview of all topics and their relationships |
| [[MCQ-Question-Bank]] | 65 exam-ready MCQs with answers and explanations; ⭐ marks high-priority questions |
| [[Quick-Revision-Notes]] | All formulae, comparison tables, one-liners, and exam traps in one cheat sheet |

## Mindmap

```mermaid
mindmap
  root((ML Fundamentals))
    Probabilistic
      Naive Bayes
        Gaussian
        Multinomial
        Bernoulli
      Laplace Smoothing
    Preprocessing
      Encoding
        Label
        One-Hot
        Ordinal
      Feature Scaling
        Standard
        MinMax
        Robust
    Tree-Based
      Decision Trees
        Entropy
        Info Gain
        Gini Index
    Regression
      Linear Regression
        MSE Loss
        Gradient Descent
      Logistic Regression
        Sigmoid
        Log Loss
    Neural Networks
      Perceptron
      Backprop
      Activation Fns
        ReLU
        Sigmoid
        Softmax
        Tanh
    Neighbors
      KNN
        Euclidean Dist
        K selection
    Optimization
      Gradient Descent
        Learning Rate
        Mini-Batch
        Adam SGD
```

## Key insights from this research

- **Preprocessing is not optional**: Encoding and Feature Scaling are required before most algorithms. Getting them wrong (Label Encoding for unordered categories, skipping scaling before KNN) silently hurts accuracy without crashing. This is a common source of subtle bugs.
- **The algorithm family determines preprocessing needs**: Decision Trees don't need scaling or careful encoding. Neural Networks and KNN need both. Naive Bayes needs neither but needs Laplace Smoothing. Knowing which algorithm to use means knowing which preprocessing is required.
- **Neural Networks generalize simpler algorithms**: A single neuron with sigmoid = Logistic Regression. A single neuron with linear output = Linear Regression. Neural Networks aren't magic — they're many simple algorithms layered together with non-linear activation functions.
- **Gradient Descent is the universal trainer**: Almost every modern ML algorithm (except Decision Trees, KNN, and Naive Bayes) trains by minimizing a loss function via gradient descent. Understanding it once unlocks understanding of all neural network variants.
- **Naive Bayes vs Neural Networks tradeoff**: Naive Bayes trains in milliseconds, needs little data, is interpretable, but makes strong independence assumptions. Neural Networks need tons of data, take hours to train, are black boxes, but capture arbitrarily complex patterns. Most real problems benefit from starting with Naive Bayes or Logistic Regression before jumping to neural networks.

## Open questions

- How do ensemble methods (Random Forests, XGBoost) extend Decision Trees to become more accurate and resistant to overfitting?
- What is the boundary between "classical ML" (this folder) and "deep learning" — when do you need many layers?
- How do Transformers (the architecture behind ChatGPT) differ from the basic Neural Networks described here?

## Sources used

| Source | Type | Link |
|---|---|---|
| AI_4.2.pdf — Machine Learning Algorithms | PDF (user-provided) | Local file |
| AI_4.3.pdf — Artificial Neural Networks | PDF (user-provided) | Local file |
| scikit-learn — Naive Bayes | Web (agent-found) | https://scikit-learn.org/stable/modules/naive_bayes.html |
| IBM — What is KNN? | Web (agent-found) | https://www.ibm.com/think/topics/knn |
| IBM — What is Backpropagation? | Web (agent-found) | https://www.ibm.com/think/topics/backpropagation |
| AWS — Linear vs Logistic Regression | Web (agent-found) | https://aws.amazon.com/compare/the-difference-between-linear-regression-and-logistic-regression/ |
| Analytics Vidhya — One Hot vs Label Encoding | Web (agent-found) | https://www.analyticsvidhya.com/blog/2020/03/one-hot-encoding-vs-label-encoding-using-scikit-learn/ |
| DataCamp — Activation Functions | Web (agent-found) | https://www.datacamp.com/tutorial/introduction-to-activation-functions-in-neural-networks |
| GeeksforGeeks — Decision Trees | Web (agent-found) | https://www.geeksforgeeks.org/machine-learning/decision-tree-introduction-example/ |
| Wikipedia — Additive Smoothing | Web (agent-found) | https://en.wikipedia.org/wiki/Additive_smoothing |
| scikit-learn — Scaler Comparison | Web (agent-found) | https://scikit-learn.org/stable/auto_examples/preprocessing/plot_all_scaling.html |

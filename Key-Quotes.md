---
title: "Key Quotes — ML Fundamentals"
tags:
  - ml-fundamentals
  - quotes
date: 2026-04-21
---

# Key Quotes — ML Fundamentals

Verbatim quotes from ingested content, organized by source.

---

## AI_4.2.pdf — Dr. Jaideepsinh Raulji (Machine Learning Algorithms)

> "Naive Bayes Classifier: Based on Bayes Theorem, hence probabilistic classifier used for classification purpose only. Also, most suitable for text classification which have high dimensional data."

**Source:** AI_4.2.pdf — Dr. Raulji — p.11
**Concept:** [[Naive-Bayes]]

---

> "Considered best for Multiclass classifier compared any other algorithm provided input features are independent of each other."

**Source:** AI_4.2.pdf — Dr. Raulji — p.11
**Concept:** [[Naive-Bayes]]

---

> "Laplace Smoothing is applied on Likelihood. The denominator in laplace smoothing is count(y) + No. of Unique categories in X"

**Source:** AI_4.2.pdf — Dr. Raulji — p.12
**Concept:** [[Laplace-Smoothing]]

---

> "GaussianNB: It should be used for continuous features. GNB assumes features to follow a normal distribution. MultiNomialNB: It should be used for the features with discrete values with 2 or more categories. BernoulliNB: It should be used for features with binary or boolean values like True/False or 0/1."

**Source:** AI_4.2.pdf — Dr. Raulji — p.15
**Concept:** [[Naive-Bayes]]

---

> "Decision Tree Classifier or CART: Constructs binary tree from training data by evaluating attributes and value. It considers nodes as features of dataset, branches as decision rules and leaf node as outcome-value."

**Source:** AI_4.2.pdf — Dr. Raulji — p.16
**Concept:** [[Decision-Trees]]

---

> "Entropy is measure of impurity in data or randomness of data. Entropy(s)= –[P(yes)* log₂P(yes)] – [P(no) * log₂P(no)]. Lowest the entropy best is the information gain. Information Gain = entropy (parent) – average entropy(childrens)"

**Source:** AI_4.2.pdf — Dr. Raulji — p.18
**Concept:** [[Decision-Trees]]

---

## AI_4.3.pdf — Dr. Jaideepsinh Raulji (Artificial Neural Networks)

> "The Artificial Neural Network is also called as Neural Networks or Multilayer Perceptrons (MLP). A perceptron is a single neuron model. Using perceptron, we can build large neural network called as Deep Layer network leading to deep learning."

**Source:** AI_4.3.pdf — Dr. Raulji — p.13
**Concept:** [[Neural-Networks]]

---

> "Z = W1*In1 + W2*In2 + W3*In3 + W4*In4 + W5*In5 + b"

**Source:** AI_4.3.pdf — Dr. Raulji — p.15 (perceptron equation)
**Concept:** [[Neural-Networks]]

---

> "Number of Parameters = (Number of Inputs to the Layer × Number of Neurons in the Layer) + Number of Neurons in the Layer OR Number of Parameters = (Number of Weights) + (Number of Biases)"

**Source:** AI_4.3.pdf — Dr. Raulji — p.17
**Concept:** [[Neural-Networks]]

---

> "Regression Problem: Output Layer — Use linear Activation function. Loss Function: mean_squared_error. Binary Classification Problem: Output Layer — Use Sigmoid Activation fn. Loss Function: cross-entropy or logarithmic."

**Source:** AI_4.3.pdf — Dr. Raulji — p.28
**Concept:** [[ML-Fundamentals/Activation-Functions]]

---

## Web Sources (Agent-Found)

> "Activation functions are an integral building block of neural networks that transform the input signal of a node into an output signal — without activation functions, neural networks would be restricted to modeling only linear relationships between inputs and outputs."

**Source:** [Introduction to Activation Functions in Neural Networks](https://www.datacamp.com/tutorial/introduction-to-activation-functions-in-neural-networks) — DataCamp
**Concept:** [[ML-Fundamentals/Activation-Functions]]

---

> "Gradient descent works like being blindfolded on a hilly landscape trying to reach the lowest valley — you can feel the slope under your feet and take steps downhill, which is the essence of gradient descent."

**Source:** [Gradient Descent: How Machines Actually Learn](https://datagreekinsights.substack.com/p/gradient-descent-how-machines-actually)
**Concept:** [[Gradient-Descent]]

---

> "The k-nearest neighbors (KNN) algorithm is a non-parametric, supervised learning classifier, which uses proximity to make classifications or predictions about the grouping of an individual data point."

**Source:** [What is the k-nearest neighbors algorithm?](https://www.ibm.com/think/topics/knn) — IBM
**Concept:** [[KNN]]

---

> "Label Encoding assigns each category a unique integer. However, it may unintentionally imply an order among categories when none exists."

**Source:** [One Hot Encoding vs Label Encoding](https://www.analyticsvidhya.com/blog/2020/03/one-hot-encoding-vs-label-encoding-using-scikit-learn/) — Analytics Vidhya
**Concept:** [[Encoding]]

---

> "The centering and scaling statistics of RobustScaler are based on percentiles and are therefore not influenced by a small number of very large marginal outliers."

**Source:** [Compare the effect of different scalers on data with outliers](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_all_scaling.html) — scikit-learn documentation
**Concept:** [[Feature-Scaling]]

---

> "Logistic regression uses a logistic function to model the probability that the dependent variable belongs to a particular category. The logistic function transforms the output to lie between 0 and 1, which interprets as a probability."

**Source:** [Linear vs Logistic Regression](https://aws.amazon.com/compare/the-difference-between-linear-regression-and-logistic-regression/) — AWS
**Concept:** [[Logistic-Regression]]

---

> "Backpropagation efficiently computes the gradient of the loss with respect to the network weights for a single input-output example... with just one forward pass followed by one backward pass."

**Source:** [What is Backpropagation?](https://www.ibm.com/think/topics/backpropagation) — IBM
**Concept:** [[Neural-Networks]], [[Gradient-Descent]]

---

## Fetch-failed sources

None — all sources successfully fetched.

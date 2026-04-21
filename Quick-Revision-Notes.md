---
title: "Quick Revision Notes & Formulae — ML Fundamentals"
tags:
  - ml-fundamentals
  - exam-prep
  - revision
  - formulae
date: 2026-04-21
---

# Quick Revision Notes & Formulae

> One-stop cheat sheet. Read this before the exam. ⭐ = very likely to be tested.

---

## Naive Bayes ⭐⭐⭐

**Core idea:** Use probability (Bayes' Theorem) to classify. Assumes all features are independent.

**Bayes' Theorem:**
```
P(Y|X) = P(X|Y) × P(Y) / P(X)
```
- P(Y) = Prior (how common is each class?)
- P(X|Y) = Likelihood (how likely is this feature given this class?)
- P(Y|X) = Posterior (what we want to find)
- P(X) = Evidence (ignored — same for all classes)

**Algorithm:**
```
1. P(class) = count(class) / total samples              ← Prior
2. P(feature | class) = count(feat AND class) / count(class)  ← Likelihood
3. Score(class) = P(feat1|class) × P(feat2|class) × ... × P(class)
4. Predict = class with highest score
5. Use LOG to avoid underflow: log(P1) + log(P2) + ... + log(Pn)
```

**Three variants — MEMORIZE THIS TABLE:**

| Variant | Feature Type | Example |
|---|---|---|
| **Gaussian NB** | Continuous numbers (bell curve) | Temperature, height, salary |
| **Multinomial NB** | Discrete counts/frequencies | Word counts in text |
| **Bernoulli NB** | Binary (0/1, True/False) | Word present/absent |

**When NOT to use:** Features highly correlated, need high accuracy, features are complex continuous.

---

## Laplace Smoothing ⭐⭐⭐

**Problem it solves:** Zero probability for unseen feature values kills the entire prediction.

**Formula:**
```
P(X | Y) = (count(X AND Y) + α) / (count(Y) + α × V)
```
- α = smoothing parameter (usually 1 = Laplace smoothing)
- V = number of unique category values for feature X

**Key points:**
- Applied to **Likelihood** P(X|Y) only — NOT to prior P(Y)
- α = 1 → Laplace smoothing | 0 < α < 1 → Lidstone smoothing
- Ensures no probability is ever exactly 0

---

## Encoding ⭐⭐⭐

| Method | How | When | Risk |
|---|---|---|---|
| **Label Encoding** | Red=0, Green=1, Blue=2 | Tree-based models only | Implies false ordering |
| **One-Hot Encoding** | [1,0,0], [0,1,0], [0,0,1] | Linear models, Neural Nets, KNN | Dimensionality explosion |
| **Ordinal Encoding** | Low=0, Med=1, High=2 | Genuinely ordered categories | Wrong if order is wrong |

**Rule of thumb:**
- Linear models (LR, LogR) + KNN + Neural Nets → **One-Hot**
- Decision Trees, Random Forests → **Label Encoding is fine**
- Natural order exists → **Ordinal Encoding**

---

## Feature Scaling ⭐⭐⭐

**Standard Scaler (Z-score):**
```
scaled = (value - mean) / std_dev
→ Result: mean=0, std=1, range ≈ [-3, 3]
→ Use: Normal distribution data, no bad outliers
```

**Min-Max Scaler:**
```
scaled = (value - min) / (max - min)
→ Result: range [0, 1]
→ Use: Neural networks, image pixels, bounded data
```

**Robust Scaler:**
```
scaled = (value - median) / IQR
→ IQR = 75th percentile - 25th percentile
→ Use: Data with outliers (most real-world data)
```

**Which algorithms NEED scaling:**
- ✅ KNN (distance-based)
- ✅ Neural Networks (gradient descent converges faster)
- ✅ Logistic Regression, Linear Regression, SVM
- ❌ Decision Trees (threshold-based, scale-invariant)
- ❌ Naive Bayes (probability-based)
- ❌ Random Forest, XGBoost

---

## Decision Trees ⭐⭐⭐

**Core idea:** Ask yes/no questions about features. Pick questions that best separate the classes.

**Entropy (impurity measure):**
```
Entropy(S) = -P(yes) × log₂(P(yes)) - P(no) × log₂(P(no))
```
- Entropy = 0 → perfectly pure (all one class)
- Entropy = 1 → maximum uncertainty (50/50 split)
- **Lower entropy after split = better split**

**Information Gain:**
```
IG(feature) = Entropy(parent) - Σ[P(branch) × Entropy(branch)]
```
- Pick feature with **highest** Information Gain as split
- Repeat recursively for each branch

**Gini Index (alternative to entropy):**
```
Gini = 1 - Σ P(class)²
```
- Faster to compute (no log)
- sklearn default for DecisionTreeClassifier

**Key terms:**
- Root node = first split (highest IG feature)
- Branches = decision rules
- Leaf nodes = final predictions
- Pruning = removing low-value branches to prevent overfitting

**Does NOT need:** Scaling, One-Hot encoding

---

## Linear Regression ⭐⭐

**Model:**
```
ŷ = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
```

**Loss Function (MSE):**
```
MSE = (1/n) × Σ(actual - predicted)²
```

**Interpreting weights:** `w = change in output per 1-unit increase in that feature`

**R² Score:**
```
R² ∈ [0, 1]   →   1 = perfect fit   |   0 = no better than mean
```

**Training methods:**
- Normal Equation: `w = (XᵀX)⁻¹Xᵀy` — exact, but slow for large data (O(n³))
- Gradient Descent — iterative, scales to large data

**Use when:** Predicting continuous values (price, temperature, salary)

---

## Logistic Regression ⭐⭐⭐

**Model:**
```
z = w₁x₁ + w₂x₂ + ... + b         ← linear part
P = σ(z) = 1 / (1 + e^(-z))        ← sigmoid squash
Predict: class 1 if P > 0.5, else class 0
```

**Loss Function (Binary Cross-Entropy / Log Loss):**
```
Loss = -[y × log(P) + (1 - y) × log(1 - P)]
```

**Key facts:**
- Output is a **probability** (0–1)
- Uses **Sigmoid** for binary, **Softmax** for multi-class
- Learns a **linear decision boundary**
- Requires feature scaling
- Same computation as Linear Regression + sigmoid wrapper

**NOT to be confused with:** Linear Regression (predicts continuous values)

---

## Neural Networks ⭐⭐⭐

**Neuron computation:**
```
z = Σ(wᵢ × inputᵢ) + bias
output = activation_function(z)
```

**Counting parameters per layer:**
```
Parameters = (inputs × neurons) + neurons
           = weights + biases
```
Example: 4 inputs, 3 neurons → (4×3) + 3 = **15 parameters**

**Backpropagation update rule:**
```
gradient = d(loss)/d(weight)
new_weight = old_weight - learning_rate × gradient
```

**Loss function by problem type:**
| Problem | Output Activation | Loss Function |
|---|---|---|
| Regression | Linear (none) | MSE |
| Binary Classification | Sigmoid | Binary Cross-Entropy |
| Multi-class | Softmax | Categorical Cross-Entropy |

**Network structure:**
- Input layer → no computation, passes features
- Hidden layer(s) → where learning happens
- Output layer → final prediction

---

## KNN ⭐⭐

**Core idea:** Find K closest training points → majority vote → prediction.

**Euclidean distance:**
```
d(a,b) = √((a₁-b₁)² + (a₂-b₂)² + ... + (aₙ-bₙ)²)
```

**K selection:**
- Small K (K=1) → overfit, sensitive to noise
- Large K → underfit, smooth but may miss patterns
- Rule of thumb: `K = √(total_training_samples)`, use odd K

**Key facts:**
- Lazy learner — no training phase
- Prediction time: O(n×d) — slow for large datasets
- **ALWAYS scale features first** (distance-based algorithm)
- Works for both classification and regression
- "Curse of dimensionality" — degrades with many features

---

## Gradient Descent ⭐⭐⭐

**Core idea:** Minimize loss by repeatedly moving weights in the direction that reduces error.

**Update rule:**
```
new_weight = old_weight - α × ∂Loss/∂weight
```
Where α = learning rate

**Three variants:**
| Variant | Samples per step | Speed | Noise |
|---|---|---|---|
| Batch GD | All N samples | Slow | Low |
| Stochastic GD (SGD) | 1 sample | Fast | High |
| Mini-Batch GD | 32–256 samples | Best of both | Medium |

**Learning rate (α) effects:**
- Too small → converges slowly, may get stuck
- Too large → overshoots, loss oscillates or diverges
- Typical start: **α = 0.001**

**Gradient direction:**
- Gradient points UPHILL (toward higher loss)
- Subtract gradient → move DOWNHILL (minimize loss)

---

## Activation Functions ⭐⭐⭐

**Sigmoid:**
```
σ(x) = 1 / (1 + e^(-x))
Range: (0, 1)
Use: Output layer — binary classification
Problem: Vanishing gradient for deep networks
```

**Tanh:**
```
tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))
Range: (-1, 1)   ← zero-centered
Use: Hidden layers (less common now)
Problem: Vanishing gradient
```

**ReLU:**
```
ReLU(x) = max(0, x)
Range: [0, ∞)
Use: Hidden layers — DEFAULT CHOICE
Advantage: No vanishing gradient (gradient = 1 for positive x)
Problem: Dying ReLU (neurons stuck at 0)
```

**Leaky ReLU:**
```
LeakyReLU(x) = x if x > 0, else 0.01×x
Use: When dying ReLU is a problem
```

**Softmax:**
```
Softmax(xᵢ) = e^xᵢ / Σ e^xⱼ
Range: (0,1) each, all SUM TO 1
Use: Output layer — multi-class classification
```

**Master table — WHERE TO USE EACH:**

| Where | Use |
|---|---|
| Hidden layers | **ReLU** (default) |
| Output — binary classification | **Sigmoid** |
| Output — multi-class | **Softmax** |
| Output — regression | **Linear** (no activation) |
| Hidden in RNNs/LSTMs | **Tanh** |

---

## Algorithm Comparison Table ⭐⭐⭐

| Algorithm | Type | Needs Scaling | Needs Encoding | Interpretable |
|---|---|---|---|---|
| Naive Bayes | Classification | No | Yes | Yes |
| Decision Trees | Class + Regr | No | Label OK | Yes (best) |
| Linear Regression | Regression | Yes | OHE | Yes |
| Logistic Regression | Classification | Yes | OHE | Yes |
| Neural Networks | Both | Yes | OHE | No |
| KNN | Both | **Critical** | OHE | No |

---

## Common Confusions — EXAM TRAPS ⭐

1. **Logistic Regression is a CLASSIFIER** — despite the name "regression"
2. **Naive Bayes is NOT naive in accuracy** — "naive" = independence assumption
3. **Decision Trees don't need scaling** — threshold splits are scale-invariant
4. **Label Encoding is ONLY safe for Decision Trees** — linear models see fake ordering
5. **ReLU is for hidden layers; Sigmoid/Softmax for output** — never swap
6. **Softmax outputs SUM TO 1** — key property for multi-class
7. **KNN has no training phase** — computation is ALL at prediction time
8. **Gradient Descent SUBTRACTS the gradient** — moves opposite to gradient direction
9. **Larger K in KNN = smoother boundary = less overfitting** (but may underfit)
10. **Vanishing gradient** → use ReLU, not Sigmoid/Tanh, in hidden layers

---

## One-Line Definitions (Speed Review)

- **Entropy** = measure of impurity/randomness in data (0 = pure, 1 = max uncertain)
- **Information Gain** = reduction in entropy after a split
- **Prior P(Y)** = probability of each class before seeing features
- **Likelihood P(X|Y)** = probability of feature given a class
- **Posterior P(Y|X)** = probability of class given features (what NB predicts)
- **MSE** = average squared difference between predicted and actual values
- **Cross-Entropy** = loss for classification; penalizes confident wrong predictions
- **Sigmoid** = S-shaped curve mapping any number to (0,1)
- **Softmax** = converts scores to probabilities that sum to 1
- **Gradient** = direction of steepest increase of loss function
- **Learning Rate** = step size in gradient descent
- **Backpropagation** = algorithm to compute gradients through all layers efficiently
- **Overfitting** = model memorizes training data, fails on new data
- **Lazy learner** = no training phase (KNN stores data, computes at prediction)
- **IQR** = interquartile range = 75th percentile - 25th percentile

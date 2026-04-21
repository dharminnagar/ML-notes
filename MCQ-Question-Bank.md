---
title: "MCQ Question Bank — ML Fundamentals"
tags:
  - ml-fundamentals
  - exam-prep
  - mcq
date: 2026-04-21
---

# MCQ Question Bank — ML Fundamentals

> 65 questions covering all topics. ⭐ = high probability exam question.

---

## Naive Bayes

**Ques 1** ⭐ : Which of the following is the core assumption made by Naive Bayes?
A. All features are correlated with each other
B. All features are conditionally independent given the class
C. Data must follow a uniform distribution
D. Features must be continuous and normally distributed

**Answer:** Option B
**Explanation:** Naive Bayes assumes every feature is independent of every other feature given the class label. This "naive" assumption is why the algorithm multiplies individual likelihoods together in the chain rule step.

---

**Ques 2** ⭐ : Naive Bayes is BEST suited for which type of problem?
A. Regression with continuous output
B. Clustering of unlabeled data
C. Text classification with high-dimensional data
D. Image segmentation

**Answer:** Option C
**Explanation:** Naive Bayes works very well on text classification (spam detection, sentiment analysis) because text has high-dimensional feature spaces (word frequencies) and the independence assumption holds reasonably well for words.

---

**Ques 3** ⭐ : Which variant of Naive Bayes should you use when features are continuous and follow a bell-curve (normal distribution)?
A. Bernoulli NB
B. Multinomial NB
C. Gaussian NB
D. Categorical NB

**Answer:** Option C
**Explanation:** Gaussian NB assumes continuous features follow a normal (Gaussian) distribution. It uses the probability density function `(1/σ√2π) × e^(-0.5×((x-μ)/σ)²)` to compute likelihood instead of counting.

---

**Ques 4** ⭐ : Which variant of Naive Bayes is best suited for features that are word count frequencies in a document?
A. Gaussian NB
B. Multinomial NB
C. Bernoulli NB
D. All are equally suitable

**Answer:** Option B
**Explanation:** Multinomial NB is designed for discrete count data, making it ideal for word frequencies. It models how often each word appears, not just whether it appears.

---

**Ques 5** ⭐ : Bernoulli Naive Bayes should be used when features are:
A. Continuous values
B. Integer count frequencies
C. Boolean (True/False or 0/1) values
D. Float values between 0 and 1

**Answer:** Option C
**Explanation:** Bernoulli NB is designed for binary features — each feature is either present (1) or absent (0). It only cares whether a word appears in a document, not how many times.

---

**Ques 6** : In Naive Bayes, P(y|X) is called the:
A. Prior probability
B. Likelihood
C. Evidence
D. Posterior probability

**Answer:** Option D
**Explanation:** In Bayes' theorem: P(y|X) = posterior, P(y) = prior, P(X|y) = likelihood, P(X) = evidence/marginal probability.

---

**Ques 7** : Why are log probabilities used in Naive Bayes inference instead of raw probabilities?
A. Log probabilities are faster to compute
B. To avoid numerical underflow when multiplying many small probabilities
C. Log probabilities always give higher accuracy
D. To convert the problem into regression

**Answer:** Option B
**Explanation:** Multiplying many probabilities (all < 1) produces extremely small numbers that underflow to 0 in floating-point. Taking logs converts multiplication to addition: `log(P1 × P2) = log(P1) + log(P2)`, avoiding underflow.

---

**Ques 8** : When should you AVOID using Naive Bayes?
A. When the dataset is large
B. When features are highly correlated with each other
C. When doing text classification
D. When the dataset has many classes

**Answer:** Option B
**Explanation:** Naive Bayes assumes feature independence. Highly correlated features cause the algorithm to double-count information, degrading accuracy. For correlated features, Logistic Regression or Decision Trees are better choices.

---

## Laplace Smoothing

**Ques 9** ⭐ : What problem does Laplace Smoothing solve in Naive Bayes?
A. Overfitting on large datasets
B. Zero probability for unseen feature values
C. Slow training time
D. High dimensionality of features

**Answer:** Option B
**Explanation:** If a feature value never appeared in training data, its count = 0, making its probability = 0. This zeroes out the entire product. Laplace Smoothing adds a small count (α=1) to every category so no probability is ever exactly zero.

---

**Ques 10** ⭐ : In Laplace Smoothing, the formula for smoothed likelihood is:
A. `(count + 1) / count(class)`
B. `count / (count(class) + V)`
C. `(count + 1) / (count(class) + V)`
D. `(count + V) / count(class)`

**Answer:** Option C
**Explanation:** `P(X|Y) = (count(X and Y) + α) / (count(Y) + α × V)` where V = number of unique categories. Adding V to denominator ensures probabilities still sum to 1.

---

**Ques 11** : In Laplace Smoothing, what does 'V' represent in the denominator?
A. Total number of training samples
B. Number of unique feature categories (vocabulary size)
C. Number of classes
D. Variance of the feature

**Answer:** Option B
**Explanation:** V = number of unique possible values for that feature (vocabulary size for text, or number of distinct categories). Adding V ensures all probabilities remain valid (sum to 1 after smoothing).

---

**Ques 12** : Laplace Smoothing is applied to which probability in Naive Bayes?
A. Prior probability P(Y)
B. Posterior probability P(Y|X)
C. Likelihood P(X|Y)
D. Evidence P(X)

**Answer:** Option C
**Explanation:** Smoothing is applied to the likelihood P(X|Y) — the conditional probability of each feature given a class. Prior probabilities P(Y) are not smoothed.

---

## Encoding

**Ques 13** ⭐ : Which encoding technique creates a new binary column for each unique category value?
A. Label Encoding
B. One-Hot Encoding
C. Ordinal Encoding
D. Target Encoding

**Answer:** Option B
**Explanation:** One-Hot Encoding creates N binary columns for N categories, with exactly one column set to 1 per row. This eliminates any implied ordering between categories.

---

**Ques 14** ⭐ : Label Encoding is SAFE to use with which type of ML algorithm?
A. Logistic Regression
B. Linear Regression
C. K-Nearest Neighbors
D. Decision Trees

**Answer:** Option D
**Explanation:** Decision Trees split on thresholds, not arithmetic values, so the artificial ordering introduced by Label Encoding doesn't cause false patterns. Linear models (LR, Linear Regression, KNN) are hurt by Label Encoding's implied ordering.

---

**Ques 15** ⭐ : A feature "Education Level" has values: High School, Bachelor's, Master's, PhD. Which encoding should you use?
A. One-Hot Encoding
B. Label Encoding (random assignment)
C. Ordinal Encoding (with correct order specified)
D. No encoding needed

**Answer:** Option C
**Explanation:** Education level has a genuine natural order (High School < Bachelor's < Master's < PhD). Ordinal Encoding with the correct order preserves this meaningful relationship.

---

**Ques 16** : What is the "dummy variable trap" in One-Hot Encoding?
A. Using too many features
B. Redundant column (N-1 columns are enough for N categories)
C. Missing values in encoded columns
D. Encoding numerical features unnecessarily

**Answer:** Option B
**Explanation:** For N categories, you only need N-1 binary columns — the last is perfectly predictable from the others (if all others are 0, it must be 1). Including all N causes multicollinearity in linear models.

---

**Ques 17** : Why is Label Encoding problematic for a "Color" feature (Red, Green, Blue) in Logistic Regression?
A. Logistic Regression can only handle 2 classes
B. It implies Red < Green < Blue, creating a false ordering
C. Colors cannot be features in ML
D. Label Encoding requires too much memory

**Answer:** Option B
**Explanation:** Label Encoding assigns Red=0, Green=1, Blue=2. A linear model infers Blue (2) is "twice as much" as Green (1) — a meaningless relationship. One-Hot Encoding gives each color its own independent binary feature.

---

## Feature Scaling

**Ques 18** ⭐ : StandardScaler transforms data so that:
A. All values are between 0 and 1
B. Mean = 0 and Standard Deviation = 1
C. Median = 0 and IQR = 1
D. All values are positive

**Answer:** Option B
**Explanation:** StandardScaler: `scaled = (value - mean) / std_dev`. Result: mean = 0, std = 1. Also called Z-score normalization.

---

**Ques 19** ⭐ : Which scaler is MOST robust to outliers?
A. MinMaxScaler
B. StandardScaler
C. RobustScaler
D. NormalizerScaler

**Answer:** Option C
**Explanation:** RobustScaler uses median and IQR (interquartile range) instead of mean and std. Since median/IQR are based on the middle 50% of data, extreme outliers don't affect the scaling of other data points.

---

**Ques 20** ⭐ : MinMaxScaler scales features to the range:
A. (-1, 1)
B. (0, 1)
C. (-3, 3)
D. (0, ∞)

**Answer:** Option B
**Explanation:** MinMaxScaler formula: `scaled = (value - min) / (max - min)`. The minimum value maps to 0, maximum maps to 1. Commonly used for neural networks and image pixel normalization.

---

**Ques 21** ⭐ : For which algorithm(s) is Feature Scaling NOT required?
A. KNN and Neural Networks
B. Logistic Regression and Linear Regression
C. Decision Trees and Naive Bayes
D. All algorithms require scaling

**Answer:** Option C
**Explanation:** Decision Trees split on thresholds (unaffected by scale). Naive Bayes computes probabilities/counts (unaffected by scale). KNN, Neural Networks, and regression models ARE affected by scale.

---

**Ques 22** : You have a dataset with most values between 20–80 but one outlier at 5000. Which scaler should you use?
A. MinMaxScaler (to keep everything in [0,1])
B. StandardScaler (standard practice)
C. RobustScaler (ignores the outlier)
D. No scaling needed

**Answer:** Option C
**Explanation:** MinMaxScaler would compress all 20–80 values into a tiny range [0.004, 0.016] because the outlier sets max=5000. StandardScaler's mean/std would be pulled toward the outlier. RobustScaler uses median/IQR, unaffected by the single outlier.

---

**Ques 23** : RobustScaler uses which statistics for scaling?
A. Mean and Standard Deviation
B. Minimum and Maximum
C. Median and Interquartile Range (IQR)
D. Mode and Variance

**Answer:** Option C
**Explanation:** RobustScaler: `scaled = (value - median) / IQR`. IQR = 75th percentile - 25th percentile. These statistics are resistant to outliers because they describe the middle 50% of data.

---

## Decision Trees

**Ques 24** ⭐ : In a Decision Tree, what does Entropy measure?
A. Speed of the algorithm
B. Number of features in the dataset
C. Impurity or randomness in a set of data
D. Distance between data points

**Answer:** Option C
**Explanation:** Entropy measures how mixed/uncertain a dataset is. Entropy = 0 means perfectly pure (all one class). Entropy = 1 means maximum uncertainty (50/50 split). Lower entropy after a split = better split.

---

**Ques 25** ⭐ : Information Gain is calculated as:
A. Entropy(parent) + weighted Entropy(children)
B. Entropy(parent) − weighted average Entropy(children)
C. weighted Entropy(children) − Entropy(parent)
D. Entropy(parent) × weighted Entropy(children)

**Answer:** Option B
**Explanation:** IG = Entropy(parent) − Σ[P(branch) × Entropy(branch)]. A higher IG means the split removes more uncertainty. The feature with highest IG is chosen as the splitting node.

---

**Ques 26** ⭐ : What is the entropy of a dataset where 50% of samples are class A and 50% are class B?
A. 0
B. 0.5
C. 1.0
D. 2.0

**Answer:** Option C
**Explanation:** Entropy = -(0.5 × log₂(0.5)) - (0.5 × log₂(0.5)) = -0.5×(-1) - 0.5×(-1) = 1.0. Maximum entropy occurs at 50/50 split.

---

**Ques 27** : What is the entropy of a pure node (100% one class)?
A. 0
B. 0.5
C. 1.0
D. Undefined

**Answer:** Option A
**Explanation:** Entropy = -(1.0 × log₂(1.0)) - (0 × log₂(0)) = 0. A perfectly pure node has zero entropy — no uncertainty. This is the stopping condition for tree growth.

---

**Ques 28** ⭐ : CART stands for:
A. Clustering and Regression Trees
B. Classification and Regression Trees
C. Conditional and Random Trees
D. Collaborative and Recursive Trees

**Answer:** Option B
**Explanation:** CART = Classification And Regression Trees. It's the algorithm used to build Decision Trees, and can handle both classification (discrete output) and regression (continuous output) problems.

---

**Ques 29** : In a Decision Tree, what are the leaf nodes?
A. The root of the tree (first split)
B. The features used for splitting
C. The final outcome/prediction values
D. The branching conditions

**Answer:** Option C
**Explanation:** Leaf nodes are terminal nodes — they contain the final prediction (class label for classification, value for regression). The path from root to a leaf is the decision rule.

---

**Ques 30** : What is "pruning" in Decision Trees?
A. Adding more features to improve accuracy
B. Removing branches that don't add predictive value to prevent overfitting
C. Splitting nodes further to increase depth
D. Converting the tree to a Random Forest

**Answer:** Option B
**Explanation:** Without pruning, a tree grows until it memorizes every training sample (overfitting). Pruning removes low-value branches via constraints: max_depth, min_samples_leaf, or minimum information gain thresholds.

---

## Linear Regression

**Ques 31** ⭐ : Linear Regression is used for which type of problem?
A. Binary classification
B. Multi-class classification
C. Predicting continuous numerical values
D. Clustering unlabeled data

**Answer:** Option C
**Explanation:** Linear Regression predicts a continuous output (house price, temperature, salary). For classification (discrete outputs), use Logistic Regression or Decision Trees.

---

**Ques 32** ⭐ : The loss function used in Linear Regression is:
A. Binary Cross-Entropy
B. Mean Squared Error (MSE)
C. Hinge Loss
D. Log Loss

**Answer:** Option B
**Explanation:** MSE = (1/n) × Σ(actual - predicted)². Squaring makes all errors positive and penalizes large errors more. This is the standard loss function for regression problems.

---

**Ques 33** : In the equation `y = w₁x₁ + w₂x₂ + b`, what does 'b' represent?
A. The gradient
B. The loss value
C. The bias (intercept)
D. The learning rate

**Answer:** Option C
**Explanation:** 'b' is the bias or intercept — the prediction when all features are zero. In the line equation y = mx + b, it's the y-intercept. It allows the model to shift the output up or down.

---

**Ques 34** : An R² score of 0.85 means:
A. The model makes errors 85% of the time
B. The model explains 85% of the variance in the target variable
C. 85% of features are correlated
D. The model accuracy is 85%

**Answer:** Option B
**Explanation:** R² (coefficient of determination) measures how much of the target's variance the model explains. R²=0.85 is a good fit. R²=1 is perfect (possibly overfitting). R²=0 means the model is no better than predicting the mean.

---

**Ques 35** : Which of the following is TRUE about Linear Regression?
A. It can only handle one input feature
B. It cannot be trained using Gradient Descent
C. The coefficient (weight) tells you the change in output per unit change in that feature
D. It requires categorical features as input

**Answer:** Option C
**Explanation:** Each weight w in `y = Σ wᵢxᵢ + b` represents "the change in predicted output for a one-unit increase in feature xᵢ, holding all other features constant." This interpretability is a key advantage.

---

## Logistic Regression

**Ques 36** ⭐ : Despite its name, Logistic Regression is primarily used for:
A. Predicting continuous values
B. Classification problems
C. Dimensionality reduction
D. Clustering

**Answer:** Option B
**Explanation:** Logistic Regression is a classifier. The "regression" refers to the underlying linear regression it uses internally, but its output is a class probability (0–1) used for classification.

---

**Ques 37** ⭐ : The Sigmoid function outputs values in the range:
A. (-∞, +∞)
B. (-1, 1)
C. (0, 1)
D. (0, ∞)

**Answer:** Option C
**Explanation:** Sigmoid: `σ(z) = 1 / (1 + e^(-z))`. Always outputs between 0 and 1, making it a valid probability. Very negative z → ~0, very positive z → ~1, z=0 → exactly 0.5.

---

**Ques 38** ⭐ : The loss function used in Logistic Regression is:
A. Mean Squared Error
B. Binary Cross-Entropy (Log Loss)
C. Hinge Loss
D. Mean Absolute Error

**Answer:** Option B
**Explanation:** Binary Cross-Entropy = `-[y×log(P) + (1-y)×log(1-P)]`. It heavily penalizes confident wrong predictions (e.g., predicting 0.99 probability for wrong class gets huge loss).

---

**Ques 39** : For multi-class classification in Logistic Regression, which activation function replaces Sigmoid?
A. ReLU
B. Tanh
C. Softmax
D. Leaky ReLU

**Answer:** Option C
**Explanation:** Softmax extends Sigmoid to multiple classes. It outputs a probability distribution over all classes that sums to 1. This is called Multinomial Logistic Regression or Softmax Regression.

---

**Ques 40** : What is the decision boundary in Logistic Regression?
A. The line where all predictions equal 1
B. The line/plane where predicted probability = 0.5
C. The maximum value of the sigmoid function
D. The boundary between training and test data

**Answer:** Option B
**Explanation:** At P=0.5, z=0 (sigmoid output is exactly 0.5). The decision boundary is the set of points where z=0 — a linear boundary (line in 2D, hyperplane in nD). Points on each side get different class predictions.

---

## Neural Networks

**Ques 41** ⭐ : What is a perceptron?
A. A type of Decision Tree
B. A single artificial neuron — the basic unit of a neural network
C. A training algorithm
D. A type of loss function

**Answer:** Option B
**Explanation:** A perceptron is a single neuron: takes inputs, computes weighted sum + bias, applies activation function, outputs result. A neural network = many perceptrons organized in layers.

---

**Ques 42** ⭐ : What is the purpose of an activation function in a neural network?
A. To reduce the number of parameters
B. To introduce non-linearity so the network can learn complex patterns
C. To normalize the input data
D. To set the learning rate

**Answer:** Option B
**Explanation:** Without activation functions, stacking layers only produces a linear transformation — equivalent to a single linear layer. Activation functions add non-linearity, enabling networks to represent complex, non-linear mappings.

---

**Ques 43** ⭐ : In backpropagation, how are weights updated?
A. `new_weight = old_weight + learning_rate × gradient`
B. `new_weight = old_weight - learning_rate × gradient`
C. `new_weight = old_weight × learning_rate`
D. `new_weight = old_weight / gradient`

**Answer:** Option B
**Explanation:** `new_weight = old_weight - learning_rate × gradient`. We subtract the gradient because we want to move DOWNHILL (minimize loss). The gradient points uphill, so we go in the opposite direction.

---

**Ques 44** ⭐ : The number of parameters in a neural network layer with 4 inputs and 3 neurons is:
A. 7
B. 12
C. 15
D. 4

**Answer:** Option C
**Explanation:** Parameters = (inputs × neurons) + neurons (biases) = (4×3) + 3 = 12 + 3 = 15. Each neuron has 4 weights (one per input) + 1 bias = 5 parameters. Three neurons = 15 total.

---

**Ques 45** : In the output layer, which activation function should you use for a regression problem?
A. Sigmoid
B. Softmax
C. ReLU
D. Linear (no activation)

**Answer:** Option D
**Explanation:** Regression predicts continuous unbounded values (house price, temperature). Sigmoid outputs only 0–1, Softmax outputs probabilities, ReLU outputs only non-negative values. Linear activation passes the raw value through — correct for regression.

---

**Ques 46** : Deep Learning differs from regular Machine Learning primarily because it uses:
A. Different programming languages
B. More training data only
C. Multiple hidden layers (deep neural networks)
D. Unsupervised learning

**Answer:** Option C
**Explanation:** Deep Learning = Machine Learning with deep (many-layered) neural networks. The "depth" enables learning hierarchical representations (edges → shapes → objects in images). Regular ML uses shallower models.

---

## KNN

**Ques 47** ⭐ : KNN is called a "lazy learner" because:
A. It produces low-accuracy predictions
B. It does no work during training — computation happens at prediction time
C. It has a slow training algorithm
D. It ignores most training samples

**Answer:** Option B
**Explanation:** KNN simply stores all training data. No model is built during training. All computation (distance calculations, voting) happens when a new prediction is needed. This defers work to prediction time.

---

**Ques 48** ⭐ : Why is Feature Scaling critical before applying KNN?
A. KNN cannot handle unscaled data at all
B. Unscaled features with large ranges dominate distance calculations, making other features irrelevant
C. Scaling speeds up the KNN training phase
D. Scaling reduces the required value of K

**Answer:** Option B
**Explanation:** KNN uses Euclidean distance. A feature with range 0–100,000 vs a feature with range 0–1: the first feature contributes ~100,000× more to distance calculations, effectively ignoring the second feature. Scaling equalizes contribution.

---

**Ques 49** ⭐ : What happens when K is set to 1 in KNN?
A. The algorithm predicts the average of all classes
B. The prediction is based on the single nearest neighbor — prone to overfitting/noise
C. The algorithm becomes equivalent to Naive Bayes
D. The algorithm cannot make predictions

**Answer:** Option B
**Explanation:** K=1 means "predict whatever the single closest training point is." This is highly sensitive to noise — one mislabeled or outlier training point can flip predictions. High variance, low bias.

---

**Ques 50** : The default distance metric used by KNN is:
A. Manhattan Distance
B. Cosine Similarity
C. Euclidean Distance
D. Hamming Distance

**Answer:** Option C
**Explanation:** Euclidean distance = `√(Σ(aᵢ - bᵢ)²)` — straight-line distance in n-dimensional space. This is the sklearn default. Manhattan distance (sum of absolute differences) is the next most common.

---

**Ques 51** : KNN can be used for:
A. Classification only
B. Regression only
C. Both Classification and Regression
D. Clustering only

**Answer:** Option C
**Explanation:** KNN classification: majority vote among K neighbors. KNN regression: average of K neighbors' target values. The same proximity-based logic applies to both problem types.

---

## Gradient Descent

**Ques 52** ⭐ : What does the gradient tell you in Gradient Descent?
A. The current loss value
B. The direction and rate of steepest increase of the loss function
C. The optimal learning rate
D. The number of training iterations needed

**Answer:** Option B
**Explanation:** The gradient is a vector pointing in the direction of steepest ASCENT of the loss function. To minimize loss, we move in the OPPOSITE direction (steepest descent), hence "gradient descent."

---

**Ques 53** ⭐ : What is the effect of a learning rate that is too large?
A. Very slow convergence
B. The model never starts training
C. Loss oscillates or diverges instead of converging
D. The model immediately reaches optimal weights

**Answer:** Option C
**Explanation:** Large learning rate = large steps. The optimizer overshoots the minimum, bouncing past it. Loss goes up and down (oscillates) or increases indefinitely (diverges). The model never settles.

---

**Ques 54** ⭐ : Mini-Batch Gradient Descent uses:
A. One sample per weight update
B. All samples per weight update
C. A small subset (batch) of samples per weight update
D. Randomly selected features per update

**Answer:** Option C
**Explanation:** Mini-batch uses e.g. 32, 64, 128, or 256 samples per step. Faster than full Batch GD (doesn't process all data each step), less noisy than SGD (one sample at a time). Best of both worlds.

---

**Ques 55** : Stochastic Gradient Descent (SGD) updates weights using:
A. The full training dataset
B. A fixed-size batch
C. A single randomly selected training sample
D. Validation data

**Answer:** Option C
**Explanation:** SGD = one random sample per update. Very fast per step but noisy (loss zig-zags). The noise can actually help escape local minima — a property sometimes useful in practice.

---

**Ques 56** : The weight update rule `new_w = old_w - lr × gradient` will move weights toward:
A. Higher loss (gradient ascent)
B. Lower loss (gradient descent)
C. Random direction
D. The initial weight values

**Answer:** Option B
**Explanation:** The gradient points toward higher loss. Subtracting the gradient moves in the opposite direction — toward lower loss. The learning rate (lr) controls the step size.

---

## Activation Functions

**Ques 57** ⭐ : Which activation function should be used in the output layer for binary classification?
A. ReLU
B. Tanh
C. Sigmoid
D. Linear

**Answer:** Option C
**Explanation:** Sigmoid outputs values in (0,1), directly interpretable as a probability. For binary classification ("is this spam?"), you want P(spam) between 0 and 1. Threshold at 0.5 → class prediction.

---

**Ques 58** ⭐ : ReLU activation function is defined as:
A. `1 / (1 + e^(-x))`
B. `max(0, x)`
C. `e^x / Σe^x`
D. `(e^x - e^(-x)) / (e^x + e^(-x))`

**Answer:** Option B
**Explanation:** ReLU = max(0, x). Negative inputs → 0. Positive inputs → pass through unchanged. Simple, fast, avoids vanishing gradients for positive inputs.

---

**Ques 59** ⭐ : Which activation function is used in the output layer for multi-class classification?
A. Sigmoid
B. ReLU
C. Softmax
D. Tanh

**Answer:** Option C
**Explanation:** Softmax converts raw output scores into a probability distribution over all classes (outputs sum to 1). The class with highest probability is the prediction.

---

**Ques 60** ⭐ : What is the "Vanishing Gradient" problem?
A. Gradients become very large and cause numerical overflow
B. Gradients become nearly zero in early layers, preventing those layers from learning
C. The loss function value disappears during training
D. Weights are randomly reset during backpropagation

**Answer:** Option B
**Explanation:** Sigmoid and Tanh produce gradients near 0 for large inputs. During backpropagation, gradients multiply through layers. By layer 1, the gradient is (near-zero)^(depth) ≈ 0. Early layers barely update. ReLU solves this — its gradient is 1 (not near-zero) for positive inputs.

---

**Ques 61** : The "Dying ReLU" problem occurs when:
A. ReLU outputs very large values
B. A neuron always outputs 0 because its weights get stuck in the negative region
C. ReLU causes vanishing gradients
D. ReLU produces non-differentiable outputs

**Answer:** Option B
**Explanation:** If a neuron's input is always negative, ReLU always outputs 0. Gradient of ReLU for negative inputs is 0, so backpropagation can't update the weights — the neuron "dies" and never activates again. Leaky ReLU fixes this.

---

**Ques 62** : Leaky ReLU differs from standard ReLU in that:
A. It outputs values between 0 and 1
B. It allows a small negative output (e.g., 0.01×x) for negative inputs
C. It is only used in the output layer
D. It computes probabilities like Sigmoid

**Answer:** Option B
**Explanation:** Leaky ReLU: output = x if x > 0, else 0.01×x. The small negative slope ensures gradient is never exactly 0, preventing the dying ReLU problem.

---

**Ques 63** : Softmax outputs always:
A. Sum to 0
B. Sum to 1
C. Are all positive but can sum to any value
D. Range between -1 and 1

**Answer:** Option B
**Explanation:** Softmax formula: `e^xᵢ / Σe^xⱼ`. By dividing by the sum of all exponentials, each output is between 0 and 1, and they all sum to 1 exactly — a valid probability distribution.

---

**Ques 64** ⭐ : Which activation function is the DEFAULT choice for hidden layers in modern neural networks?
A. Sigmoid
B. Tanh
C. ReLU
D. Softmax

**Answer:** Option C
**Explanation:** ReLU is the standard default for hidden layers. It's computationally cheap (just a max operation), avoids vanishing gradients, enables deep networks to train successfully. Used in almost all CNNs, MLPs, and most transformers.

---

**Ques 65** : Tanh activation function is zero-centered, which means:
A. All outputs are zero
B. Outputs are symmetric around 0, ranging from -1 to 1
C. The gradient is always zero
D. The function centers the input data at zero

**Answer:** Option B
**Explanation:** Tanh outputs range (-1, 1) with output = 0 when input = 0. Being zero-centered means gradients can be both positive and negative, allowing more efficient weight updates than Sigmoid (which outputs only positive values 0–1).

---

## Quick Tip — Pattern Recognition for MCQs

| "Which type of Naive Bayes for..." | Answer |
|---|---|
| Continuous / bell-curve data | Gaussian NB |
| Word counts / discrete frequencies | Multinomial NB |
| Yes/No, True/False, 0/1 features | Bernoulli NB |

| "Which scaler when..." | Answer |
|---|---|
| Normal distribution, no outliers | StandardScaler |
| Neural networks, fixed range [0,1] | MinMaxScaler |
| Messy data with outliers | RobustScaler |
| Decision Trees | None needed |

| "Which activation for output layer..." | Answer |
|---|---|
| Binary classification | Sigmoid |
| Multi-class classification | Softmax |
| Regression | Linear (none) |
| Hidden layers | ReLU |

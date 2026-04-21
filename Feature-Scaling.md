---
title: "Feature Scaling"
tags:
  - ml-fundamentals
  - preprocessing
  - scaling
date: 2026-04-21
related:
  - "[[Encoding]]"
  - "[[KNN]]"
  - "[[Neural-Networks]]"
  - "[[Gradient-Descent]]"
  - "[[Logistic-Regression]]"
source-count: 3
---

# Feature Scaling

## What it is

Machine learning algorithms don't see feature names — they just see numbers. And when those numbers are on wildly different scales, problems arise. Imagine a dataset predicting house prices with two features: number of bedrooms (1–5) and price in dollars (100,000–900,000). One feature varies by 4, the other by 800,000. Most ML algorithms treat large numbers as more "important" just by default, which is wrong.

**Feature Scaling** (also called **normalization** or **standardization**) is the process of transforming numeric features so they're on comparable scales. It doesn't change the *relationships* between data points — just the units they're measured in.

Think of it as converting units. If you have height in centimeters and weight in pounds, they're on completely different scales. Scaling converts everything into a common "unit" so the algorithm can compare them fairly. You wouldn't say a 180 cm person is "heavier" than a 70 kg person just because 180 > 70 — that would be mixing up units. Scaling fixes this for ML.

There are three main scalers, each suited to different data characteristics.

## How it works

### Standard Scaler (Z-score Normalization)
Transforms data so the **mean becomes 0** and **standard deviation becomes 1**.

```
scaled_value = (value - mean) / standard_deviation
```

**What this produces:** Most values fall between -3 and +3. The distribution shape stays the same — only the center (0) and spread (1) change.

**Example:** Ages with mean=35, std=10. Age 45 → (45-35)/10 = **1.0**. Age 25 → (25-35)/10 = **-1.0**. Age 35 → 0.

**Best for:** Data that follows a **bell curve** (normal distribution). Algorithms that assume normally distributed data: Linear Regression, Logistic Regression, PCA.

**Weakness:** Sensitive to outliers. A single extreme value (e.g., someone 130 years old in an age dataset) shifts the mean and std, distorting the scaling for everyone else.

### Min-Max Scaler (Normalization)
Scales all values to fit within a fixed range, typically **[0, 1]**.

```
scaled_value = (value - min) / (max - min)
```

**What this produces:** The minimum value becomes 0, the maximum becomes 1, everything else is proportionally between them.

**Example:** Ages ranging 18–90. Age 18 → 0.0. Age 90 → 1.0. Age 54 → (54-18)/(90-18) ≈ **0.5**.

**Best for:** Algorithms that need data in a specific range: Neural Networks (pixel values 0–255 → 0–1), image processing. Also good when you know the min/max boundaries of your data are meaningful.

**Weakness:** Extremely sensitive to outliers. One outlier at 200 (when everyone else is 18–90) makes age 90 scale to (90-18)/(200-18) ≈ 0.40 — the entire distribution gets compressed into a small range.

### Robust Scaler
Scales using the **median** and **interquartile range (IQR)** instead of mean and std.

```
scaled_value = (value - median) / IQR
```
Where IQR = 75th percentile - 25th percentile (the middle 50% of the data).

**What this produces:** The median becomes 0. The middle 50% of the data spans roughly [-0.5, 0.5]. Outliers still get scaled, but they don't affect the scaling of the main data.

**Example:** Salaries with median=50,000 and IQR=20,000. Salary 60,000 → (60000-50000)/20000 = **0.5**. A CEO earning 5,000,000 → (5M-50k)/20k = **247.5** — it scales to a large number but doesn't corrupt the scaling of regular salaries.

**Best for:** Real-world messy data with outliers. The most "safe" choice when you don't know much about your data's distribution.

## Comparison Table

| | Standard Scaler | Min-Max Scaler | Robust Scaler |
|---|---|---|---|
| Centers at | Mean (0) | Minimum (0) | Median (0) |
| Uses | Mean & Std Dev | Min & Max | Median & IQR |
| Output range | ~[-3, 3] | [0, 1] | Varies |
| Outlier impact | High | Very High | Low |
| Best for | Normal distribution | Neural nets, images | Messy real-world data |

## Why it matters

**KNN** is the most obvious example: it measures distance between data points. If one feature ranges 0–1 and another ranges 0–100,000, the second feature dominates every distance calculation. The first feature becomes irrelevant. Scaling fixes this.

**Gradient Descent** (the training mechanism for most neural networks and logistic regression) converges much faster on scaled data. Unscaled data creates elongated "valleys" in the loss landscape that make gradient descent take many more steps to find the minimum.

**Algorithms that DON'T need scaling:** Decision Trees and Naive Bayes are not affected by scaling because they make decisions based on thresholds or counts/probabilities — not arithmetic on the raw values.

As a programmer analogy: it's like normalizing database query times before comparing. If one query takes 2ms and another takes 200ms, the 200ms query always dominates any comparison. Scaling puts both on a relative scale (e.g., "2× the median" vs "20× the median") so they can be compared meaningfully.

## Concrete examples

**Example 1: KNN on medical data**
Two features: age (20–80) and blood pressure (60–180). Without scaling, blood pressure has higher absolute variance and dominates the distance metric. A 30-year-old with BP=120 seems "close" to a 70-year-old with BP=122 just because BP values are similar, even though their ages are very different. After scaling, both features contribute equally.

**Example 2: Neural network training**
Image pixels range 0–255. Neural networks trained on raw pixel values converge slowly because gradients in the early layers are huge. Scaling to [0, 1] with MinMaxScaler makes training much faster and more stable.

**Example 3: Real estate with outliers**
A dataset of house prices has 99 houses worth $200k–$500k and one mansion worth $50 million. MinMaxScaler would compress all 99 normal houses into a tiny range (0.004 to 0.01) because the mansion sets the maximum. RobustScaler uses the median and IQR of the main cluster — the mansion scales to a huge number but doesn't distort the scaling of normal houses.

## Evidence from sources

Scikit-learn's own documentation on scaling (the `plot_all_scaling` example) visually demonstrates that StandardScaler and MinMaxScaler are both "very sensitive to the presence of outliers" — they explicitly recommend RobustScaler for datasets with outliers.

The Medium article by Sarp Nalcin states: "RobustScaler is your safest bet when working with messy and skewed real-world data" — and confirms MinMaxScaler is standard for neural networks and image processing pipelines.

The MachineLearningMastery article confirms that for skewed data, the choice of scaler matters significantly: "MinMax vs Standard vs Robust Scaler: Which One Wins for Skewed Data?" concludes RobustScaler wins for heavily skewed distributions.

> "The centering and scaling statistics of RobustScaler are based on percentiles and are therefore not influenced by a small number of very large marginal outliers."
> — scikit-learn documentation

## Connections to other concepts

- [[KNN]] — Scaling is critical; KNN uses distance metrics directly affected by feature magnitude
- [[Neural-Networks]] — MinMaxScaler is standard for image data; scaling significantly improves training speed via gradient descent
- [[Gradient-Descent]] — Unscaled features create difficult optimization landscapes; scaling helps convergence
- [[Logistic-Regression]] — StandardScaler recommended for well-behaved data; improves coefficient interpretability
- [[Encoding]] — Encoding comes before scaling in the preprocessing pipeline; encoded categorical columns may need different treatment than continuous ones

## Common misconceptions

- **Misconception:** Scaling changes your data and makes the model less interpretable.
  **Reality:** Scaling doesn't change the *relative* relationships between data points. After training, you can always reverse the scaling (inverse_transform) to interpret predictions in original units.

- **Misconception:** Always use StandardScaler.
  **Reality:** StandardScaler assumes roughly normal distributions. For data with heavy outliers, RobustScaler is better. For neural networks on bounded data, MinMaxScaler is preferred.

- **Misconception:** Decision Trees need scaling.
  **Reality:** Decision Trees split on thresholds ("is feature X > 50?"), not on arithmetic of raw values. Scaling doesn't help or hurt them. You can skip it for tree-based models.

## Questions to explore

- Why does gradient descent converge faster with scaled data? (Hint: think about the shape of the loss surface)
- What happens if you scale your training data but forget to apply the same scaling to your test/production data?
- Can you mix scaled and unscaled features? What would happen?

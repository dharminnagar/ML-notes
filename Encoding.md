---
title: "Encoding"
tags:
  - ml-fundamentals
  - preprocessing
  - encoding
date: 2026-04-21
related:
  - "[[Feature-Scaling]]"
  - "[[Naive-Bayes]]"
  - "[[Decision-Trees]]"
  - "[[Logistic-Regression]]"
source-count: 3
---

# Encoding

## What it is

Machine learning algorithms are, at their core, math. They deal in numbers — multiplications, additions, comparisons. But real-world data is full of **categories**: colors, city names, job titles, shirt sizes. "Red," "New York," "Engineer," "Medium" — none of these are numbers.

**Encoding** is the process of converting categorical data into a numerical format that an ML algorithm can actually work with.

As a programmer, think of it as **serialization**: you need to convert your rich data type (string/enum) into a format the algorithm's "API" accepts (numbers/arrays). But unlike simple serialization, the encoding choice matters — it can change the algorithm's behavior and accuracy significantly.

The core challenge is this: if you just assign "Red=1, Green=2, Blue=3," you're implying that Blue (3) is somehow "3 times" Red (1), or that Green is "between" Red and Blue. For many algorithms, this ordering that you just invented will confuse the model into finding fake patterns. Different encoding strategies solve this differently.

There are three main encoding approaches, each suited to different situations.

## How it works

### Label Encoding
Assign each unique category a unique integer.

```
Red   → 0
Green → 1
Blue  → 2
```

**How:** Python's `sklearn.preprocessing.LabelEncoder` does this automatically.

**Problem:** Imposes an artificial ordering. The algorithm sees `2 > 1 > 0` and assumes Blue > Green > Red, which is meaningless for colors. This causes linear models (like Linear Regression or Logistic Regression) to infer fake relationships.

**When to use:** Only safe with **tree-based algorithms** (Decision Trees, Random Forest) that split on thresholds, not arithmetic. Trees ask "is value <= 1?" which doesn't assume ordering in the same harmful way. Also correct when the data genuinely has a natural order (see Ordinal Encoding).

### One-Hot Encoding (OHE)
Create a new binary column for each unique category value. For each row, exactly one column is 1 and the rest are 0.

```
Original column "Color":
Red   → [1, 0, 0]   (Red=1, Green=0, Blue=0)
Green → [0, 1, 0]
Blue  → [0, 0, 1]
```

**How:** `sklearn.preprocessing.OneHotEncoder` or `pandas.get_dummies()`.

**Why it works:** No ordering is implied. The algorithm sees three completely separate binary features. "Is it Red? Is it Green? Is it Blue?" — all independent.

**Problem 1 — Dimensionality explosion:** If a column has 1000 unique values (like city names), you get 1000 new columns. This bloats your dataset.

**Problem 2 — Dummy variable trap:** You only need N-1 columns for N categories (if Red=0 and Green=0, you know it must be Blue). The last column is redundant. Most implementations handle this with a `drop_first=True` option.

**When to use:** Most ML algorithms that do arithmetic — Logistic Regression, Neural Networks, KNN, SVM. Low cardinality (few unique values like gender, day of week).

### Ordinal Encoding
Like Label Encoding, but you **manually specify the correct order**.

```
"Size" column:
Small  → 0
Medium → 1
Large  → 2
XLarge → 3
```

Here the order is real and meaningful. The encoding preserves a genuine relationship.

**How:** `sklearn.preprocessing.OrdinalEncoder` with a `categories` parameter to specify order.

**When to use:** When categories have a natural, meaningful order: education level (High School < Bachelor's < Master's < PhD), satisfaction ratings (Poor < Fair < Good < Excellent), shirt sizes.

## Why it matters

Encoding is not optional — it's a required preprocessing step for any dataset with categorical features. Getting it wrong is a silent bug: the algorithm will train and produce a model, but that model will have learned false patterns from the artificial ordering you imposed.

As a programmer analogy: imagine sorting a list of HTTP status codes by their integer value — 200, 301, 404, 500. If an algorithm then infers "500 errors are 2.5× more significant than 200 OK responses" purely based on the number, that's encoding gone wrong. One-Hot Encoding would have given each status code its own column, preventing that inference.

Encoding decisions also interact with algorithm choice:
- Naive Bayes works well with categorical data but typically expects numeric input
- Neural Networks and KNN require OHE or proper numeric encoding (they do arithmetic on features)
- Decision Trees are more forgiving of Label Encoding

## Concrete examples

**Example 1: Predicting salary from job title**
You have a "Department" column: HR, Engineering, Marketing, Sales. Label Encoding gives HR=0, Engineering=1, Marketing=2, Sales=3. A linear model would infer "Sales employees earn 3× more than HR" — false. One-Hot Encoding creates 4 (or 3) columns: is_HR, is_Engineering, is_Marketing. Each gets its own weight. Correct.

**Example 2: Movie rating prediction**
You have user ratings: "Terrible," "Bad," "Neutral," "Good," "Excellent." This is ordinal — use Ordinal Encoding with the correct order 0-4. A model can then correctly learn that "Good" is closer to "Excellent" than to "Terrible."

**Example 3: The car theft dataset (from PDF)**
The features Color (Red/Yellow), Type (Sports/SUV), and Origin (Domestic/Imported) are all categorical. For Naive Bayes, these are used directly as category labels for probability counting. For a neural network, you'd need to One-Hot encode them first.

## Evidence from sources

The Analytics Vidhya article confirms the core tradeoff: "Label Encoding assigns each category a unique integer. However, it may unintentionally imply an order among categories when none exists." One-Hot Encoding "tackles this by creating a separate column for each class."

The Towards Data Science article on encoding techniques notes: "One-hot encoding works well with algorithms that do not assume ordinality such as logistic regression, neural networks and KNN" — aligning with the PDF's context where features are passed to different classifier types.

The Wikipedia article on additive smoothing (cross-referenced with [[Laplace-Smoothing]]) demonstrates how the number of unique encoded categories (V) directly feeds into the smoothing formula for Naive Bayes — the two topics are linked.

> "Label Encoding assigns each category a unique integer. However, it may unintentionally imply an order among categories when none exists."
> — Analytics Vidhya, One Hot Encoding vs Label Encoding

## Connections to other concepts

- [[Feature-Scaling]] — After encoding, you may also need to scale. One-hot encoded features are already in [0,1], but combined with continuous features, scaling may still be needed
- [[Naive-Bayes]] — Naive Bayes uses category counts directly; encoding determines how categories are identified
- [[Decision-Trees]] — Less sensitive to encoding type; can handle label-encoded categories without inferring false ordering
- [[Logistic-Regression]] — Requires proper encoding (OHE recommended) since it performs arithmetic on feature values
- [[Neural-Networks]] — Always requires numeric input; OHE is the standard approach

## Common misconceptions

- **Misconception:** Encoding is just a formatting step, it doesn't affect accuracy.
  **Reality:** Using Label Encoding when OHE is appropriate can significantly degrade model accuracy by introducing false ordinal relationships.

- **Misconception:** Always use One-Hot Encoding.
  **Reality:** OHE creates many columns for high-cardinality data. Label Encoding is fine for tree-based models. Ordinal Encoding is correct for ordered categories. Choose based on the algorithm and data.

- **Misconception:** You can skip encoding for Naive Bayes since it works with categories.
  **Reality:** Python implementations still need numeric input. You may use LabelEncoder or simply map categories to integers — but the probability calculation is on the categories, not the numbers.

## Questions to explore

- For a column with 500 unique city names, what's better than One-Hot Encoding? (Look up "target encoding" or "frequency encoding")
- What is the "dummy variable trap" and exactly why does it cause problems in linear models?
- Can you combine encoding methods — OHE for some columns, Ordinal for others — in a single pipeline?

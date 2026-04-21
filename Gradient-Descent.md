---
title: Gradient Descent
tags:
  - ml-fundamentals
  - optimization
  - training
date: 2026-04-21
related:
  - "[[Neural-Networks]]"
  - "[[Linear-Regression]]"
  - "[[Logistic-Regression]]"
  - "[[ML-Fundamentals/Activation-Functions]]"
source-count: 3
---

# Gradient Descent

## What it is

Gradient Descent is the core **optimization algorithm** used to train most ML models. It's the mechanism by which a model "learns" — it's how Neural Networks, Logistic Regression, and Linear Regression actually find the right weights.

The intuition: imagine you're blindfolded on a hilly landscape and your goal is to find the lowest valley. You can feel the slope under your feet. So you take a step in whichever direction is going downhill. Repeat. Eventually you reach the bottom. That's gradient descent.

In ML, the "landscape" is the **loss function** — a measure of how wrong your model currently is. The "hills and valleys" represent different weight values. The "lowest valley" is where the loss is minimized — where your model makes the best predictions. Gradient descent finds that valley by iteratively nudging the weights downhill.

The word "gradient" means slope (how steeply the loss function is rising or falling at the current point). "Descent" means we're going down (minimizing). Together: we use the slope information to take steps downward.

As a programmer: think of it as an optimizer in the same way you'd optimize a function with too many variables to solve analytically. You can't enumerate all possible weight combinations (a network with 1M weights has an astronomically large search space), so you use gradient information to guide the search efficiently.

## How it works

**Step 1 — Start with random weights**
Initialize all weights randomly (or with a smart initialization scheme like Xavier/He initialization).

**Step 2 — Forward pass**
Compute predictions with current weights.

**Step 3 — Compute loss**
How wrong are the predictions?
- Regression: `MSE = (1/n) × Σ(actual - predicted)²`
- Classification: `Cross-Entropy = -Σ y × log(ŷ)`

**Step 4 — Compute gradient**
Use calculus (chain rule) to find: "if I increase each weight by a tiny amount, how much does the loss increase or decrease?"

The gradient is a vector — one number per weight — telling you the direction of steepest ascent. To descend, you go in the **opposite** direction.

For backpropagation in neural networks (from the PDF):
```
d(error)/dw1 = -2 × (target - predicted) × input1
```
This tells you exactly how to adjust w1 to reduce error.

**Step 5 — Update weights**
```
new_weight = old_weight - learning_rate × gradient
```
The **learning rate** (α) controls step size. This is the most critical hyperparameter.

**Step 6 — Repeat**
Go back to Step 2. Repeat for many iterations (epochs) until loss is minimized (or stops improving significantly).

### The Learning Rate — The Most Important Hyperparameter

**Too small (α = 0.000001):** Takes tiny steps. Will eventually find the minimum, but may take millions of iterations. Painfully slow.

**Too large (α = 10):** Takes giant steps. Overshoots the minimum. Loss bounces up and down and may diverge (go to infinity). The model never converges.

**Just right (α ≈ 0.001):** Steady progress toward minimum. The standard starting point.

**Adaptive optimizers** (Adam, RMSProp, AdaGrad) automatically adjust the learning rate per parameter during training. Adam is the default for most neural networks. The PDF mentions RMSProp specifically.

### Three Variants

**Batch Gradient Descent:**
Use ALL training samples to compute the gradient before taking one step. Most accurate gradient estimate, but very slow for large datasets.

**Stochastic Gradient Descent (SGD):**
Use ONE random sample to compute the gradient and immediately take a step. Very noisy (zig-zags a lot), but each step is fast. Can escape local minima due to noise.

**Mini-Batch Gradient Descent:**
Use a small batch (32, 64, 128, 256 samples) per step. Best of both worlds — faster than full batch, less noisy than SGD. This is what's used in practice for most deep learning.

### Local vs Global Minima
A "valley" might be a local minimum (lowest in its neighborhood) but not the global minimum (lowest everywhere). For convex loss functions (Linear Regression, Logistic Regression), there's only one minimum — gradient descent is guaranteed to find it. For neural networks, the loss landscape has many local minima and saddle points. Modern neural networks are large enough that most local minima are "good enough."

## Why it matters

Without Gradient Descent, training complex models would be impossible. A neural network with 1 million weights has 1 million dimensions in its loss landscape. You can't search this space by enumeration. Gradient descent scales to any number of parameters because at each step, it only needs the gradient (one backward pass), not a global view of the landscape.

Every major ML advancement — deep learning, transformers (GPT, BERT), reinforcement learning — relies on gradient descent as the training mechanism. It's the engine that powers modern AI.

The main insight that makes it practical: **backpropagation** efficiently computes the gradient for all weights in a neural network with just one backward pass. Without this algorithm (discovered/popularized in 1986), deep learning wouldn't be feasible.

## Concrete examples

**Example 1: Linear Regression with gradient descent**
Model: `y = w×x + b`. Loss: MSE. Start with w=0, b=0. For each batch of samples: compute predictions, compute MSE, compute gradients for w and b, update. After 1000 iterations with learning_rate=0.01, the model finds the best-fit line.

**Example 2: Neural network training (from the PDF)**
```
predicted_output = 0.52, target = 0.8, learning_rate = 0.1
error = (0.8 - 0.52)² = 0.0784
gradient for w1: -0.056, gradient for w2: -0.28
new_w1 = 0.2 - (0.1 × -0.056) = 0.2056  (moved toward 0.8!)
new_w2 = 0.8 - (0.1 × -0.28) = 0.828
```
After thousands of such updates, the network learns to output values close to the target.

**Example 3: Learning rate too high**
Learning rate = 5. Loss after each step: 2.3 → 1.9 → 2.5 → 1.8 → 3.1 → ... (bouncing). The optimizer overshoots the valley each time and never settles. Reduce learning rate to 0.001: 2.3 → 2.1 → 1.9 → 1.7 → ... (steady decrease).

## Evidence from sources

The PDF (AI_4.3.pdf) provides an explicit numerical backpropagation example showing gradient computation (`d(error)/dw1 = -2 × (to - po) × IV`) and weight update (`new_wt = old_wt - learning_rate × gradient`). It also mentions the RMSProp optimizer — an adaptive learning rate variant.

IBM's article on gradient descent states: "Gradient descent works by repeatedly nudging a model's parameters in the direction that reduces error, and the size of that nudge is your learning rate." The blindfolded-on-hills analogy comes from this source.

The DigitalOcean article on optimization confirms the three variants (Batch, SGD, Mini-Batch) and notes: "there's no universal 'correct' learning rate — start with 1e-3 (0.001), watch your loss curve, and adjust."

> "Gradient descent is an optimization algorithm used to minimize some function by iteratively moving in the direction of steepest descent as defined by the negative of the gradient."
> — IBM, What is Gradient Descent?

## Connections to other concepts

- [[Neural-Networks]] — Gradient descent + backpropagation is how neural networks learn; they are inseparable
- [[Linear-Regression]] — Gradient descent is one of two ways to train it (the other is the analytical Normal Equation)
- [[Logistic-Regression]] — No closed-form solution exists for logistic regression; gradient descent is required
- [[ML-Fundamentals/Activation-Functions]] — Must be differentiable (smooth) for gradients to be computable; ReLU's derivative is simple (0 or 1)
- [[Feature-Scaling]] — Unscaled features create elongated loss landscapes where gradient descent converges much more slowly

## Common misconceptions

- **Misconception:** Gradient descent always finds the best possible solution.
  **Reality:** It finds a local minimum, not necessarily global minimum. For convex problems (Linear Regression), this is fine. For neural networks, the local minimum found is usually good enough.

- **Misconception:** Smaller learning rate is always safer.
  **Reality:** Too small = too slow, may get stuck in poor local minima (never escapes), and wastes compute. Balance is key.

- **Misconception:** You need to understand calculus deeply to use gradient descent.
  **Reality:** ML frameworks (TensorFlow, PyTorch) compute gradients automatically via "autograd." You define the loss function and the framework figures out all the gradients. You need conceptual understanding, not calculus expertise.

## Questions to explore

- What is the difference between Adam and SGD optimizers, and when would you choose each?
- What is a "learning rate schedule" and why would you reduce learning rate during training?
- How does momentum in SGD prevent the optimizer from getting stuck in shallow local minima?

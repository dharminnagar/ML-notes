---
title: "Activation Functions"
tags:
  - ml-fundamentals
  - neural-networks
  - deep-learning
date: 2026-04-21
related:
  - "[[Neural-Networks]]"
  - "[[Gradient-Descent]]"
  - "[[Logistic-Regression]]"
source-count: 3
---

# Activation Functions

## What it is

An activation function is a mathematical function applied to each neuron's output in a neural network. Without it, no matter how many layers you stack, the entire network would be mathematically equivalent to a single linear transformation — it would just be one big linear regression, incapable of learning complex patterns.

The problem: a series of linear operations is still linear. If layer 1 does `y = 2x + 1` and layer 2 does `y = 3y + 2`, the composed result is `y = 6x + 5` — still linear. You can stack 100 layers and you still just get a linear function. No amount of layering helps.

The fix: inject **non-linearity** between layers. An activation function introduces this non-linearity by being, itself, non-linear. After each layer's weighted sum, apply the activation function. Now when you stack layers, the combination is genuinely complex and can represent any function (the "universal approximation theorem").

Think of it like a transistor in a circuit. A transistor isn't just a wire — it either amplifies or blocks a signal based on input (a non-linear behavior). Without transistors, you couldn't build a computer — you'd just have wires. Activation functions are the "transistors" of neural networks.

Each activation function has different properties, advantages, and ideal use cases. Choosing the right one matters.

## How it works

### Sigmoid

```
σ(x) = 1 / (1 + e^(-x))
```

**Output range:** (0, 1) — always between 0 and 1.

**What it does:** Maps any real number to a smooth curve between 0 and 1. Very negative numbers → nearly 0. Very positive numbers → nearly 1. Zero → exactly 0.5.

**Strengths:**
- Natural probability interpretation (output IS a probability)
- Smooth and differentiable everywhere (good for gradient descent)

**Weaknesses:**
- **Vanishing gradient problem**: For very large or very small inputs, the gradient is nearly zero. During backpropagation, these near-zero gradients get multiplied through layers. By the time you reach the early layers, the gradient is essentially 0 — those layers barely learn. This makes training deep networks very slow.
- **Not zero-centered**: All outputs are positive (0–1), causing gradient updates to always push in the same direction, slowing convergence.

**Use when:** Output layer for binary classification. Rarely used in hidden layers anymore.

### Tanh (Hyperbolic Tangent)

```
tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))
```

**Output range:** (-1, 1) — zero-centered!

**What it does:** Similar shape to sigmoid, but centered at 0. Negative inputs → negative outputs, zero → zero, positive inputs → positive outputs.

**Strengths:**
- Zero-centered: gradients can be both positive and negative, allowing more efficient learning than Sigmoid
- Still smooth and differentiable

**Weaknesses:**
- Still has the vanishing gradient problem for large inputs

**Use when:** Hidden layers when zero-centering matters (LSTMs, RNNs often use tanh).

### ReLU (Rectified Linear Unit)

```
ReLU(x) = max(0, x)
```

**Output range:** [0, ∞) — zero or positive.

**What it does:** The simplest non-linear activation. If input is negative → output 0. If input is positive → output equals input. Literally: "if negative, kill it; if positive, pass it through."

**Strengths:**
- **No vanishing gradient** for positive inputs (gradient is just 1)
- Computationally trivial (just a threshold comparison)
- Sparse activation (many neurons output 0, making the network efficient)
- Works extremely well in practice for deep networks

**Weaknesses:**
- **Dying ReLU problem**: If a neuron gets stuck outputting 0 (negative inputs), its gradient is always 0. The weight never updates. The neuron "dies." Can happen with high learning rates or large negative biases.

**Use when:** Hidden layers in almost all modern neural networks. Default choice.

### Leaky ReLU

```
LeakyReLU(x) = x if x > 0, else 0.01×x
```

**Output range:** (-∞, ∞) — allows small negative outputs.

**What it does:** Like ReLU but instead of killing negative inputs entirely, allows a small negative slope (0.01). This prevents the dying ReLU problem.

**Use when:** When you're experiencing dying ReLU issues. Common in deeper networks.

### Softmax

```
Softmax(xᵢ) = e^xᵢ / Σ e^xⱼ   (for all j)
```

**Output range:** (0, 1) for each neuron, and they all **sum to 1**.

**What it does:** Takes a vector of raw scores and converts them into a probability distribution. The largest score gets the highest probability, and all probabilities sum to 1. Essentially a "normalized exponential."

**Example:**
```
Raw scores: [2.0, 1.0, 0.5]
Softmax: [e^2/(e^2+e^1+e^0.5), e^1/..., e^0.5/...]
       = [0.659, 0.242, 0.099]  ← sums to 1!
```

**Use when:** Output layer for multi-class classification. Each output neuron represents a class probability.

### Which Activation Function Where?

| Location | Use |
|---|---|
| Hidden layers (general) | ReLU (default) |
| Hidden layers (very deep) | Leaky ReLU or ELU |
| Output — binary classification | Sigmoid |
| Output — multi-class classification | Softmax |
| Output — regression | Linear (no activation) |

From the PDF: "Binary Classification: Use Sigmoid. Multi-class: Use Softmax. Regression: Use linear activation."

## Why it matters

The activation function is what gives neural networks their power. The research history tells the story:

- **1980s-2000s**: Sigmoid and Tanh were used. Deep networks couldn't be trained because of vanishing gradients. Anything more than 2-3 layers failed.
- **2012**: AlexNet used **ReLU** for the first time in a competition-winning deep CNN. Training became feasible for networks 8+ layers deep. This sparked the deep learning revolution.

The choice of activation function directly affects:
1. **Whether the network can learn at all** (vanishing gradients)
2. **How fast it converges** (ReLU trains much faster than Sigmoid)
3. **What patterns it can represent** (output range and shape)

## Concrete examples

**Example 1: Sigmoid for spam classification**
Output layer neuron for binary spam/not-spam. Raw score from the network: z = 4.2. Sigmoid(4.2) = 1/(1+e^(-4.2)) ≈ 0.985. "98.5% probability this is spam." Apply threshold 0.5 → classify as spam.

**Example 2: Softmax for digit recognition**
Output layer for 10 digits (0–9). 10 neurons with raw scores: [1.2, -0.5, 3.8, 0.2, ...]. Softmax converts these to probabilities: [0.04, 0.008, 0.88, 0.015, ...]. The network is 88% confident this is a "2." Pick the highest probability class.

**Example 3: ReLU in hidden layers**
A hidden neuron computes z = -2.3 (negative, likely irrelevant features for this example). ReLU(-2.3) = 0. This neuron doesn't fire. Another neuron: z = 0.7. ReLU(0.7) = 0.7. Passes through. This sparsity makes networks efficient — most neurons are inactive for any given input.

## Evidence from sources

The PDF (AI_4.3.pdf) explicitly maps activation functions to problem types: "Regression Problem — Use linear Activation function. Binary Classification — Use Sigmoid Activation function. Multi-class — Use Softmax." This is the practical guide for choosing output activations.

GeeksforGeeks confirms the vanishing gradient problem of Sigmoid and Tanh: "Sigmoid gives rise to a problem of 'vanishing gradients' because its output isn't zero centered." And for ReLU: "less susceptible to the vanishing gradient problem during neural network training."

V7Labs' article on activation functions provides the most complete taxonomy: 12 types with use cases, and confirms ReLU is the standard default for hidden layers in modern networks.

> "Activation functions are an integral building block of neural networks that transform the input signal of a node into an output signal — without activation functions, neural networks would be restricted to modeling only linear relationships."
> — DataCamp, Introduction to Activation Functions

## Connections to other concepts

- [[Neural-Networks]] — Activation functions are a core component of every layer; they define what each layer can represent
- [[Gradient-Descent]] — Activation functions must be differentiable for backpropagation to work; ReLU's derivative (0 or 1) is trivially computed
- [[Logistic-Regression]] — Sigmoid activation IS logistic regression; Logistic Regression is a 1-layer neural network with sigmoid output

## Common misconceptions

- **Misconception:** ReLU is always better than Sigmoid.
  **Reality:** In hidden layers, yes. At the output layer for binary classification, Sigmoid is correct — you need a probability, and ReLU's unbounded output doesn't give you that.

- **Misconception:** Vanishing gradients are no longer a problem.
  **Reality:** They're mitigated (via ReLU, batch normalization, residual connections) but still a consideration in very deep networks or RNNs.

- **Misconception:** All activation functions are differentiable everywhere.
  **Reality:** ReLU is NOT differentiable at x=0 (it has a sharp corner). In practice, the gradient at x=0 is defined as either 0 or 1 by convention, and this works fine.

## Questions to explore

- What is batch normalization and how does it help with training stability alongside activation functions?
- Why does Softmax use exponentials rather than just dividing by the sum? (Hint: it amplifies differences and creates sharper probability distributions)
- What is the ELU (Exponential Linear Unit) and how does it address the dying ReLU problem differently from Leaky ReLU?

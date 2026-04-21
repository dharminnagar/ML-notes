---
title: Neural Networks
tags:
  - ml-fundamentals
  - deep-learning
  - neural-networks
  - supervised-learning
date: 2026-04-21
related:
  - "[[Logistic-Regression]]"
  - "[[ML-Fundamentals/Activation-Functions]]"
  - "[[Gradient-Descent]]"
  - "[[Linear-Regression]]"
source-count: 4
---

# Neural Networks

## What it is

A Neural Network (also called an **Artificial Neural Network** or **ANN**) is a machine learning model loosely inspired by how the brain works. The brain contains billions of neurons that fire signals to each other; an ANN contains computational "neurons" (simple math units) connected together in layers.

The key idea: a single neuron can only learn simple (linear) patterns. But when you stack many neurons in layers, and add **activation functions** between layers, the network can learn arbitrarily complex patterns — images, speech, language, game strategies.

Think of it like this: you can build a complex shape from simple LEGO bricks. Each LEGO brick (neuron) is simple. But connected in the right way, you can build anything. The "training" process figures out how to connect and configure those bricks.

What makes neural networks powerful is **depth** — multiple hidden layers. Each layer learns increasingly abstract representations of the data. In an image classifier, early layers might detect edges, middle layers detect shapes, and final layers detect objects. This is why "deep" neural networks (many layers) are called **Deep Learning**.

## How it works

### The Basic Unit — A Neuron (Perceptron)

A single neuron does three things:
1. **Takes inputs** (one or many numbers)
2. **Computes a weighted sum** plus a bias
3. **Applies an activation function** and sends output to the next layer

```
z = w₁×input₁ + w₂×input₂ + ... + wₙ×inputₙ + bias
output = activation_function(z)
```

From the PDF: `Z = W1×In1 + W2×In2 + W3×In3 + W4×In4 + W5×In5 + b`

This is identical to Linear Regression — except we apply an activation function to introduce non-linearity. Without activation functions, stacking layers would still be linear, giving no benefit over a single layer.

### Network Structure

A Neural Network has three types of layers:

**Input layer** — One neuron per feature. If your data has 10 columns, you have 10 input neurons. No computation happens here; it just passes values to the next layer.

**Hidden layer(s)** — Where learning happens. You choose how many layers and how many neurons per layer. More neurons and layers = more capacity to learn complex patterns, but also more risk of overfitting and slower training.

**Output layer** — One neuron per class (classification) or one neuron (regression). Uses sigmoid for binary classification, softmax for multi-class, or linear activation for regression.

### Counting Parameters

The number of learnable weights in a layer:
```
Parameters = (inputs × neurons) + neurons (for biases)
```

From the PDF example: `3×4 + 4 = 16 parameters` in a layer with 3 inputs and 4 neurons.
Next layer: `4×4 + 4 = 20 parameters`. Output layer: `4×2 + 2 = 10 parameters`.
Total: 46 parameters. A GPT-4 class model has ~1 trillion parameters.

### Forward Pass — Making a Prediction

Data flows left to right through the network. Each layer transforms the data:
1. Compute weighted sum for each neuron
2. Apply activation function
3. Output becomes input to next layer
4. Final layer produces prediction

### Backward Pass — Learning (Backpropagation)

After a forward pass, compare prediction to actual output using a loss function (MSE for regression, cross-entropy for classification). Then:

1. **Compute error**: `error = (target - predicted)²`
2. **Compute gradients**: Use the chain rule from calculus to find how much each weight contributed to the error. Work backwards from output layer to input layer.
3. **Update weights**:
```
new_weight = old_weight - learning_rate × gradient
```

**Worked example from the PDF:**
```
input_data = [0.1, 0.5], weights = [0.2, 0.8], bias = 0.1
target = 0.8

Forward: predicted = (0.2×0.1) + (0.8×0.5) + 0.1 = 0.52
Error: (0.8 - 0.52)² = 0.0784

Gradients:
d(error)/dw1 = -2 × (0.8 - 0.52) × 0.1 = -0.056
d(error)/dw2 = -2 × (0.8 - 0.52) × 0.5 = -0.28

Update (learning_rate = 0.1):
new_w1 = 0.2 - (0.1 × -0.056) = 0.2056
new_w2 = 0.8 - (0.1 × -0.28) = 0.828
```

Repeat this process thousands of times across all training samples. The network gradually learns weights that minimize error.

### Loss Functions (from PDF)
- **Regression**: Use linear activation on output + MSE loss
- **Binary classification**: Use sigmoid on output + binary cross-entropy loss
- **Multi-class**: Use softmax on output + categorical cross-entropy loss

## Why it matters

Neural Networks are the engine behind most modern AI: image recognition (your phone's face unlock), voice assistants (Siri, Alexa), language models (ChatGPT), autonomous vehicles, medical image analysis. They outperform other algorithms when:
- You have massive amounts of data (millions of examples)
- Features are complex and hard to engineer manually (pixels, audio waveforms, text)
- The relationships are highly non-linear

The tradeoffs: Neural Networks need much more data and compute than simpler algorithms. A Logistic Regression or Decision Tree trained in seconds might match a neural network that takes hours, if the data is clean and the relationships are relatively simple.

## Concrete examples

**Example 1: Image classification**
An image of a cat is 128×128 pixels = 16,384 features. Each pixel connects to neurons in the first hidden layer. Early layers detect edges and gradients. Middle layers detect shapes like eyes and ears. Final layers detect "this is a cat." The network never needs to be told "look for whiskers" — it discovers what features matter.

**Example 2: Spam detection with deep learning**
Input: 1000-word vocabulary, each word represented as a number. A 3-layer network with 1000→256→64→1 neurons learns that certain combinations of words in certain positions indicate spam — a more nuanced pattern than Logistic Regression or Naive Bayes can capture.

**Example 3: The perceptron (simplest case)**
A single neuron with two inputs (In1, In2), one output, and sigmoid activation is mathematically identical to [[Logistic-Regression]]. This is the base case — "a network of depth 1." Adding depth adds expressiveness.

## Evidence from sources

The PDF (AI_4.3.pdf) provides detailed content including the perceptron diagram, the weight equation `Z = W1×In1 + ... + b`, the exact backpropagation calculation with numerical example, and the guidance on loss functions per problem type. It also mentions "RMSProp Optimizer" — an advanced optimizer that adapts learning rates per parameter.

IBM's backpropagation article confirms: "backpropagation efficiently computes the gradient of the loss with respect to the network weights... with just one forward pass followed by one backward pass" — which matches the PDF's numerical example.

Google for Developers' crash course confirms: "Data (inputs) is fed to the input layer, each input is multiplied by its corresponding weight and passed to neurons of the hidden layers. Those neurons apply an activation function."

> "The Artificial Neural Network is also called as Neural Networks or Multilayer Perceptrons (MLP). A perceptron is a single neuron model. Using perceptron, we can build large neural network called as Deep Layer network leading to deep learning."
> — Dr. Raulji, AI_4.3.pdf

## Connections to other concepts

- [[ML-Fundamentals/Activation-Functions]] — Essential component; without them, networks are just linear regression regardless of depth
- [[Gradient-Descent]] — The training mechanism; backpropagation computes gradients, gradient descent uses them to update weights
- [[Logistic-Regression]] — A single neuron with sigmoid = logistic regression; Neural Networks generalize this
- [[Feature-Scaling]] — MinMaxScaler (or StandardScaler) required; gradient descent converges much faster on scaled data
- [[Linear-Regression]] — The per-neuron computation is identical to linear regression before the activation function

## Common misconceptions

- **Misconception:** More neurons always means a better model.
  **Reality:** More neurons = more parameters = more overfitting risk if you don't have enough data. Also more compute and training time. The right architecture depends on the task.

- **Misconception:** Neural Networks are just inspired by biology.
  **Reality:** They are loosely inspired, but modern ANNs diverge significantly from biological neurons. Backpropagation doesn't happen in the brain. The analogy is useful for intuition but shouldn't be taken literally.

- **Misconception:** You need a GPU to train neural networks.
  **Reality:** For small networks on small data, a CPU is fine. GPUs help when you have large datasets or deep architectures. Many educational examples run fine on a laptop CPU.

## Questions to explore

- How does the "universal approximation theorem" prove neural networks can represent any function?
- What is a Convolutional Neural Network (CNN) and why is it better for images than a plain neural network?
- What is dropout regularization and how does it prevent overfitting in neural networks?

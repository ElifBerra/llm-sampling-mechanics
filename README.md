# 🧪 LLM Sampling Mechanics & Text Generation Lab

This repository contains an interactive exploration of how Large Language Models (LLMs) generate text under the hood. It breaks down the mathematical and practical aspects of **Next-Token Prediction**, **Logits**, **Softmax Transformation**, **Temperature Scaling**, and **Decoding Strategies** (Greedy, Top-K, and Top-P Sampling).

---

## 📌 Project Overview

Understanding text generation mechanisms is crucial for controlling model behavior, creativity, and hallucination rates. This laboratory notebook demonstrates step-by-step how raw model outputs are transformed into human-like text sequences using Hugging Face `transformers` and `PyTorch`.

---

## 🛠️ Key Concepts Explored

* **Logits & Softmax Transformation:** Converting raw model confidence scores into valid probability distributions over the vocabulary.
* **Distribution Flatness vs. Sharpness:** Comparing certain prompts (*"The capital of France is"*) against ambiguous prompts (*"I think that"*) to visualize entropy changes.
* **Temperature Scaling ($T$):** 
  * Low Temperature ($T < 1.0$): Sharpens distribution, leading to deterministic and conservative generation.
  * High Temperature ($T > 1.0$): Flattens distribution, increasing randomness and creativity (at the cost of coherence).
* **Decoding Strategies:**
  * **Greedy Search (`do_sample=False`):** Deterministic argmax selection prone to repetitive loops.
  * **Top-K Sampling:** Filtering the top $K$ candidates before sampling.
  * **Top-P (Nucleus) Sampling:** Dynamically choosing candidates based on cumulative probability thresholds.

---

## 📊 Visualizations & Experiments

The project includes custom `matplotlib` charts illustrating probability distribution shifts:

1. **Top-10 Token Probability Bar Charts** across different prompt types.
2. **Temperature Effect Plot Grid ($T=0.3, 1.0, 2.0$)** showcasing the sharp-to-flat distribution transition.
3. **Comparative Text Generation Runs** highlighting repetitive loop behavior in Greedy Search vs. diversity in Nucleus Sampling.

---

## 🚀 Getting Started

### Prerequisites

* Python 3.8+
* PyTorch
* Hugging Face Transformers
* Matplotlib

### Installation & Execution

1. Clone the repository:
   ```bash
   git clone [https://github.com/YOUR_USERNAME/llm-sampling-mechanics.git](https://github.com/YOUR_USERNAME/llm-sampling-mechanics.git)
   cd llm-sampling-mechanics

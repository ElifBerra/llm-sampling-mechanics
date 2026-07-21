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


<img width="447" height="184" alt="image" src="https://github.com/user-attachments/assets/e4021068-524d-4f2f-a476-f33dd8c61c82" />

<img width="486" height="418" alt="image" src="https://github.com/user-attachments/assets/92698e83-7635-45dd-8e68-13a42817e09b" />

<img width="422" height="138" alt="image" src="https://github.com/user-attachments/assets/b77e97d7-f476-4e64-938b-7bbae97791c2" />

<img width="527" height="569" alt="image" src="https://github.com/user-attachments/assets/c06d0e3b-d85f-4177-ad71-a380e261bf95" />

<img width="763" height="596" alt="image" src="https://github.com/user-attachments/assets/13184951-008c-49d7-a183-a7ab404c3072" />

<img width="722" height="555" alt="image" src="https://github.com/user-attachments/assets/453000a8-7760-44f9-87d1-a1dfd374edaf" />

<img width="574" height="497" alt="image" src="https://github.com/user-attachments/assets/387cfd30-0473-4e89-87dd-91056381b688" />

<img width="993" height="575" alt="image" src="https://github.com/user-attachments/assets/4a18c737-f7ad-4c31-a7ce-eb1abbeab852" />

<img width="993" height="514" alt="image" src="https://github.com/user-attachments/assets/4a7ea2f4-7e01-4003-82c0-c2c0a4e820ef" />

<img width="992" height="478" alt="image" src="https://github.com/user-attachments/assets/8c2df115-f1e5-4cbe-8c5d-0b260586a5c5" />

<img width="986" height="349" alt="image" src="https://github.com/user-attachments/assets/ec7ca637-3a09-4c7a-b1b7-576f153287ae" />

<img width="785" height="304" alt="image" src="https://github.com/user-attachments/assets/66d1a266-3f01-42e2-8fcc-72d72a48051d" />

<img width="990" height="224" alt="image" src="https://github.com/user-attachments/assets/5b37fac0-8b33-4977-b652-89ee1b82d037" />

<img width="989" height="183" alt="image" src="https://github.com/user-attachments/assets/dbc6b837-c2bb-407c-88bd-0af195445950" />

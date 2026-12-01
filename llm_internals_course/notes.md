# LLM Internals — Course Notes

## Table of Contents

1. [History & Evolution](#1-history--evolution)
2. [Inside a Transformer Block](#2-inside-a-transformer-block)
3. [Attention Mechanism](#3-attention-mechanism)
4. [Feed-Forward Network (FFN)](#4-feed-forward-network-ffn)
5. [Logits, Softmax & Sampling Parameters](#5-logits-softmax--sampling-parameters)
6. [Step-by-Step Walkthrough: Tracing a Token Through Layer 1](#6-step-by-step-walkthrough-tracing-a-token-through-layer-1)
7. [BERT, Encoders, Decoders & Cross-Encoders](#7-bert-encoders-decoders--cross-encoders)

---

## 1. History & Evolution

1. **Perceptron (Single-Layer Perceptron — SLP)**
   - Proved that a single-layer perceptron could not solve basic non-linear problems like the **XOR problem**.
2. **Multilayer Perceptron (MLP) & Backpropagation**
   - Multilayer perceptrons *could* solve XOR, but initially no one knew how to train them effectively — until **backpropagation** was introduced.
   - *Demo/Concept:* Training the XOR operation using an **SLP** vs. an **MLP** (which has weights and biases tuned via gradients).
3. **LSTM (Long Short-Term Memory)**
   - Processed text sequentially, **one word at a time** (e.g., Google's earlier LSTM-based translation model).
   - *Transition:* Moving from **LSTM → Self-Attention** to overcome sequential bottlenecks and long-range dependency issues in translation models.

---

## 2. Inside a Transformer Block

Why was attention discovered? To solve the limitations of sequence-to-sequence **translation models**.

Each **Transformer block** (layer) consists of two core components:

```mermaid
flowchart LR
    A[Token Embeddings] --> B[Attention<br/>Tokens exchange info]
    B --> C[Feed-Forward Network<br/>Each token processed independently]
    C --> D[Next Transformer Layer]
```

1. **Attention** — Where tokens exchange information with each other.
2. **Feed-Forward Step (FFN)** — Where each token is processed independently on its own.

> [!IMPORTANT]
> Both components have their own **learned weights**, and both are trained the exact same way via **gradient descent** (running predictions, computing loss, and tuning weights to minimize that loss).

$$
\text{Attention} + \text{Feed-Forward Network} = \text{1 Transformer Layer}
$$

---

## 3. Attention Mechanism

### Query, Key, and Value (Q, K, V)

For every token, the model generates **3 vectors** from its embedding:

| Vector          | Role                              | Intuition                                  |
| :-------------- | :-------------------------------- | :----------------------------------------- |
| **Query ($Q$)** | What this token is looking for    | *"What context do I need?"*                |
| **Key ($K$)**   | What this token offers            | *"Here* is wh*at I represent."*            |
| **Value ($V$)** | What gets passed along on a match | *"Here is my actual information/meaning."* |

### Concrete Example

Consider the sentence:

> *"The cat sat on the mat because **it** was tired."*

When the model processes the word **"it"**, attention runs in three steps:

1. **Compare (Match $Q$ against $K$):**

   The Query for **"it"** asks, *"Which noun am I referring to?"* It compares this Query against the Key of every word in the sentence.
2. **Score (Calculate Weights):**
   - **"it" ↔ "cat"** gets a high score (e.g., **70%**).
   - **"it" ↔ "mat"** gets a lower score (e.g., **30%**).
   - Words like **"the"** or **"was"** get nearly **0%**.
   - These scores are normalized into percentages that sum to **100%**.
3. **Blend (Weighted Sum of $V$):**

   The model takes **70%** of **"cat"**'s Value and **30%** of **"mat"**'s Value and blends them into **"it"**. Now the internal representation of **"it"** carries the meaning of *"the tired cat."*

> [!NOTE]
> The model compares every Query against every Key, scores the matches, and mixes the Values accordingly. The output is a new vector for each token — the **same shape** as the input, but now enriched with context from the rest of the sentence.

### Multi-Head Attention

- Runs the QKV attention process **multiple times in parallel**, each time with a different set of learned $Q, K, V$ weight matrices.
- Each parallel run is called a **head**.
- **Emergent specialization:** Nobody explicitly tells a head what to focus on. They start with random weights, and during training they naturally specialize — one head might track pronoun-to-noun references, another might track verb tenses, and so on.
- Finally, the outputs from all heads are combined back into a **single vector per token**.

---

## 4. Feed-Forward Network (FFN)

- Once each token's vector is context-rich from attention, it passes into a small **2-layer neural network** (the Feed-Forward Network).
- Unlike attention, the FFN processes **each token independently**, refining its signal on its own.

---

## 5. Logits, Softmax & Sampling Parameters

### Softmax

- After passing through the Transformer layers, the model outputs a raw score for every single token in its vocabulary. These raw scores are called **logits**.
- To turn logits into a valid probability distribution (where all probabilities sum to **1**), we apply the **Softmax** function.

### Sampling Controls

| Parameter                    | Behavior                                                                                                      | Example                                                                                                                                   |
| :--------------------------- | :------------------------------------------------------------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------- |
| **Temperature**              | Controls randomness of the probability distribution. Lower = more predictable; higher = more creative/random. | `temperature = 0` → deterministic (picks the exact same top token every time). `temperature = 1` → much more varied/random token choices. |
| **Top-p (Nucleus Sampling)** | Shrinks the pool of candidate next tokens to the smallest set whose cumulative probability reaches $p$.       | `top_p = 0.2` → restricts the model to only the top fraction of likely tokens (e.g., narrowing 10 candidates down to the top 2).          |

---

## 6. Step-by-Step Walkthrough: Tracing a Token Through Layer 1

To see how a single Transformer layer calculates a new token, let's trace a concrete example: the model has already read **"The"** and **"sky"**, and now the newest token **"is"** enters **Layer 1** to help predict the next word (*"blue"*).

> [!TIP]
> **KV Cache Optimization:** Because **"The"** and **"sky"** were already processed, their **Keys ($K$)** and **Values ($V$)** are sitting in the GPU's **KV Cache**. That means the layer only has to run the math for the **single newest token ("is")**.

Here is the exact step-by-step path that the token **"is"** takes through the **Transformer block**:

1. **Start with the Token's Input Vector**

   The token **"is"** is converted into its embedding vector and stamped with its position (`Position 3`) via **Positional Encoding**.

    *To keep the math readable, imagine this vector has just 2 numbers instead of thousands:*
   - Input for **"is"** = `[0.5, 0.2]`
2. **Create $Q$, $K$, and $V$ (and Update the KV Cache)**

   The layer multiplies `[0.5, 0.2]` by its frozen attention weight matrices ($W_Q, W_K, W_V$) to produce three new vectors for **"is"**:
   - **Query ($Q_{\text{is}}$):** *"What subject am I describing?"*
   - **Key ($K_{\text{is}}$):** *"I am a linking verb."*
   - **Value ($V_{\text{is}}$):** The raw meaning of *"is"*.

    The GPU immediately saves $K_{\text{is}}$ and $V_{\text{is}}$ into the **KV Cache** right next to the saved Keys and Values for **"The"** and **"sky"**.
3. **Run Masked Multi-Head Self-Attention**

   Now **"is"** looks backward at the sentence so far. It compares its Query ($Q_{\text{is}}$) against all three Keys in the cache ($K_{\text{The}}, K_{\text{sky}}, K_{\text{is}}$) to get attention scores:
    | Token | Attention Score | Note |
    | :--- | :---: | :--- |
    | **"The"** | `10%` | |
    | **"sky"** | `75%` | Strongest match — this is the subject |
    | **"is"** | `15%` | |

    It blends the three Values using those percentages:

    $$0.10 \times V_{\text{The}} + 0.75 \times V_{\text{sky}} + 0.15 \times V_{\text{is}}$$

    Suppose the resulting context vector is `[0.9, 0.4]` — it now carries the meaning of *"the sky is..."*.
4. **First Residual Add & Layer Norm**

   Following the shortcut connection around attention (**Residual Add & Layer Norm**), the layer **adds** the original input `[0.5, 0.2]` back to the attention output `[0.9, 0.4]` to get `[1.4, 0.6]`, then normalizes the numbers back into a clean, stable range (say, `[0.8, 0.3]`).
   - *Why?* This prevents the token from losing its original identity as it passes through dozens of layers.
5. **Pass Through the Point-Wise Feed-Forward Network**

   Now that **"is"** knows it is attached to **"sky"**, the vector `[0.8, 0.3]` enters the **Feed-Forward Network (FFN)** alone.

    It gets multiplied by the FFN's frozen weight matrices — the model's long-term knowledge bank. Those weights recognize the pattern *"sky + is"* and shift the numbers toward concepts associated with describing the sky (like color or weather), outputting a new vector, say `[1.1, -0.5]`.
6. **Second Residual Add & Layer Norm**

   Just like after attention, the layer adds the pre-FFN vector `[0.8, 0.3]` back to `[1.1, -0.5]` and normalizes the result — producing the final output of **Layer 1**, say `[0.95, -0.1]`.

### How That Turns Into the Next Token ("blue")

That single vector `[0.95, -0.1]` is handed straight into **Layer 2**, where the exact same 6 steps repeat with Layer 2's own frozen weights — and then Layer 3, all the way to the final layer.

Once it exits the last layer, it hits the **Linear & Softmax** block:

1. **Linear** compares that final vector against every word in the model's vocabulary to give each word a raw score (logit).
2. **Softmax** converts those scores into probabilities (e.g., **"blue":** `82%`, **"clear":** `10%`, **"dark":** `5%`).
3. The model picks **"blue"**, appends it to the sentence, and sends **"blue"** right back to **Step 1** along the **Autoregressive Loop** to calculate the next token.


In **Masked Multi-Head Self-Attention**, parallelism happens in **two completely different ways**: across **heads** and across **tokens**.

---

## 1. Parallel Across Heads (Always Happens)

Whether the model is training or generating a reply, it never runs Head 1, waits for it to finish, and then runs Head 2. Instead, the GPU runs **all heads at the exact same time**.

Using our token **"is"** as an example, imagine its embedding vector has **8 numbers** and the model has **2 heads**:

1. **Split (Slice) the Vector:** Instead of giving each head the full 8 numbers, the layer splits the Q, K, and V vectors evenly across the heads—**Head 1** gets the first 4 numbers, and **Head 2** gets the last 4 numbers. *(In a real LLM, a 4,096-number vector might be split across 32 heads of 128 numbers each).*
2. **Compute Simultaneously:** Because GPUs are built for giant matrix math, the GPU stacks all heads into one 3D block of numbers and calculates every head's attention scores in a **single parallel GPU operation**.
* **Head 1** might focus on grammar (*"is"* → *"sky"*).
* **Head 2** might focus on phrasing (*"is"* → *"The"*).


3. **Concatenate (Stitch Back Together):** The 4-number output from Head 1 and the 4-number output from Head 2 are glued side-by-side back into an 8-number vector.
4. **Mix ($W_O$):** That stitched vector is multiplied by one final frozen weight matrix ($W_O$) so the insights from both heads blend into a single unified result.

---

## 2. Parallel Across Tokens (Training & Reading Your Prompt)

If you feed the entire prompt **"The sky is"** into the model at once, it does **not** process *"The"*, wait, process *"sky"*, wait, and then process *"is"*. It packs all three tokens into one matrix and calculates their attention **all at the same time**.

**The Catch:** If all three tokens are processed simultaneously, how do you stop **"The"** from peeking ahead at **"sky"** and **"is"**?

**The Solution: The Causal Mask**
The GPU first calculates the raw match score between *every* pair of words in a grid, then stamps a **triangular mask** over the future words before turning them into percentages:

| Token looking... | at **"The"** | at **"sky"** | at **"is"** |
| --- | --- | --- | --- |
| **"The"** | `0.8` | $-\infty$ *(blocked)* | $-\infty$ *(blocked)* |
| **"sky"** | `0.3` | `0.9` | $-\infty$ *(blocked)* |
| **"is"** | `0.2` | `0.9` | `0.4` |

When the **Softmax** step converts those raw scores into percentages, $-\infty$ automatically becomes **0%**:

| Token looking... | at **"The"** | at **"sky"** | at **"is"** |
| --- | --- | --- | --- |
| **"The"** | **100%** | 0% | 0% |
| **"sky"** | **35%** | **65%** | 0% |
| **"is"** | **10%** | **75%** | **15%** |

Because of that mask, the GPU computes the entire grid in **one parallel matrix multiplication**, while mathematically guaranteeing that no word ever leaks information from the future.

---

## When Does Each Type of Parallelism Happen?

| Phase | Parallel Across Heads? | Parallel Across Tokens? | Why |
| --- | --- | --- | --- |
| **Training** | **Yes** | **Yes** | The model already has the entire training sentence, so the causal mask lets it practice predicting every next word at once. |
| **Prompt Prefill** *(reading your input)* | **Yes** | **Yes** | You give the model your whole prompt at once, so it processes all your prompt tokens in parallel and fills the KV cache. |
| **Token Generation** *(typing the reply)* | **Yes** | **No** *(one by one)* | The model cannot predict word #5 until it knows what word #4 turned out to be, so new tokens are generated sequentially. |
---

## 7. BERT, Encoders, Decoders & Cross-Encoders

> [!NOTE]
> *Notes in progress — placeholders ready to fill in.*

### Bi-Encoders

- *(Add notes here)*

### Cross-Encoders

- *(Add notes here)*

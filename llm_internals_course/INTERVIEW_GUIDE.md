# LLM internals: interview guide
Here is a ground-up breakdown of each point, starting from what you already know about standard LLMs (like GPT).

---

### 1. Encoder vs. Decoder: Same Engine, No Blinders
If you know basic LLMs (like GPT), you know they are **decoders**: they read left-to-right and predict the next word. To stop them from "cheating" during training, they wear blinders called a **causal mask**—each word can only look at words *before* it, never after it.

**BERT is an encoder.** It uses the exact same Transformer block (Attention + Feed-Forward Network + Residual connections + Normalization), with **one key change: it removes the causal mask.**
* Every word can look both **left and right** at the same time.
* **Why it matters:** Imagine the sentence *"I went to the **bank** to deposit cash."* A left-to-right model hits the word *"bank"* before knowing if it's a river bank or a money bank. BERT sees *"deposit cash"* immediately and builds a vector for *"bank"* that captures the exact meaning.
* **The trade-off:** Because it needs the whole sentence at once, BERT isn't used to write essays word-by-word. Instead, it outputs one rich contextual vector per token, making it ideal for **understanding, classification, search embeddings, and ranking**.

---

### 2. Inputs, Formatting, and Normalization

#### How text goes in
Before the Transformer layers run, BERT turns each token into a starting vector by **adding three lookup tables together**:
1. **`token_emb`**: What the token is (e.g., `"apple"`).
2. **`learned_pos_emb`**: Where it is in the sentence (Position 1, 2, 3… learned as a fixed table up to 512 tokens).
3. **`segment_emb`**: Which sentence it belongs to (Sentence A or Sentence B).

When BERT compares two pieces of text (like a question and an answer), it packs them like this:
`[CLS] Sentence A [SEP] Sentence B [SEP]`
* `[CLS]` ("Classification") is a special dummy token placed at the start to act as a summary slot.
* `[SEP]` ("Separator") tells BERT where one sentence ends and the next begins.

#### Post-LN vs. Pre-LN (and ModernBERT)
Inside every Transformer layer, you pass data `x` through a sublayer (Attention or FFN), add `x` back (a residual shortcut), and apply **LayerNorm (`LN`)** to keep the numbers from exploding or vanishing.
* **Post-LN (BERT, 2018):** `LN(x + sublayer(x))` — normalizes *after* adding. This makes gradients unstable at the start of training, so it requires a careful learning-rate "warmup" and becomes hard to train if you stack too many layers.
* **Pre-LN (Modern LLMs):** `x + sublayer(LN(x))` — normalizes *before* the sublayer. Much more stable at depth.
* **ModernBERT (2024):** Keeps BERT's bidirectional design but swaps in modern LLM upgrades: **Pre-LN** (stability), **RoPE** (better position math that scales to 8,192 tokens instead of 512), **GeGLU** (a stronger FFN layer), and **alternating local/global attention** (most layers only look at nearby words for speed, while periodic layers look at the full document).

---

### 3. The MLM 80/10/10 Rule (How BERT Learns)
Because BERT can peek at future words, you can't train it by predicting the next word. Instead, it plays **fill-in-the-blank** (**Masked Language Modeling / MLM**): pick 15% of the tokens in a sentence and make BERT guess them from the surrounding context.

For those chosen 15% of tokens, BERT applies the **80/10/10 rule**:
* **80%** are replaced with `[MASK]` → *"The cat sat on the `[MASK]`"*
* **10%** are replaced with a **random word** → *"The cat sat on the `banana`"*
* **10%** are left **unchanged** → *"The cat sat on the `mat`"*

**Why bother with the 10% random and 10% unchanged?**
In the real world (fine-tuning and inference), you never feed `[MASK]` tokens to BERT. If BERT only ever had to predict `[MASK]` slots, it could get lazy and ignore real words. By forcing it to predict the right word even when it sees a normal word or a wrong word, BERT is forced to build high-quality representations for **every** token.

**The efficiency problem & ELECTRA's fix:**
* In GPT, every single token predicts the next one → **100% of tokens** produce a training signal (loss).
* In BERT, only the **15%** chosen tokens produce a training signal → slower, less sample-efficient learning.
* **ELECTRA** fixes this by using a small helper model to swap in plausible fake words, and training the main model to inspect **100% of tokens** and classify each one as *"real or fake?"* (**Replaced-Token Detection / RTD**).

---

### 4. Pooling & Where the 109.5M Parameters Live

#### Pooling (Many token vectors → One sentence vector)
BERT outputs one 768-number vector *per token*. If you want **one** vector to represent an entire sentence (for semantic search / RAG), you have to combine them:
* **`[CLS]` + `tanh` pooler:** BERT's original design took the `[CLS]` token's vector and passed it through a small `tanh` layer. This was trained for classification and BERT's old "Next Sentence Prediction" (NSP) task, so it's mediocre for general sentence similarity.
* **Mean pooling:** Simply average the vectors of all real (non-padding) tokens. This consistently works better for sentence embeddings and is the default in `sentence-transformers`.

#### `bert-base` Parameter Budget (109.5M total)
* **~22% (23.8M params) is just the dictionary:** A lookup table of `30,522` vocabulary tokens × `768` dimensions (plus small position/segment tables). Almost a quarter of the model is just mapping token IDs to vectors.
* **~78% (85.2M params) is the 12 Transformer layers:** Each layer is `7.1M` params:
  * **Attention (`2.4M`):** Decides which words should pay attention to which.
  * **FFN (`4.7M`):** Processes each token's combined information—notice the FFN holds **~2× more parameters** than attention.

---

### 5. The BERT Family (At a Glance)
| Model | Key Idea |
| :--- | :--- |
| **RoBERTa** | "BERT trained better": drops the unhelpful Next Sentence Prediction task, trains longer, and re-rolls which words are masked every epoch (**dynamic masking**). |
| **DistilBERT / MiniLM** | Smaller, faster versions trained via **distillation** (a tiny student model learns to mimic a full-size teacher BERT). |
| **ELECTRA** | Replaces 15% fill-in-the-blank with 100% "spot the fake token" (RTD) for much faster training. |
| **DeBERTa** | Separates *word meaning* from *relative position* in attention (**disentangled relative position**), boosting accuracy on reasoning/QA benchmarks. |
| **ModernBERT (2024)** | Modernized drop-in upgrade with 8K context, RoPE, Pre-LN, and faster attention. |

---

### 6. The Lab Proof Point (What the Experiment Proved)
1. **Matching HuggingFace to `7e-7` / `9e-8`:** The from-scratch BERT implementation produced the exact same numbers as HuggingFace's official `BertModel` down to the 7th–8th decimal place (just floating-point rounding noise), proving the architecture math is 100% exact.
2. **The masked palindrome test:** Imagine a palindrome like `[MASK] B C C B A`. To guess the masked token on the left, you *must* look at the `A` on the far right.
   * With **bidirectional attention** (normal BERT): Accuracy = **1.00 (100%)**.
   * Flipping **only the attention mask** to causal (GPT-style blinders so it can't look right): Accuracy drops to **0.047 (4.7%)**—which is pure random guessing (with 20 possible symbols, chance is `1/20 = 0.05`).
   * **Takeaway:** This experimentally proves that the attention mask alone is what separates bidirectional encoders from left-to-right decoders.

   
Short answers, using numbers measured by this course's lessons
(`run_all.py` checks the effects). Lessons not yet written have no section.

## 16 BERT (encoder-only transformer)

**What is BERT, and how is it different from GPT?**
The same transformer block (attention + FFN + residual + LayerNorm), without
the causal mask. Every token attends both left and right, so the output is one
contextual vector per token, not a next-token distribution. Use it to
understand text (classify, tag, embed, rank), not to generate it. In lesson
16 the only change between the two models is the mask: with the causal mask,
masked-token accuracy drops from 1.00 to 0.047 (chance is 0.05) on tokens that
can only be inferred from the right.

**What goes into BERT's input?**
Token embedding + learned absolute position embedding + segment (token_type)
embedding, summed, then LayerNorm. Format: `[CLS] A [SEP] B [SEP]`. Segment ids
mark A vs B, which is what a cross-encoder uses for (query, doc).

**What is the MLM objective, and why 80/10/10?**
Pick 15% of tokens and predict the original only there. Of the picked tokens,
80% become `[MASK]`, 10% a random token and 10% stay unchanged. `[MASK]` never
appears at fine-tune time, so the 10/10 split forces the model to build a good
representation for every token, not only for the masked ones. The cost: only
15% of positions give loss, while a causal LM gets loss at 100%. ELECTRA fixes
this with replaced-token detection, which puts loss on every position.

**[CLS] vs mean pooling?**
[CLS] (through a tanh pooler) was trained for NSP and classification heads.
For sentence embeddings, mean pooling over real tokens usually works better
and is the sentence-transformers default. Lesson 17 uses mean pooling for
all-MiniLM.

**Post-LN vs pre-LN?**
Original BERT is post-LN: `x = LN(x + sublayer(x))`. It needs warmup and is
less stable when deep. Modern models (and ModernBERT) are pre-LN.

**Where do the parameters go in bert-base?**
109.5M in total. 23.8M (22%) are embeddings, almost all of them the 30,522 x
768 token table. The rest are 12 layers of about 7.1M each (attention 2.4M,
FFN 4.7M).

**BERT family?**
- RoBERTa: more data, dynamic masking, no NSP.
- DistilBERT / MiniLM: distilled, small.
- ELECTRA: loss on every token (replaced-token detection).
- DeBERTa: disentangled relative positions.
- ModernBERT (2024): RoPE, GeGLU, pre-norm, 8k context, local/global attention.
- T5 / BART: encoder-decoder (an encoder plus a causal decoder with
  cross-attention).

## 17 Bi-encoder vs cross-encoder

**What is the difference?**
- A bi-encoder encodes the query and the doc separately into one vector each.
  The score is cosine (or dot product).
- A cross-encoder encodes the pair `[CLS] q [SEP] d [SEP]` together. A head on
  [CLS] gives one relevance logit.
- The difference is when q and d interact. In a bi-encoder they meet only at
  the final dot product. In a cross-encoder, query tokens attend to doc tokens
  in every layer.

**Which is more accurate, and why?**
The cross-encoder. A bi-encoder squeezes the doc into one vector before it
sees the question, so fine distinctions get lost (direction, negation, who did
what). Measured (MiniLM-L6, 20 queries over 24 docs with hard negatives):

| | bi-encoder | cross-encoder |
|---|---|---|
| recall@1 | 0.85 | 0.95 |
| direction twins ranked correctly | 3/6 | 5/6 |

On the direction twins ("flights Paris→London" vs "London→Paris"), the
bi-encoder's two cosines are within 0.05 of each other. The cross-encoder is
not perfect: it still misses one Paris/London direction.

**Which is cheaper, and why?**
The bi-encoder. Doc vectors are computed once, offline, and put in an ANN
index (FAISS, HNSW). A query costs 1 encoder pass plus a search. A
cross-encoder needs N forward passes per query, and nothing can be cached.
Measured: the bi-encoder took ~8 ms per query at 100, 1,000 and 5,000 docs.
The cross-encoder took 35, 183 and 884 ms, growing linearly with N.

**So how do real systems use them?**
Retrieve, then rerank. A bi-encoder (often together with BM25, i.e. hybrid
search) fetches the top-k (~50–200), and a cross-encoder reorders only those
k. Measured: bi top-5 → cross rerank reached recall@1 0.95 and MRR 0.975,
identical to scoring all 24 docs with the cross-encoder, for 5 cross passes
instead of 24. The ceiling is the retriever's recall@k: the reranker can't
recover a doc that wasn't retrieved.

**How is each one trained?**
- Bi-encoder: contrastive loss (InfoNCE / MultipleNegativesRankingLoss) with
  in-batch negatives plus mined hard negatives. Bigger batches give more
  negatives.
- Cross-encoder: pointwise BCE (relevant or not) or a listwise loss.
- Cross-encoders are often used as teachers whose scores are distilled into
  bi-encoders.

**What sits in between?**
Late interaction (ColBERT). It stores one vector per doc token, and the score
is the sum, over query tokens, of each token's maximum similarity to any doc
token (MaxSim). Docs are still precomputed, and the score keeps token-level
detail, but the index is ~one vector per token instead of per doc.

**Is the score symmetric?**
A bi-encoder's cosine is: s(q, d) = s(d, q). A cross-encoder's score is not,
because the two segments play different roles.

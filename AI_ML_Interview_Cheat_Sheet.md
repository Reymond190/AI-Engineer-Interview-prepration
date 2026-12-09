# AI/ML Engineer Interview Cheat Sheet

*Joseph Reymond B — tailored to LLM / RAG / Agentic AI / Post-Training / ML Platform roles*

---

## 0. Your 60-Second Pitch

> "I'm a Technical Lead at Tata Communications with 7+ years in Python backend and applied AI. I built an enterprise RAG assistant used by 20,000+ employees, a real-time voice agent designed to cut support workload by ~80%, and a VLM-based invoice pipeline with human-in-the-loop approvals. I also own LLM serving on Triton with quantization, and run a hands-on local lab benchmarking LoRA/QLoRA/DPO/GRPO fine-tuning and multi-agent LangGraph architectures. My strength is taking LLM ideas to reliable, scalable production systems."

**Keep ready:** 1 win story, 1 failure story, 1 conflict story, 1 "hardest technical problem" story (see §10).

---

## 1. ML Fundamentals (Must-Know)

| Concept | One-liner |
|---|---|
| Bias vs Variance | High bias = underfit (too simple); high variance = overfit (too sensitive to training data) |
| Overfitting fixes | More data, regularization (L1/L2), dropout, early stopping, simpler model, augmentation |
| L1 vs L2 | L1 → sparse weights (feature selection); L2 → small, spread-out weights |
| Train/Val/Test | Train fits, val tunes hyperparams, test = final unbiased estimate (touch once) |
| Cross-validation | k-fold: rotate validation fold; use stratified for imbalanced classes |
| Gradient descent | Batch (all data), SGD (1 sample), Mini-batch (standard) |
| Optimizers | SGD+momentum, Adam (adaptive LR + momentum), AdamW (decoupled weight decay — default for transformers) |
| Learning rate | Too high → diverge; too low → slow. Use warmup + cosine decay for transformers |
| Vanishing gradients | Fix with ReLU/GELU/SwiGLU, residual connections, normalization, good init |
| BatchNorm vs LayerNorm | BN normalizes across batch (CNNs); LN/RMSNorm across features per token (Transformers) |
| Data leakage | Info from test/future leaking into training → inflated metrics. Split before preprocessing |

### Metrics

| Task | Metrics | When |
|---|---|---|
| Classification | Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = harmonic mean | Imbalanced → F1, PR-AUC over accuracy |
| Ranking/Retrieval | Recall@k, MRR, nDCG, Hit Rate | RAG retrieval evaluation |
| Regression | MAE (robust), RMSE (penalizes large errors), R² | |
| Generation | BLEU/ROUGE (weak), BERTScore, LLM-as-judge, human eval | |
| LLM | Perplexity (lower = better), faithfulness, answer relevancy, pass@k | |

**Precision vs Recall trade-off:** Fraud/medical → favor recall. Spam filter → favor precision.

### Classic Algorithms (quick recall)

- **Linear/Logistic Regression** — baseline, interpretable; logistic = sigmoid + cross-entropy
- **Decision Tree** — splits on Gini/entropy; overfits alone
- **Random Forest** — bagging + feature randomness → lowers variance
- **Gradient Boosting (XGBoost/LightGBM)** — sequential trees fix residuals → lowers bias; king of tabular data
- **SVM** — max-margin; kernel trick for non-linear
- **k-Means** — (ASSIGN centroids (K) randomly among group, each in the group will join the closest centroid , UPDATE- move centroid to centre of the group, REPEAT until centroids does not move) choose k via elbow/silhouette; sensitive to init and scale
- **PCA** — project onto directions of max variance; for dimensionality reduction

---

## 2. Deep Learning & Transformers

### Transformer Core

- **Self-attention:** `Attention(Q,K,V) = softmax(QKᵀ / √d_k) · V` (`√d_k` keeps softmax from saturating → healthy gradients) (query -  what this token is looking for, key - key is what the each token offers, value - Is whats passed along when there is a match)
- **attention types:**  (Self-Attention-> every word with every other word), (causal self attention -> works look at only previous words), (cross-attention ->  lets one sequence or data representation attend to a different sequence)
- **efficiency types:** (Multi-Query (MQA) & Grouped-Query (GQA)) -> Instead of giving every attention head its own Keys and Values, multiple heads share the same Keys and Values.(Sparse Attention) _> each word only looks at a select subset of important or nearby words.
(Sliding Window Attention) -> only looks at fixed no of neighbouring words.
(FlashAttention) -> same as standard attention but reorganizes how data moves inside the GPU's fast.
- **Multi-head:** several attention heads learn different relationships, then concat + project
- **Multi-Head Latent Attention (MLA):** Rather than just sharing Keys and Values, MLA compresses them into a compact shared bundle (the gray Compressed Latent Projection on the right of the diagram) and unpacks them only when needed.
- **Positional encoding:** sinusoidal, **RoPE** (rotary relative phase; extended to long context via **NTK-aware scaling / YaRN**), ALiBi
- **Modern block:** Pre-LN with **RMSNorm** (drops mean-centering, faster) + Attention + **SwiGLU** FFN + residual stream
- **Complexity:** \(O(n^2)\) compute in sequence length → why long prefill is expensive; effective retrieval degrades well before advertised context limit ("lost in the middle" / Needle-in-a-Haystack)

### Architecture Families

| Type | Examples | Use |
|---|---|---|
| Encoder-only | BERT, RoBERTa, BGE, DeBERTa | Classification, embeddings, cross-encoder reranking, NER |
| Decoder-only | GPT, Llama, Qwen, Mistral, DeepSeek | Text generation, chat, reasoning, agents |
| Encoder-decoder | T5, BART, Whisper | Translation, summarization, ASR |

### Modern Architecture & Reasoning Terms

- **Tokenization:** BPE / SentencePiece; ~0.75 words/token in English; larger vocabs (128K–152K) compress text better but inflate the output logits tensor & `lm_head` decode bytes
- **Toy GPT → Modern LLM upgrades:** Learned absolute pos → **RoPE**; Post-LN LayerNorm → **Pre-LN RMSNorm** (residual stream as a shared bus); ReLU → **SwiGLU**; MHA → **GQA + QK-norm** (caps attention-logit growth); tied embeddings; byte-level BPE
- **KV Cache & Attention variants:**
  - **MQA / GQA:** group query heads to share K/V heads → shrinks KV cache 4–8×
  - **MLA (Multi-head Latent Attention):** compresses KV into a low-rank latent vector (DeepSeek-V2/V3) → huge KV savings
  - **Hybrid / Linear attention:** interleaves linear/state-space layers (e.g., Gated DeltaNet / Mamba) with full attention layers (Qwen3.5, Jamba)
  - **FlashAttention-2/3:** IO-aware exact tiling in SRAM; avoids writing \(n \times n\) attention matrix to HBM → \(O(n)\) memory, 2–4× faster
- **MoE (Mixture of Experts):** router activates top-\(k\) FFNs per token → large capacity at small active FLOPs (watch load-balancing loss & VRAM capacity)
- **Reasoning Models & Test-Time Compute:** emit `<think>` chain-of-thought tokens trained via RLVR; avoid `temperature=0` on thinking models (causes repetition loops); enforce thinking token budgets and reserve thinking mode for planners/critics/judges, not simple routers
- **Init & Decoding sanity:** Random-init LM loss ≈ \(\ln V\) (e.g., vocab 392 → `5.97`; measured `6.05 → 1.38` on 52K-param from-scratch GPT). **Temperature** scales `logits / T` (low \(T\) = sharper/more deterministic, high \(T\) = flatter/more random); **top-k** keeps top \(k\) tokens; **top-p (nucleus)** keeps the smallest token set whose **cumulative probability** \(\ge p\) (not \(p\%\) of token count); **min-p** cuts tokens below `min_p × p_max`

### BERT & Encoder Internals (`llm_internals_course/16`)

- **Encoder vs Decoder:** Same Transformer block (attention + FFN + residual + norm) **without a causal mask** — every token attends left and right, outputting one contextual vector per token (for understanding/embedding/ranking, not left-to-right generation).
- **Inputs & Normalization:** `token_emb + learned_pos_emb + segment_emb` → **Post-LN** (`x = LN(x + sublayer(x))`, needs warmup, fragile at depth; **ModernBERT** upgrades to Pre-LN + RoPE + GeGLU + 8K ctx + alternating local/global attn). Pair format: `[CLS] A [SEP] B [SEP]`.
- **MLM 80/10/10 rule:** Sample 15% of tokens → 80% `[MASK]`, 10% random, 10% unchanged. Why 10/10? `[MASK]` never appears at fine-tune/inference time, so keeping real tokens forces good representations everywhere. Trade-off: only 15% of tokens give loss vs 100% in causal LM → **ELECTRA** fixes via replaced-token detection on 100% of tokens.
- **Pooling & Param Budget:** `[CLS]` + tanh pooler was trained for NSP/classification; **mean pooling** over non-pad tokens wins for sentence embeddings (`sentence-transformers` default). `bert-base` = **109.5M** params: **22% (23.8M)** is the 30,522×768 embedding table; 12 layers × 7.1M (2.4M attn + 4.7M FFN).
- **Family:** RoBERTa (dynamic mask, no NSP), DistilBERT/MiniLM (distilled), ELECTRA (RTD), DeBERTa (disentangled relative pos), ModernBERT (2024).
- **Lab proof point:** Built BERT from scratch matching HF `BertModel` to `7e-7` (token states) / `9e-8` (`[CLS]`). On masked palindromes, flipping *only* the mask from bidirectional to causal dropped right-dependent accuracy from `1.00 → 0.047` (chance = `0.05`).

---

## 3. LLM Post-Training & Fine-Tuning

### Post-Training Stages

| Stage | Objective / Mechanism | What It Teaches & Caveats |
|---|---|---|
| **Pre-training** | Next-token cross-entropy on trillions of tokens | World knowledge & raw capabilities (expensive) |
| **SFT** | Completion-only CE on curated `(prompt, response)` pairs | Strict output formats, tone, house rules, tool-calling syntax |
| **RLHF (PPO)** | Reward model (Bradley-Terry) + PPO with \(\beta \cdot \text{KL}(\pi \Vert \pi_{\text{ref}})\) | Aligns preferences; needs **4 models in VRAM** (policy, ref, reward, critic) — heavy & unstable |
| **DPO** | Closed-form preference loss on `(prompt, chosen, rejected)` | Drops reward & critic models (only policy + frozen ref); do SFT first; watch chosen log-prob drop |
| **RLVR / GRPO** | Sample \(G\) rollouts/prompt, score via verifiable code/math/schema graders, advantage = \((r - \mu_G)/\sigma_G\) | Drops the critic network; turns `pass@k` into `pass@1` (recipe behind DeepSeek-R1 / reasoning models) |

### Alignment Variants & Pitfalls (2025–2026 Staples)

- **DPO variants:** **ORPO** (SFT + odds-ratio penalty in 1 stage, no ref model), **SimPO** (length-normalized, reference-free), **IPO** (regularized against deterministic preference overfitting), **KTO** (unpaired thumbs-up/down data). With PEFT, get \(\pi_{\text{ref}}\) for free by disabling the LoRA adapter (merge SFT adapter first!). Mine **on-policy negatives** on held-out phrasings.
- **GRPO pitfalls & fixes:**
  - **Reward hacking:** model games naive rewards (e.g., printing numbers 0–199 to hit "answer appears in text") → make graders strict, penalize length/gibberish.
  - **Zero-variance groups:** if all \(G\) samples score 0 or all score 1, advantage = 0 (no gradient) → tasks must be "hard but solvable" (**DAPO** dynamically filters zero-variance prompts).
  - **Length & difficulty bias:** standard GRPO divides by sequence length (penalizes long wrong answers less per token) and group std → **Dr. GRPO** removes both; **DAPO** uses token-level loss + `clip-higher` to prevent entropy collapse; **GSPO** uses sequence-level importance ratios (better for MoE).

### When to Use What

| Need | Choose |
|---|---|
| Quick steering / prototyping | **Prompt engineering + few-shot + schema decoding** |
| Fresh / private / changing facts + citations | **RAG** (FT is a poor way to inject facts — goes stale & hallucinates) |
| Strict format, tacit house rules, tool schemas, tone | **Fine-tuning (LoRA / QLoRA + DPO/GRPO)** |
| Serve 9B/70B quality at 0.6B–4B latency & cost | **Distillation** + task-specific LoRA |

> Rule of thumb: **Prompt → RAG → Fine-tune / Distill** (combine RAG + FT when the model needs better context-use behavior).

### Training Memory Math & Optimization Levers

- **Full FT memory (~16 B/param in mixed-precision AdamW):** `fp32` master weights (4B) + grads (4B) + Adam \(m, v\) (4B + 4B) + activations + **logits tensor** (\(\text{batch} \times \text{seq} \times \text{vocab} \times 4\text{B}\) — e.g., 152K vocab = multi-GB spike!).
  - *Rough 9B VRAM:* Full FT ≈ 144 GB (before activations) | bf16 LoRA ≈ 18 GB | 4-bit QLoRA ≈ 5–6 GB.
  - *Gotcha:* Pure `bf16` weights without `fp32` master weights ruin full FT at `lr=1e-5` because tiny updates round to zero (8 mantissa bits).
- **VRAM optimization order on constrained GPUs:**
  1. **LoRA / QLoRA** (eliminates optimizer states & gradients on frozen base weights; activations still remain).
  2. **Fused Linear Cross-Entropy** (**Liger Kernels** / Cut-CE / TRL fused head) — computes CE in chunks without materializing full `[B, S, V]` logits.
  3. **Padding-free packing (BFD)** — concatenates short examples, resets `position_ids`, and uses FlashAttention varlen / block-diagonal masks so examples never cross-attend.
  4. **Gradient checkpointing** (`use_cache=False`) — recomputes activations in backward pass (~20–35% slower, big long-context VRAM win).
  5. **8-bit / Paged AdamW** (bitsandbytes) or low-rank full-param optimizers (**GaLore**, **APOLLO**, **Spectrum**).
- **Gradient accumulation:** effective batch = `micro_batch × grad_accum × num_gpus`; normalize loss by *total trained tokens* across the window, not per micro-batch.

### LoRA & QLoRA Internals

- **Math & Init:** \(W' = W + \frac{\alpha}{r}BA\), where \(A \in \mathbb{R}^{r \times d_{\text{in}}} \sim \mathcal{N}(0, \sigma^2)\) and \(B \in \mathbb{R}^{d_{\text{out}} \times r} = 0\), so \(\Delta W = 0\) at step 0 (starts identical to base model).
- **Target modules:** Target **all linear layers** (`q, k, v, o, gate, up, down`), not just `q_proj, v_proj` — matters far more than raising rank \(r\) (typical \(r = 8\text{–}32\), \(\alpha = r \text{ or } 2r\), LoRA LR \(\approx 1\text{e-}4 \text{ to } 3\text{e-}4\) vs Full FT \(1\text{e-}5\)).
- **QLoRA:** Freezes base in **4-bit NF4** (quantiles of \(\mathcal{N}(0,1)\), lower error than uniform INT4/FP4 on bell-curved weights) + **double quantization** (quantizes quantization scales) + **paged optimizers**; trains bf16 LoRA on top (~20–40% slower due to on-the-fly dequantization).
- **Merging rule:** Merge \(W \leftarrow W + \frac{\alpha}{r}BA\) into **bf16/fp32 base weights** for zero inference latency — *never* merge directly into 4-bit weights (re-quantize with AWQ/GPTQ after bf16 merge).
- **Key PEFT variants:** **DoRA** (decomposes weight into magnitude + LoRA direction, +1–2 pts, slower train), **rsLoRA** (\(\alpha/\sqrt{r}\) scaling keeps large ranks stable), **LoRA+** (higher LR on \(B\) than \(A\)), **PiSSA / OLoRA** (SVD/QR init).

### Data Hygiene, Forgetting, Distillation & Multi-GPU

- **Silent data bugs:**
  - **Chat-template parity:** Train text must match serve text byte-for-byte (including special tokens & Qwen3's empty `<think>\n\n</think>` block).
  - **Completion-only masking (**`labels = -100` **on prompt):** Loss only on assistant reply, **including** `<eos>` **/** `<|im_end|>` (or the model never stops); tokenize prompt & completion carefully so BPE doesn't merge across the boundary.
  - **Padding side:** **Right-pad** for training; **left-pad** for batched generation.
  - **Splits & decontamination:** Hold out *phrasings/templates* (not just random rows), include **negative examples** (e.g., 25% "no tool needed" so tool-tuned models don't always call tools), and decontaminate against eval sets via n-gram / MinHash overlap.
- **Catastrophic forgetting:** Narrow format SFT can collapse general reasoning even when generic perplexity barely moves! Mitigate via **behavioral regression suites**, 5–20% general **replay data**, KL penalty, adapter merging (**TIES / DARE**), or **multi-LoRA serving** (route only target traffic to the adapter).
- **Knowledge Distillation (KD):**
  - **Sequence-level KD:** SFT student on teacher completions (works across tokenizers & black-box APIs; watch teacher error propagation).
  - **Logit KD:** \(\alpha T^2 \text{KL}(p_t^T \Vert p_s^T) + (1-\alpha)\text{CE}\) — transfers soft "dark knowledge" (requires shared vocabulary).
  - **On-policy / GKD:** Student generates rollouts, teacher scores student's own prefixes (fixes exposure bias).
- **Multi-GPU Scaling:** **DDP** (full model copy per GPU, all-reduce grads) → **DeepSpeed ZeRO-1/2/3 & PyTorch FSDP** (shard optimizer states [1] → +grads [2] → +params [3], cutting VRAM by ~\(1/N\)) → **Tensor Parallelism** (intra-node NVLink) → **Pipeline / Context Parallelism** (inter-node / ring attention for 100K+ seqs).
- **Lab proof points to quote (Qwen3-0.6B/4B on 16 GB RTX 5080):** Ticket JSON LoRA `0.15 → 0.68` (+DPO `→ 0.78`) on unseen phrasings; tool-call LoRA `0.28 → 1.00` in 40 steps; Liger fused CE cut peak VRAM `18.2 → 8.6 GB` (`3.8×` tok/s); narrow SFT dropped math `0.68 → 0.00` while perplexity stayed flat (`9.2 → 9.0`), proving why behavioral regression tests are mandatory.

---

## 4. RAG — Your Strongest Area

### Pipeline

```
Ingest → Parse → Chunk → Embed → Index (Vector DB + BM25)
Query → (Route / Rewrite) → Hybrid Retrieve (ACL-filtered) → Cross-Encoder Rerank → Prompt → LLM → Cite & Verify
```

### Design Decisions & Talking Points

| Component             | Options / Trade-offs                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Chunking**          | Fixed-size + overlap (simple); recursive/markdown-structure; semantic; **parent-child** (retrieve small leaf, feed larger parent); **contextual retrieval** (prepend doc summary to chunk before embedding). Typical: 300–800 tokens, 10–20% overlap                                                                                                                                                                                                                                                                                                                                                                               |
| **Embeddings**        | BGE-M3, Qwen3-Embedding, E5, OpenAI `text-embedding-3`; **Matryoshka** allows dimension truncation; normalize for cosine                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| **Vector DB & Index** | pgvector, Qdrant, Milvus, Weaviate, Elasticsearch. **HNSW** (fast graph, RAM-heavy), **IVF-PQ** (clustered + compressed, slight recall drop) HNSW: **Multi-Layer Hierarchy:** Similar to a skip list, the data is organized in stacked layers:- **Upper Layers:** Sparse, with long-range "express" links for fast global navigation.- **Bottom Layer (Layer 0):** Dense, containing all data points connected by short-range links for fine-grained accuracy.- **Navigable Small Worlds (NSW):** Each layer acts as a proximity graph where nodes connect to their nearest neighbors, allowing greedy traversal toward a target |
| **Retrieval**         | Dense + **BM25 / SPLADE lexical hybrid** (catches exact SKUs, error codes, names) fused via **Reciprocal Rank Fusion (RRF)**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| **Reranking**         | Cross-encoder (`bge-reranker`, Cohere Rerank) or late-interaction (**ColBERT**) on top-50 → top-5 → biggest precision jump                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| **Query side**        | Query decomposition, HyDE, metadata extraction, **Agentic / Corrective RAG** (grade chunks → rewrite or fall back to web/abstain)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |

### Bi-Encoder vs Cross-Encoder vs ColBERT (`llm_internals_course/17`)

| Architecture                                          | When `q` & `d` interact                                                      | Cost per query                                             | Training & Symmetry                                                                                 |
| ----------------------------------------------------- | ---------------------------------------------------------------------------- | ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| **Bi-Encoder** (`all-MiniLM`, `BGE`, `E5`)            | Separate forward passes; meet only at final cosine/dot                       | **1** encoder pass + ANN lookup (docs pre-encoded offline) | Contrastive (`InfoNCE` / `MNRL` + in-batch & mined hard negatives); **symmetric** `s(q,d) = s(d,q)` |
| **Cross-Encoder** (`ms-marco-MiniLM`, `bge-reranker`) | Joint `[CLS] q [SEP] d [SEP]` — full token-to-token attention in every layer | **N** forward passes (nothing cacheable; linear in N)      | Pointwise BCE or listwise; **asymmetric**; often distilled as teacher into bi-encoders              |
| **Late Interaction (**`ColBERT`**)**                  | Precompute 1 vector/doc token; **MaxSim** sum over query tokens              | Fast search, ~100× larger index (1 vec/token)              | Contrastive + distillation; middle ground keeping token detail                                      |

- **Why bi-encoders miss fine distinctions:** Compressing a doc into 1 vector *before* seeing the query loses word-order direction, negation, and who-did-what.
- **Standard pattern:** Retrieve top-\(k\) (50–200) with hybrid BM25 + bi-encoder → rerank only top-\(k\) with cross-encoder. **Ceiling = retriever's** `recall@k` (reranker cannot recover missed docs).
- **Lab proof point (MiniLM-L6, 20 queries / 24 docs w/ hard negatives on RTX 5080):** `recall@1`: bi `0.85` vs cross `0.95`; direction/role twins (*"Paris→London"* vs *"London→Paris"*, *"acquired by"* vs *"acquired"*): bi `3/6` (cosines within `0.05`) vs cross `5/6`; latency: bi flat `~8 ms` (`100 → 5,000` docs) vs cross `35 → 183 → 884 ms`; **bi top-5 → cross rerank** matched full cross (`recall@1 0.95`, `MRR 0.975`) in 5 passes instead of 24.

### Common RAG Failures → Fixes

| Problem | Fix |
|---|---|
| Right doc not retrieved | Hybrid search (BM25 + dense), contextual chunk headers, query rewriting, metadata filters |
| Retrieved but wrong answer | Cross-encoder reranking, fewer/cleaner chunks, put best chunks first/last (fix "lost in the middle") |
| Hallucination | Enforce inline citations, groundedness verifier, explicit "abstain if not in context" path |
| Stale data / Access control | Content-hash incremental indexing; **pre-filter by user ACLs/RBAC inside Vector DB query** (critical at 20K users!) |

### RAG & LLM-as-Judge Evaluation (DeepEval / RAGAS)

- **Retrieval:** Context Recall, Context Precision, MRR (measures how high up the first relevant result appears in a ranked list across multiple queries), nDCG@k | **Generation:** Faithfulness, Answer Relevancy
- **LLM-as-Judge biases & fixes:** Judges suffer from **position bias** (swap A/B order), **verbosity bias** (prefer longer answers), and **self-preference**. Use narrow integer rubrics (1–5), require `reasoning` **field before** `score`, and calibrate the judge against 100–200 human-labeled examples.

---

## 5. AI Agents & Multi-Agent Systems

### Workflows vs Agents (Anthropic Principle)

- **Workflow:** Control flow is hardcoded in Python (chaining, routing, parallel map-reduce, evaluator-optimizer); LLMs just execute nodes.
- **Agent:** LLM dynamically chooses tools, observations, and loop termination (**ReAct**).
- **Rule:** Start with the simplest deterministic workflow; add open-ended agency only when steps can't be predicted upfront.

### Multi-Agent Topologies

| Pattern                               | Shape                          | Best For                                      | Key Failure Mode & Mitigation                                                                             |
| ------------------------------------- | ------------------------------ | --------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| **Supervisor / Agents-as-Tools**      | Star                           | Specialist domains, central governance        | Extra LLM hop per step; supervisor skips workers → enforce preconditions in code                          |
| **Handoffs / Swarm**                  | Peer-to-peer                   | Conversational triage (support → billing)     | Ping-pong loops & **handoff amnesia** → pass open task explicitly, cap handoffs                           |
| **Orchestrator-Workers (**`Send`**)** | Dynamic fan-out                | Deep research, parallel solvers (`agent_lab`) | Correlated failures if prompts match → assign **diverse strategies** + independent verifier               |
| **Plan-and-Execute**                  | Planner → Executor + Replanner | Long-horizon multi-step tasks                 | Brittle initial plans → replan on unexpected tool observations                                            |
| **Evaluator-Optimizer**               | Generator ↔ Critic             | Code gen, extraction, SQL                     | Un-grounded self-critique breaks working code → ground critic in unit tests/validators; keep best attempt |

### LangGraph Internals (Production Must-Knows)

- **Pregel execution:** Runs in discrete **super-steps** (all active nodes run in parallel → state updates merge atomically via reducers → checkpoint saved).
- **State & Reducers:**  Nodes return *partial* state dicts. Default overwrites; `operator.add` appends lists; `add_messages` upserts by message ID & handles `RemoveMessage`. *Gotcha:* Parallel branches updating the same key without a reducer raise `InvalidUpdateError`. (**reducers** (functions that take the current state value and the new update, returning the combined result)
- **Routing primitives:** Pure `add_conditional_edges`, `Command(update=..., goto=...)` (atomic state update + route in one return, including `Command.PARENT` from subgraphs), and `Send(node, payload)` for dynamic map-reduce fan-out.
- **Persistence & HITL (**`interrupt`**):** Postgres checkpointer gives multi-turn `thread_id` state, crash recovery, and time-travel (`get_state_history`).
  - **Critical** `interrupt()` **gotcha:** Calling `Command(resume=val)` **re-runs the paused node from line 1**! Any DB write or external API call *before* `interrupt()` must be idempotent or placed in an earlier node.
- **Streaming modes:** `messages` (token-by-token UI), `updates` (node deltas), `values` (full state), `custom` (`get_stream_writer()` progress events), `subgraphs=True`.

### Context Engineering & Memory Taxonomy

- **Four Context Moves:** **Write** (scratchpads, todo lists, files) · **Select** (retrieve relevant memories/tools) · **Compress** (rolling summary, compact old tool outputs to fit KV budget) · **Isolate** (sub-agents get fresh contexts and return compact summaries).
- **Memory Layers:**
  - *Short-term:* Thread messages in Checkpointer (trimmed/summarized).
  - *Long-term (*`Store`*, cross-thread, user-namespaced):* **Semantic** (user facts/preferences), **Episodic** (past successful trajectories / dynamic few-shots), **Procedural** (evolving system instructions). Written on the hot path or async background workers.

### Tooling, Protocols (MCP/A2A), Sandboxing & Agent Evals

- **Tool design:** Keep `<15–20` tools per agent (accuracy drops past that → split agents or use dynamic tool retrieval); narrow typed schemas; **idempotent writes**; return actionable error strings to the LLM (`"Unknown SKU; valid format: XX-000"`) instead of raising unhandled exceptions.
- **Constrained decoding gotcha:** Grammar/JSON-schema enforcement (`xgrammar`) guarantees valid JSON *shape*, **not** semantics — the model never sees Pydantic descriptions unless you render them in the prompt, and `reasoning` fields must precede `score`/`route` fields.
- **Protocols:** **MCP (Model Context Protocol)** standardizes **Tools** (model-called), **Resources** (app-attached data), and **Prompts** over JSON-RPC (`stdio` local or **Streamable HTTP** + OAuth remote). Watch out for **tool poisoning / rug-pulls** and **indirect prompt injection** via untrusted tool results. **A2A** handles cross-vendor agent-to-agent delegation.
- **Code & Agent Sandboxing:** Isolated containers per agent (Docker / Firecracker / E2B), non-root, `--cap-drop ALL`, CPU/RAM/PID caps, wall-clock + per-command timeouts, read-only candidate mounts, network egress controls, **zero secrets in env/mounts**.
- **3-Layer Agent Evaluation:**
  1. *Deterministic unit tests:* Scripted fake LLM `AIMessage(tool_calls=...)` testing graph edges, retries, and HITL interrupts.
  2. *Trajectory evals:* Compare tool-call sequences against reference (`exact` / `unordered` / `superset`) + step/token efficiency.
  3. *Outcome evals:* Deterministic code/DB state assertions first (verification > majority voting!), rubric LLM-as-judge second.

---

## 6. LLM Inference & Optimization (Triton / vLLM / Quantization)

### Prefill vs Decode & KV Cache Math

- **Two phases:** **Prefill** processes the prompt in parallel → **compute-bound** (drives **TTFT**). **Decode** generates 1 token/step loading all weights → **memory-bandwidth-bound** (drives **TPOT / ITL**).
- **Weight memory:** \(\text{Params} \times \text{bytes/param}\) (7B @ FP16 ≈ 14 GB; @ INT4 ≈ 3.5–4 GB).
- **KV Cache memory formula:**
  \[
  \text{KV Bytes} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{seq\_len} \times \text{batch} \times \text{bytes}
  \]

  *(Reduced by GQA/MLA, FP8 KV cache quantization, PagedAttention, prefix caching, and context compaction).*

### Quantization

| Format | Notes |
|---|---|
| FP16 / BF16 | 2 B/param; BF16 matches FP32 exponent range (no overflow) |
| FP8 (W8A8) | Native Tensor Core matmuls on Hopper/Ada/Blackwell — sweet spot for high-QPS serving |
| INT8 (`SmoothQuant`) | W8A8; migrates activation outliers into weights so both quantize cleanly |
| INT4 (`AWQ`, `GPTQ`) | Weight-only (W4A16); **AWQ** scales salient channels identified by activation magnitude; huge bandwidth speedup at low-to-mid batch sizes |
| GGUF / NVFP4 | `llama.cpp` CPU/edge k-quants; hardware 4-bit float on Blackwell |

- **PTQ** = fast calibration on ~128–512 domain samples; **QAT** = simulate quantization in training when INT4/FP8 PTQ drops task accuracy.

### Serving Stack & High-Throughput Techniques

| Tool / Technique | Why It Matters |
|---|---|
| **vLLM / SGLang** | **PagedAttention** (<4% KV waste), **continuous batching**, **Radix/prefix caching**, **Multi-LoRA** (`--enable-lora`) |
| **TensorRT-LLM + Triton** | Compiled kernel fusion + Triton multi-model ensembles (e.g., VAD → ASR → LLM), dynamic batching, gRPC/C++ backend |
| **Chunked Prefill** | Splits long prefills into fixed token chunks batched alongside decodes → prevents long prompts from stalling TPOT |
| **Disaggregated Serving** | Separate GPU pools for compute-heavy Prefill vs bandwidth-heavy Decode, streaming KV blocks over RDMA/NVLink |
| **Speculative Decoding** | Small draft model / Medusa / EAGLE heads propose \(k\) tokens; target model verifies in **1 forward pass** (lossless, 1.5–2.5× lower TPOT) |
| **Parallelism** | **Tensor Parallel** (split layer heads/FFN within node over NVLink) vs **Pipeline Parallel** (split layers across nodes) |

### Roofline & Lab Proof Points (`inference_course/00–02`, RTX 5080 16 GB)

- **Roofline:** Attainable FLOP/s = \(\min(\text{peak}, \text{BW} \times \text{AI})\). Measured **889 GB/s** DRAM read, **112 TFLOPS BF16** (vs **384 TFLOPS FP8**, 3.4× for prefill) → ridge **~126 FLOP/byte**. Batch-1 decode has AI ≈ 1 (memory-bound; 8192² BF16 matmul takes `0.18 ms` at `M=1` vs `0.20 ms` at `M=64` — batching is nearly free until `M≈128` or until KV reads outgrow weights).
- **Exact decode bytes:** `params × bits / 8` undercounts quantized models because BF16 `lm_head` stays unquantized (Qwen3.5-9B w4a16 `lm_head` = **2.03 GB = 25%** of decode bytes; Qwen3-8B-AWQ reads **4.85 GB/step → 182 tok/s ceiling**, measured **120 tok/s = 66% efficiency**).
- **Serving & goodput:** Prefix cache cut repeated 4K-prompt TTFT `803 → 22 ms` **(37×)**; continuous batching scaled `105 → 419 tok/s` (1→4 streams, flat TPOT), but at 8 streams TTFT spiked `214 ms → 2.6 s` and **goodput collapsed** `1.64 → 0.20 req/s` — optimize **goodput under SLO**, not raw throughput.

---

## 7. Multimodal / VLM & Voice AI (Your Differentiators)

### VLM & Document / Invoice Pipelines (Matches Your Pitch!)

```
PDF/Image → Dynamic High-Res Tiling → Vision Encoder (ViT/SigLIP) → Projector/Merger → LLM → JSON + BBoxes → Invariant Checks → Auto-Approve or L1/L2 HITL
```

- **How modern VLMs work:** Vision backbone (**SigLIP / ViT**) encodes patches → **MLP / Pixel-Shuffle projector** compresses visual tokens into LLM embedding space → concatenated with text tokens.
- **Invoice resolution gotcha:** Fixed \(336\times 336\) resize blurs tiny line-item digits! Modern VLMs (Qwen2.5-VL, InternVL, Pixtral) use **native dynamic resolution / tiling**, which preserves text legibility but emits **1K–4K+ visual tokens/page** (watch TTFT & KV cache!).
- **VLM vs OCR + Text LLM:** OCR (`PaddleOCR`/Textract) + text LLM is cheaper and faster on clean templates; **end-to-end VLMs** win on messy multi-column tables, stamps, skew, handwriting, and direct visual grounding.
- **Production HITL routing (never trust verbalized LLM confidence!):** Gate auto-approval on **deterministic accounting invariants** (`sum(line_items) + tax - discount == total`, valid PO/vendor match in ERP, currency/date sanity, duplicate-invoice check) + field token logprobs / multi-pass agreement; route anomalies to L1/L2 human queues with bounding-box highlights and immutable audit logs.

### Real-Time Voice AI (< 800 ms Voice-to-Voice)

```
Mic → AEC + VAD + Semantic Turn Detector → Streaming ASR (Faster Whisper) → LLM (SSE) → Clause-Chunked TTS → Speaker
                     ↑_________________________ WebRTC / Twilio Media Stream _________________________↓
```

- **Turn detection / Endpointing:** Raw silence VAD either cuts users off mid-pause ("let me check...") or adds 1s lag → combine VAD (`Silero`) with a lightweight **semantic end-of-turn (EOU) model** that inspects partial transcript completeness.
- **Full-duplex Barge-in:** Require **AEC (Acoustic Echo Cancellation)** so the bot doesn't hear itself; on user speech start, immediately cancel the in-flight LLM stream, flush the TTS/WebRTC outbound audio buffer, and **truncate assistant chat history to only the words actually spoken** before interruption.
- **Latency tricks:** Prefer **WebRTC** (UDP, jitter handling) for client audio; stream LLM tokens into TTS at the **first clause/punctuation boundary**; play natural conversational acks/fillers when awaiting slow backend tool calls; evaluate **speech-to-speech** models (Nova Sonic, GPT Realtime) vs cascaded ASR→LLM→TTS (cascaded gives easier PII redaction, deterministic guardrails, and auditability).

---

## 8. ML System Design & Security Framework

**45-Minute Blueprint:**

1. **Clarify (5m):** Users, QPS/concurrency, latency SLA (TTFT p95), accuracy bar, data residency/PII, budget.
2. **Metrics (3m):** *Offline* (Recall@k, exact-match, trajectory pass rate) + *Online* (task completion, deflection rate, HITL escalation %, cost/successful task, p95 latency).
3. **Data & Ingestion (5m):** Sources, parsing, ACL tags, synthetic/human golden eval set.
4. **Architecture (12m):** Baseline first (Prompt + Hybrid RAG), then justify upgrades (Reranker, LoRA/Distillation, LangGraph HITL).
5. **Serving & Cost (10m):** Model routing (0.6B/8B vs 70B), quantization (FP8/AWQ), prefix caching, async queues (Celery/Kafka) for batch docs.
6. **Guardrails, Evals & Monitoring (10m):** Security, CI eval gates, canary rollout, drift & trace alerts.

### Critical Production Gotchas to Mention Proactively

- **Semantic cache trap:** Never semantic-cache queries with entity IDs, user-specific state, or negations (*"Cancel order #123"* vs *"#124"*, *"Is X covered?"* vs *"Is X NOT covered?"* have ~0.98 cosine similarity!). Scope caches strictly or normalize intent + exact parameters first.
- **Direct vs Indirect Prompt Injection:** *Direct* = malicious user prompt; *Indirect* = untrusted instructions hidden inside retrieved docs, invoices, emails, or MCP tool outputs. **Defense-in-depth:** spotlight/delimit untrusted data, input/output guardrail classifiers, least-privilege scoped credentials, outbound domain allowlists, and **deterministic code/HITL policy gates** on state-changing tools.

---

## 9. MLOps & LLMOps

| Area | Tools |
|---|---|
| Experiment & Eval tracking | Weights & Biases, MLflow, LangSmith, **Langfuse** (self-hostable), DeepEval / Promptfoo |
| Data / Model versioning | Hugging Face Hub, DVC, MLflow Model Registry, LakeFS |
| Orchestration | Airflow, Prefect, Dagster, Kubeflow |
| Serving & Gateway | vLLM, Triton, TensorRT-LLM, LiteLLM / Envoy AI Gateway, FastAPI |
| Deployment & Infra | Docker, Kubernetes (KServe / Ray Serve), Helm, GitHub Actions CI |
| Monitoring | Prometheus + Grafana (GPU/KV-cache/TTFT), OpenTelemetry, Evidently (drift) |

- **Data drift** = input query/doc distribution shifts; **Concept drift** = correct answer/policy changes for the same input.
- **Rollout progression:** Offline Golden Eval → **Shadow mode** (mirror live traffic, zero user impact) → **Canary (1–5%)** → **A/B test** with automatic rollback triggers.

---

## 10. Behavioral — STAR Stories From Your Resume

| Question | Story | Key Metric / Proof |
|---|---|---|
| Biggest impact | Enterprise RAG AI Assistant (hybrid search, ACLs, citations) | **20,000+ employees** |
| Hardest technical problem | Full-duplex voice agent (streaming pipeline, barge-in, turn latency) | **~80% support workload target** |
| Reliability / ownership | VLM Invoice HITL pipeline (accounting invariants, retries, L1/L2 queues, audit logs) | **Zero unverified payouts** |
| Performance optimization | Triton + quantization + batching / KV cache tuning | **Lower GPU cost & p95 latency** |
| Scale & systems depth | High-concurrency Twisted async TCP server | **100K+ concurrent connections** |
| Initiative / R&D | Local RTX 5080 lab: 5 runnable courses (`ml_course`, `llm_internals_course`, `finetune_course`, `inference_course`, `langgraph_course`) + sandboxed `agent_lab` | **From-scratch parity & measured ablations** |

**STAR:** Situation (1 line) → Task (1 line) → **Action (70% of time — say "I designed / measured / fixed")** → Result (quantified).

---

## 11. Rapid-Fire Q&A

- **Why does RAG hallucinate?** Bad retrieval, noisy chunks ("lost in the middle"), or weak grounding instructions → inspect retrieval recall first.
- **Why not 1M-token context instead of RAG?** \(O(n^2)\) prefill cost & high TTFT, quality degradation in the middle, no per-chunk RBAC/ACL enforcement, and stale context.
- **Why** `-100` **in SFT labels?** PyTorch `CrossEntropyLoss(ignore_index=-100)` masks prompt tokens so gradients only come from assistant completions (keep `<eos>` unmasked!).
- **Why target all linear layers in LoRA?** QLoRA ablations showed adapting FFN (`gate, up, down`) + all attention projections matches full FT far better than raising rank \(r\) on `q, v` alone.
- **Why did DPO hurt generation fluency?** Over-optimization / missing SFT warmup caused chosen log-probs to drop while widening the margin → lower LR (`5e-6`), increase \(\beta\), or add NLL loss.
- **How does GRPO save memory over PPO?** Replaces PPO's full-size value/critic network with the mean/std reward of \(G\) sampled completions for the same prompt.
- **What happens on LangGraph** `Command(resume=...)`**?** The interrupted node re-runs from the top; anything before `interrupt()` must be side-effect-free/idempotent.
- **Why did constrained JSON output give bad answers?** Grammar enforcement hides schema descriptions from the model and forces premature token commitments if `score`/`label` comes before `reasoning`.
- **Why BERT's 80/10/10 MLM masking?** `[MASK]` never appears at fine-tune/inference time; keeping 10% random + 10% unchanged forces good representations at every position, not just `[MASK]`.
- **Why do bi-encoders struggle on "Paris→London" vs "London→Paris"?** They compress the whole doc into one vector before seeing the query (and cosine is symmetric); cross-encoders attend query tokens to doc tokens at every layer (`3/6 → 5/6` on direction twins).
- **What should initial loss be for a randomly initialized LM?** \(\ln V\) (uniform probability \(1/V\) over vocabulary \(V\)); a quick sanity check that tokenization, shapes, and masking aren't broken.
- **How do temperature and** `top_p` **differ?** Temperature divides logits (`logits / T`: lower = sharper/more deterministic, higher = flatter/more random); `top_p` keeps the smallest set of top tokens whose **cumulative probability** \(\ge p\) (not \(p\%\) of token count).
- **Why is** `params × bits / 8` **wrong for quantized decode speed?** Embeddings are lookup-only (excluded), while `lm_head` often stays BF16 (25% of decode bytes in Qwen3.5-9B w4a16); measure real tensor bytes from safetensors headers.
- **Why AdamW instead of Adam + L2?** Under L2-in-Adam, zero-gradient weights get normalized into full-size decay steps and collapse (`4.5e-10` kept in `ml_course/12`), whereas AdamW decouples weight decay uniformly (`0.55` kept).
- **Cosine vs dot product?** Identical when vectors are L2-normalized; dot product is faster in SIMD/GPU kernels.
- **How do you handle PII?** Detect/redact pre-LLM (`Presidio` + regex checksums), self-host behind VPC, scrub traces/logs, tokenize reversible entities only when tools need them.

---

## 12. Python Fundamentals (Rapid Revision)

### Runtime & Memory

| Concept | One-liner |
|---|---|
| How Python runs | Source → **bytecode** (`.pyc` in `__pycache__`) → executed by the **PVM** (interpreter loop). No ahead-of-time machine code (3.13+ has an experimental JIT) |
| `.py` vs `.pyc` | `.py` = source; `.pyc` = cached compiled bytecode, reused if the source hasn't changed |
| Memory management | All objects live on a **private heap** managed by the interpreter; allocation/free is automatic |
| Reference counting | Every object counts its references; freed **immediately** when the count hits 0 |
| Garbage collector (`gc`) | Generational cyclic GC cleans **reference cycles** (a↔b) that refcounting can't free |
| `id()` / `is` vs `==` | `id(obj)` = identity (address in CPython). `is` → same object; `==` → equal value (`__eq__`). Use `is` only for `None`/sentinels |
| Interning | Small ints `-5..256` and identifier-like strings are cached → `a is b` may be `True`. `1000 is 1000` depends on the compiler: never rely on it (`sys.intern()` to force strings) |
| Pass-by? | **Pass by object reference**: the function gets the same object; mutating it is visible to the caller, rebinding the name is not |
| GIL | Lock that lets one thread run Python bytecode at a time → simple, safe refcounting, but no CPU parallelism with threads. Released during I/O, `sleep`, and in C code (NumPy, PyTorch) |
| Free-threaded Python | PEP 703: `python3.13t` (experimental) → **3.14 officially supported** optional no-GIL build; default build still has the GIL. Threads give real CPU parallelism there |
| What `import` does | Check `sys.modules` cache → search `sys.path` (script dir, `PYTHONPATH`, site-packages) → compile to `.pyc` → **execute module once** → bind name |
| Import from another dir | `sys.path.append("/path")` (quick hack), set `PYTHONPATH`, or better: make it an installable package (`pip install -e .`) |
| PEP 8 | Official style guide: 4-space indent, `snake_case` funcs/vars, `PascalCase` classes, `UPPER_CASE` constants, ≤79/99-char lines. Enforce with `ruff`/`black` |
| `help()` / `dir()` | `help(x)` → docstring/docs; `dir(x)` → list of attributes and methods |
| Memory profiling | `tracemalloc` (stdlib, snapshots/diffs), `memory_profiler` (line-by-line), `sys.getsizeof` (shallow size only) |
| Reduce memory | `__slots__`, generators instead of lists, tuples for fixed data, `array`/NumPy for numbers, `lru_cache(maxsize=N)` (bounded) |

### Data Types, Scope & Copies

| Concept | One-liner |
|---|---|
| Mutable vs immutable | Mutable: `list`, `dict`, `set`, custom objects. Immutable: `int`, `float`, `str`, `tuple`, `frozenset`, `bytes` |
| Hashable | Only immutable (hashable) objects can be dict keys / set members. Defining `__eq__` without `__hash__` makes a class unhashable |
| list vs tuple | list = mutable, growable; tuple = immutable, lighter, hashable (if items are) → use for fixed records / dict keys |
| Complexity | `list`: index O(1), append O(1) amortized, `in`/insert(0) O(n). `dict`/`set`: lookup/insert O(1) avg. dict keeps insertion order (3.7+) |
| `collections` | `deque` (O(1) both ends), `Counter`, `defaultdict`, `OrderedDict` (`move_to_end` → LRU), `namedtuple`; `heapq` for top-k |
| Shallow vs deep copy | `copy.copy` / `list(a)` / `a[:]` copy the outer container only (inner objects shared); `copy.deepcopy` copies recursively |
| LEGB scope | Name lookup order: **L**ocal → **E**nclosing function → **G**lobal (module) → **B**uilt-in |
| `global` / `nonlocal` | `global x` → assign module-level var; `nonlocal x` → assign the enclosing function's var (closures) |
| Comprehensions | `[x for x in a if x > 5]`, nested `[y for row in m for y in row]`, dict `{k: v for ...}`, set `{...}`, generator `(x*x for x in a)` |
| Walrus / match | `if (n := len(data)) > 2:` assigns inside an expression (3.8); `match code: case 200 \| 201: ...` structural pattern matching (3.10) |

```python
import copy
a = [[1], [2]]
s, d = copy.copy(a), copy.deepcopy(a)
a[0].append(9)        # s → [[1, 9], [2]] (shared inner list)   d → [[1], [2]]
```

### Functions

| Concept | One-liner |
|---|---|
| `*args` / `**kwargs` | Collect extra positional args into a **tuple** / keyword args into a **dict**; also unpack at call: `f(*lst, **d)` |
| Mutable default gotcha | Defaults are evaluated **once at definition** → a `[]` default is shared across calls. Use `None` + create inside |
| Lambda | Anonymous one-expression function: `lambda x, y: x + y`. ✅ short inline key/callback. ❌ one expression only, no statements, no docstring, no annotations, hurts readability |
| `map` / `filter` | `map(f, it)` → lazy iterator of `f(x)` for every item; `filter(pred, it)` → lazy iterator of items where `pred(x)` is truthy. A comprehension is usually more Pythonic |
| `sorted` with key | `sorted(users, key=lambda u: u.age, reverse=True)`; `max(words, key=len)` |
| First-class functions | Functions are objects: assign them, pass them as args, return them, store them in dicts |
| Higher-order function | Takes a function and/or returns one: `map`, `filter`, `sorted(key=)`, decorators |
| Closure | Inner function that **remembers variables of its enclosing scope** after the outer function returned (stored in `__closure__` cells) |
| Annotations / type hints | `def f(x: int) -> str:` stored in `__annotations__`; **not enforced at runtime** (checked by mypy/pyright; validated at runtime by Pydantic) |
| Function overloading | No real overloading (last `def` wins). Simulate with default args/`*args`, or `functools.singledispatch` (dispatch on the first arg's type) |
| Memoization | Cache results of pure, expensive calls: `@functools.lru_cache(maxsize=128)` or `@functools.cache` (unbounded) |

```python
def f(x=[]):  x.append(1); return x     # f() → [1], f() → [1, 1]  ← bug
def f(x=None):
    x = [] if x is None else x          # fix: new list per call
    x.append(1); return x

def make_multiplier(factor):            # closure
    def multiply(x): return x * factor  # remembers factor
    return multiply
double = make_multiplier(2); double(5)  # 10

def counter():                          # nonlocal: modify enclosing var
    n = 0
    def inc():
        nonlocal n; n += 1; return n
    return inc
```

### Decorators

**Decorator** = a function that takes a function and returns a new (wrapped) function, adding behavior (logging, timing, auth, retries, caching) without changing its code. `@deco` above `def f` means `f = deco(f)`. Remember: **func → wrapper → return wrapper**.

```python
from functools import wraps

def log(func):
    @wraps(func)                        # keep func.__name__ / __doc__
    def wrapper(*args, **kwargs):
        print(f"calling {func.__name__}{args}")
        return func(*args, **kwargs)
    return wrapper

def repeat(n):                          # decorator WITH args = 3 levels
    def deco(func):
        @wraps(func)
        def wrapper(*a, **k): return [func(*a, **k) for _ in range(n)]
        return wrapper
    return deco

@log
def add(a, b): return a + b             # add(2, 3) → prints, returns 5
```

| Concept | One-liner |
|---|---|
| Class-based decorator | Store `func` in `__init__`, act as the wrapper in `__call__` |
| Stacking | `@a` over `@b` over `def f` → `f = a(b(f))` (bottom applied first, top runs first) |
| Built-in decorators | `@property`, `@classmethod`, `@staticmethod`, `@functools.cache`/`lru_cache`, `@dataclass`, `@contextmanager`, `@abstractmethod` |

### Iterators & Generators

| Concept | One-liner |
|---|---|
| Iterable | Has `__iter__` (list, dict, str, file); `iter(x)` gives an iterator |
| Iterator | Has `__iter__` + `__next__`; `next()` returns items, raises `StopIteration` at the end; **single pass** |
| Generator function | Uses `yield` → calling it returns a generator (an iterator); it **pauses** at each `yield` and resumes on `next()` |
| Generator expression | `(x*x for x in range(10**9))` → lazy, O(1) memory vs a list comprehension |
| Iterator vs generator | Every generator is an iterator; a generator is the easy way to write one (no class, state kept automatically) |
| Why generators | Stream large files/DB rows/API pages without loading everything; build pipelines (`yield from` to delegate) |

```python
def countdown(n):
    while n > 0:
        yield n
        n -= 1
gen = countdown(3)
next(gen)    # 3
list(gen)    # [2, 1]  (continues where it paused; now exhausted)
```

### OOP

| Concept | One-liner |
|---|---|
| Class vs object | Class = blueprint (itself an object, instance of `type`); object = instance with its own state in `__dict__` |
| `self` | The instance the method was called on; passed automatically (`obj.m()` == `Cls.m(obj)`) |
| Instance method | `def m(self)`: uses instance state |
| `@classmethod` | `def m(cls)`: bound to the class; used for **alternative constructors** (`from_json`) and class-level state; callable from class or instance |
| `@staticmethod` | No `self`/`cls`: a plain function namespaced in the class (helpers/validators) |
| `@property` | Method accessed like an attribute (`c.area`, no parentheses); add `@x.setter` for validated assignment |
| `__new__` vs `__init__` | `__new__(cls)` **creates and returns** the instance (singletons, subclassing immutables like `str`); `__init__(self)` **initializes** it |
| Inheritance types | Single (B→A), Multiple (C→A, B), Multilevel (C→B→A), Hierarchical (B, C→A), Hybrid (mix) |
| `super()` | Calls the **next class in the MRO** (not just "the parent"); avoids hard-coding parent names |
| MRO | Order Python searches classes for a method under multiple inheritance, computed by **C3 linearization**: child before parents, left-to-right, each class once. See `Cls.__mro__` |
| Mixin | Small class adding one behavior via multiple inheritance, not meant to stand alone (Django `LoginRequiredMixin`) |
| Encapsulation | Bundle data + methods in a class and restrict direct access (by naming convention / properties) |
| Abstraction | Expose *what* an object does and hide *how* (ABCs, interfaces) |
| Inheritance | Child class reuses and extends the parent's attributes and methods |
| Polymorphism | Same interface, different behavior: method overriding, duck typing (`len()` works on anything with `__len__`) |
| Abstract class | `class Shape(ABC)` with `@abstractmethod`: **can't be instantiated**; subclasses must implement all abstract methods |
| Access "specifiers" | No real private. `_x` = protected by convention; `__x` = **name mangling** → stored as `_ClassName__x` (avoids subclass clashes, still reachable) |
| `isinstance` / `issubclass` | Check object type / class hierarchy (both respect inheritance and ABCs) |
| Composition vs inheritance | Prefer "has-a" (composition) over deep "is-a" trees: more flexible, less coupling |

```python
class A:
    def hi(self): return "A"
class B(A):
    def hi(self): return "B>" + super().hi()
class C(A):
    def hi(self): return "C>" + super().hi()
class D(B, C): pass

D().hi()     # 'B>C>A'  (super() in B goes to C, not A!)
D.__mro__    # D → B → C → A → object

class Person:
    def __init__(self, name, age): self.name, self.age = name, age
    @classmethod
    def from_birth_year(cls, name, year): return cls(name, 2026 - year)
    @staticmethod
    def is_adult(age): return age >= 18
    @property
    def label(self): return f"{self.name} ({self.age})"
```

### Dunder Methods & Advanced OOP

| Concept | One-liner |
|---|---|
| Dunder / magic methods | `__x__` hooks Python calls for you: `__init__`, `__len__`, `__eq__`, `__add__`, `__getitem__`, `__iter__` (operator overloading). (`__main__` is a module name, not a method) |
| `__str__` vs `__repr__` | `__str__` → readable, for users (`print`); `__repr__` → unambiguous, for developers (REPL, logs). `str()` falls back to `__repr__` |
| `__call__` | Makes instances callable like functions (`add5(10)`); used for class-based decorators and stateful callables |
| `__del__` | Finalizer run when the object is garbage-collected. **Timing not guaranteed** → use context managers or `weakref.finalize` for cleanup (Python has no `finalize()` method) |
| Context manager | `with` calls `__enter__` (setup, returns the `as` value) and `__exit__(exc_type, exc, tb)` (always cleans up; return `True` to swallow the exception). Files, locks, DB sessions |
| `@contextmanager` | Generator-based context manager: code before `yield` = enter, `finally` = exit |
| Descriptor | Class defining `__get__`/`__set__`/`__delete__` that controls attribute access on **another** class. Powers `property`, methods, Django/SQLAlchemy fields |
| `@property` vs descriptor | `property` is a built-in descriptor for **one** attribute; a custom descriptor is **reusable** across many attributes/classes |
| `__slots__` | Fixed attribute list → no per-instance `__dict__` → less memory, faster access; can't add new attributes. Subclasses get a `__dict__` again unless they define `__slots__` too |
| Metaclass | "Class of a class" (`type` is the default). Hooks into class creation to register/validate/modify classes: ORMs, plugin registries, Django models |
| Metaprogramming | Code that inspects or modifies code at **runtime**: decorators, metaclasses, `type(name, bases, dict)`, `getattr`/`setattr` |
| `@dataclass` | Auto-generates `__init__`, `__repr__`, `__eq__` from type-hinted fields; `frozen=True` → immutable + hashable; `field(default_factory=list)` for mutable defaults |
| dataclass vs Pydantic | dataclass = no validation (fast, stdlib); Pydantic = **runtime validation/parsing**, JSON schema (FastAPI, LLM structured output) |
| Typing essentials | `list[int]`, `X \| None`, `Literal`, `TypedDict`, `Protocol` (structural "duck" interface), generics `def f[T](x: T) -> T` (3.12) |

```python
from contextlib import contextmanager
@contextmanager
def timer():
    t0 = time.perf_counter()
    try: yield
    finally: print(f"took {time.perf_counter() - t0:.3f}s")

class Positive:                               # reusable descriptor
    def __set_name__(self, owner, name): self.name = "_" + name
    def __get__(self, obj, objtype=None): return getattr(obj, self.name)
    def __set__(self, obj, value):
        if value <= 0: raise ValueError(f"{self.name[1:]} must be > 0")
        setattr(obj, self.name, value)
class Order:
    qty = Positive()                          # Order(-1) → ValueError

class Registry(type):                         # metaclass: auto-register classes
    classes = {}
    def __new__(mcs, name, bases, ns):
        cls = super().__new__(mcs, name, bases, ns)
        mcs.classes[name] = cls
        return cls
class Plugin(metaclass=Registry): pass        # Registry.classes == {'Plugin': ...}
```

### Exceptions

| Block | Runs when |
|---|---|
| `try` | Always: code that might fail |
| `except E as e` | An exception of type `E` (or a subclass) is raised. Catch specific exceptions, not bare `except:` |
| `else` | **No exception** happened (keeps the success path out of `try`) |
| `finally` | **Always**, even after `return`/`break` (cleanup) |
| `raise ... from e` | Re-raise with the cause chained; custom errors subclass `Exception` |
| `ExceptionGroup` / `except*` | 3.11+: handle multiple concurrent errors (e.g. from `asyncio.TaskGroup`) |

### Concurrency & Parallelism

| Concept | One-liner |
|---|---|
| Concurrency vs parallelism | Concurrency = **dealing with** many tasks by interleaving (asyncio, threads on I/O); parallelism = **doing** many at the same instant on multiple cores (processes, GPU) |
| I/O-bound vs CPU-bound | Waiting on network/disk/DB → threads or asyncio. Heavy computation → processes (or C/NumPy code that releases the GIL) |
| Thread vs process | Threads share one address space (cheap, need locks, GIL-limited); processes have separate memory + their own interpreter/GIL (true parallelism, costly to start, data must be pickled) |
| Bypass the GIL | `multiprocessing` / `ProcessPoolExecutor`, C extensions/Cython/NumPy/PyTorch, free-threaded 3.14t build, subinterpreters (3.14 `concurrent.interpreters`) |
| `threading.Lock` | Mutex: one thread at a time in a critical section; use `with lock:`. `RLock` = re-entrant by the same thread |
| Race condition | Result depends on thread timing (e.g. unsynchronized `total += 1`) → protect shared state with locks or avoid sharing |
| Deadlock | Two threads each hold a lock and wait for the other's → avoid with a **fixed lock order**, `lock.acquire(timeout=...)`, fewer shared locks |
| Daemon thread | Background thread killed automatically when the main program exits: `Thread(target=f, daemon=True)` |
| Thread communication | `queue.Queue` (thread-safe FIFO; producer/consumer) |
| Process communication | `multiprocessing.Queue`/`Pipe`, `Manager().dict()` (proxy, slow), `shared_memory` (zero-copy buffers for NumPy). Globals are **not** shared |
| Pools | `ThreadPoolExecutor` / `ProcessPoolExecutor` (`concurrent.futures`) or `multiprocessing.Pool(4).map(f, items)` |
| Windows gotcha | Processes use **spawn** → put process-starting code under `if __name__ == "__main__":` |
| asyncio | Single-threaded cooperative concurrency for many I/O waits (1000s of HTTP/LLM calls) using `async`/`await` |
| Coroutine | `async def` function; calling it returns a coroutine object, which runs only when awaited or scheduled |
| Event loop | Runs ready tasks; when a task hits `await` on I/O it **yields control** and the loop runs another task |
| `await` vs `create_task` | `await coro` → run it and wait now (sequential); `asyncio.create_task(coro)` → schedule it in the background, await the task later (concurrent) |
| `gather` / `TaskGroup` | `await asyncio.gather(*coros, return_exceptions=True)` runs them concurrently; `async with asyncio.TaskGroup()` (3.11+) adds structured cancellation |
| Limits & timeouts | `asyncio.Semaphore(n)` caps concurrency; `asyncio.wait_for(coro, timeout)` / `asyncio.timeout()` |
| Blocking code in async | Never call blocking I/O in a coroutine (it freezes the loop). Use `await asyncio.to_thread(f)` or `loop.run_in_executor(pool, f)` (`ProcessPoolExecutor` for CPU work) |
| `asyncio.run()` inside a loop | `RuntimeError: cannot be called from a running event loop` → just `await` instead (Jupyter already runs a loop) |
| Debugging concurrency | Log with timestamps + thread/task names, minimise shared mutable state, `asyncio` debug mode (`PYTHONASYNCIODEBUG=1`), look for missing `await`s |

```python
import threading, asyncio
t1 = threading.Thread(target=work, args=(10,)); t1.start(); t1.join()   # same API for multiprocessing.Process

async def fetch(i):
    await asyncio.sleep(0.1); return i            # I/O wait → loop switches tasks
async def main():
    bg = asyncio.create_task(fetch(0))            # scheduled in background
    rs = await asyncio.gather(*(fetch(i) for i in range(1, 4)))   # concurrent: ~0.1 s total
    total = await asyncio.to_thread(sum, [1, 2])  # blocking call off the loop
    return await bg, rs, total
asyncio.run(main())                               # (0, [1, 2, 3], 3)
```

### Misc Gotchas

| Gotcha | One-liner |
|---|---|
| Time zones | Store/compute in **UTC**, convert for display. Use `zoneinfo` (3.9+). With `pytz`, use `tz.localize()` (never `tzinfo=`) and `tz.normalize()` after `timedelta` math, or the offset/DST stays stale |
| Late-binding closures | `[lambda: i for i in range(3)]` all return 2 → bind early: `lambda i=i: i` |
| Modifying a list while iterating | Skips items → iterate over a copy or build a new list |
| `is` with literals | `x is 1000` → `SyntaxWarning`; compare values with `==` |
| Modern Python by version | 3.10 `match`; 3.11 ~25% faster + `TaskGroup`/`except*`; 3.12 `def f[T]` generics + per-interpreter GIL; 3.13 free-threaded (exp.) + JIT (exp.); 3.14 free-threaded supported, t-strings, deferred annotations |

---

## 13. Backend & SWE Basics

### Testing

| Type | One-liner |
|---|---|
| Unit | Test the smallest unit (function/class) in isolation; mock dependencies (`pytest`, `unittest.mock`) |
| Integration | Test components working together (API + DB, service + queue) |
| Regression | Re-run the suite after changes to make sure old features still work (automated in CI) |
| Black box vs white box | Black box = test **inputs → outputs** without seeing the code (validation); white box = test **internal paths/branches** (verification, coverage) |
| Performance / load | Measure latency/throughput under **expected** load (Locust, k6) |
| Stress | Push **beyond** limits to find the breaking point and how the system fails/recovers |
| E2E / smoke | Full user flow through the real system / quick "does it start" check after deploy |
| pytest essentials | `assert`, fixtures (setup/teardown, DI), `@pytest.mark.parametrize`, `monkeypatch`, coverage via `pytest-cov` |
| My workflow | Write the feature → unit tests (Django `tests.py` / pytest) → CI runs tests on every push → performance and stress tests before production |

### Design Patterns

| Pattern | One-liner |
|---|---|
| Creational / Structural / Behavioral | How objects are **created** / **composed** into bigger structures / how objects **communicate** |
| Factory | A method/class decides **which subclass to instantiate**; the client uses a common interface → add new types without changing client code |
| Singleton | Exactly **one instance** (DB pool, config). In Python: a module-level object, or `__new__` returning a cached instance |
| Borg (Monostate) | **Many instances sharing one state** (`self.__dict__ = shared`), not a true singleton |
| Strategy | Swap algorithms at runtime by passing a function/object (e.g. pick a retriever or LLM provider) |
| Observer | Subscribers get notified on events (signals, pub/sub, webhooks) |
| Adapter | Wrap an incompatible interface to fit the expected one |
| Decorator pattern | Wrap an object to add behavior dynamically (Python's `@decorator` is the function version) |

```python
class Singleton:
    _inst = None
    def __new__(cls):
        if cls._inst is None:
            cls._inst = super().__new__(cls)
        return cls._inst                     # Singleton() is Singleton() → True
```

### APIs, Services & Data

| Concept | One-liner |
|---|---|
| REST | Architectural style: resources as URLs, standard HTTP verbs, **stateless** requests, JSON representations |
| GET | Read; safe + idempotent |
| POST | Create / trigger an action; **not** idempotent (two calls → two resources) |
| PUT | **Replace** the whole resource; idempotent |
| PATCH | **Partial** update (only the sent fields); not guaranteed idempotent |
| DELETE | Remove; idempotent |
| Status codes | 200 OK, 201 Created, 204 No Content, 400 Bad Request, 401 Unauthenticated, 403 Forbidden, 404 Not Found, 409 Conflict, 422 Validation, 429 Rate-limited, 500 Server error, 503 Unavailable |
| Microservices | App split into small, independently deployable services that talk over APIs/queues; ✅ scale/deploy independently ❌ network, observability and data-consistency complexity |
| WebSocket | Persistent full-duplex connection for real-time push (chat, voice); Django Channels / FastAPI WebSockets |
| ORM | Map tables ↔ classes (Django ORM, SQLAlchemy); watch for the **N+1 query** problem → `select_related` (JOIN) / `prefetch_related` (2nd query) |
| SQL must-knows | INNER vs LEFT JOIN, `GROUP BY` + `HAVING`, indexes (faster reads, slower writes), transactions + ACID |
| Docker | Image = immutable template (layers); container = running instance of an image; isolates dependencies |
| AWS Lambda | Serverless functions run on events; pay per invocation; cold starts, 15-min max |
| API Gateway | Managed front door for APIs: routing, auth, throttling, monitoring; often in front of Lambda |

### Git, Big-O, DSA & Process

| Concept | One-liner |
|---|---|
| Merge | Joins branches with a **merge commit**; preserves the real history |
| Rebase | **Replays** your commits on top of another base → linear history, rewrites commit hashes. Never rebase a shared/pushed branch |
| O(1) / O(log n) | Constant (dict lookup) / halves the problem each step (binary search: 1M items ≈ 20 steps) |
| O(n) / O(n log n) / O(n²) | Single loop / good sorts (merge sort, Timsort `sorted()`) / nested loops |
| Quicksort | Pick a pivot, partition smaller/larger, recurse; avg O(n log n), worst O(n²) (bad pivot), in-place |
| Linked list | Nodes with `data` + `next`; O(1) insert/delete at a known node, O(n) access; no pre-sized block like arrays |
| Binary tree / BST | Each node ≤ 2 children; BST: left < node < right → O(log n) search if balanced. Traversals: pre/in/post-order (DFS), level-order (BFS with a queue) |
| Fibonacci | Iterative `a, b = b, a + b` → O(n); naive recursion O(2ⁿ) → memoize |
| Agile | Deliver in short iterations (sprints, 1–4 weeks), get feedback early, adapt to change |
| Scrum | Agile framework: roles (PO, Scrum Master, devs), events (planning, daily stand-up, review, retro), artifacts (backlog, increment) |
| Jira | Tracking backlog, tasks, sprints and agile reports |
| CI/CD (Jenkins, GitHub Actions) | Automatically build + test on every commit (CI) and deploy (CD) → catches breakage from many developers early |

---

## 14. Coding Problems: Patterns & Tricks

### How to Solve Any Problem (say it out loud)

| Step | What to do |
|---|---|
| 1. Clarify | Input type/size, sorted?, duplicates?, negatives/zeros?, empty input?, return value or index?, in-place allowed? |
| 2. Examples | Walk through 1 normal + 1–2 edge cases by hand before coding |
| 3. Brute force | State it with its complexity first ("O(n²) nested loops") → shows you can always deliver something |
| 4. Find the bottleneck | Ask "what am I recomputing?" → repeated lookup → **hash map/set**; repeated sum → **prefix sum**; repeated min/max → **heap/monotonic stack**; sorted → **two pointers/binary search** |
| 5. Pick the pattern | Use the recognition table below; state new time/space before coding |
| 6. Code | Clear names, small helpers, guard clauses for edge cases up front |
| 7. Test | Dry-run your example, then edge cases; fix off-by-one errors |
| 8. Analyze | Final time + space complexity, and possible follow-ups (streaming, memory, parallel) |

### Constraints → Target Complexity

| n up to | Target | Typical approach |
|---|---|---|
| ≤ 10–12 | O(n!) / O(2ⁿ·n) | Backtracking, permutations |
| ≤ 20–25 | O(2ⁿ) | Subsets, bitmask DP |
| ≤ 500 | O(n³) | Triple loop, interval DP |
| ≤ 5 000 | O(n²) | Nested loops, 2-D DP |
| ≤ 10⁵–10⁶ | O(n log n) / O(n) | Sorting, heap, binary search, hash map, two pointers, sliding window |
| ≥ 10⁹ | O(log n) / O(1) | Binary search on answer, math formula |

### Edge-Case Checklist

Empty input · single element · all equal / all duplicates · negatives & zeros · already sorted / reverse sorted · k = 0 or k > n · very large n (recursion depth > 1000!) · case, spaces, punctuation, unicode in strings · cycles / disconnected parts in graphs · `None` children in trees · off-by-one at window/array bounds.

### Pattern Recognition: "If you see X → try Y"

| Problem says... | Pattern | Complexity |
|---|---|---|
| "Seen before?", complement, duplicates, counting, grouping | **Hash set / map / Counter** | O(n) |
| Sorted array, pair/triplet with a sum, palindrome, reverse in place | **Two pointers** (opposite ends) | O(n) |
| Remove/move elements in place (zeros, duplicates) | **Two pointers** (read + write index) | O(n), O(1) space |
| Contiguous subarray/substring: longest/shortest/at most k | **Sliding window** (expand right, shrink left) | O(n) |
| Subarray sum = k (with negatives), range sums | **Prefix sum + hash map** | O(n) |
| Max subarray sum | **Kadane** | O(n) |
| Sorted / rotated array search, first/last position | **Binary search** | O(log n) |
| "Minimum possible max" / "smallest speed/capacity that works" | **Binary search on the answer** (monotonic feasibility check) | O(n log range) |
| Next greater/smaller, daily temperatures, histogram | **Monotonic stack** | O(n) |
| Matching brackets, undo, evaluate expression, nested decode | **Stack** | O(n) |
| Sliding window max/min | **Monotonic deque** | O(n) |
| Top-k, kth largest, k closest, merge k sorted lists | **Heap** (size k) | O(n log k) |
| Running median | **Two heaps** (max-heap low half, min-heap high half) | O(log n) per add |
| Overlapping intervals, meeting rooms, insert interval | **Sort by start** (+ heap of end times) | O(n log n) |
| Linked-list cycle, middle node, find duplicate in 1..n | **Fast & slow pointers** (Floyd) | O(n), O(1) space |
| Values in range 1..n, find missing/duplicates in O(1) space | **Index marking** (negate `a[x-1]`) / cyclic sort | O(n) |
| Tree depth/path/validate/LCA | **DFS recursion** (return info up) | O(n) |
| Level by level, shortest path in an unweighted graph/grid | **BFS** with a queue | O(V + E) |
| Islands, connected components, flood fill | **DFS/BFS on grid** or **Union-Find** | O(R·C) |
| Prerequisites, build order, detect cycle in directed graph | **Topological sort** (Kahn's indegree BFS) | O(V + E) |
| Weighted shortest path (non-negative) | **Dijkstra** (heap) | O(E log V) |
| Dynamic connectivity, redundant edge, grouping accounts | **Union-Find (DSU)** | ~O(1) per op |
| All subsets / permutations / combinations / N-Queens | **Backtracking** (choose → explore → un-choose) | O(2ⁿ) / O(n!) |
| Count ways / min cost / max value, overlapping subproblems | **DP** (memo `@cache` top-down or table bottom-up) | states × transitions |
| Locally best choice is globally best (jump game, intervals by end) | **Greedy** (prove it, or use DP) | O(n) / O(n log n) |
| Prefix search, autocomplete, word dictionary | **Trie** | O(word length) |
| Every number appears twice except one, bit tricks | **XOR / bit manipulation** | O(n), O(1) space |
| Majority element (> n/2) | **Boyer-Moore voting** | O(n), O(1) space |
| LRU cache | **OrderedDict** (or hash map + doubly linked list) | O(1) |

### Python Toolkit for DSA

| Need | Use | Note |
|---|---|---|
| Stack | `list`: `append`, `pop`, peek `st[-1]` | O(1) |
| Queue / BFS | `deque`: `append`, `popleft` | Never `list.pop(0)` (O(n)) |
| Min-heap | `heapq.heappush(h, x)`, `heappop(h)`, peek `h[0]`, `heapify(a)` | Max-heap: push `-x`; tuples `(priority, item)` |
| Top-k | `heapq.nlargest(k, a, key=...)`, `nsmallest` | O(n log k) |
| Hash map | `dict`, `d.get(k, 0)`, `defaultdict(list/int)`, `Counter` | O(1) avg |
| Hash set | `set`, `in` O(1); `&` `\|` `-` `^` | Use instead of `in list` inside loops |
| Ordered / LRU | `OrderedDict.move_to_end(k)`, `popitem(last=False)` | |
| Sorted list ops | `bisect_left(a, x)` (first ≥ x), `bisect_right` (first > x), `insort(a, x)` | insort is O(n) insert |
| Combinatorics | `itertools.combinations(a, k)`, `permutations(a)`, `product(a, repeat=k)` | |
| Running totals | `itertools.accumulate(a)` (prefix sums) | |
| Grouping runs | `itertools.groupby(s)` (consecutive equal items) | Sort first to group all |
| Memoization | `@functools.cache` / `@lru_cache(None)` | Args must be hashable (tuple, not list) |
| Deep recursion | `sys.setrecursionlimit(10**6)` or convert DFS to iterative with a stack | Default limit ~1000 |
| Infinity | `math.inf`, `-math.inf` | Python ints never overflow |
| Graph | `graph = defaultdict(list); graph[u].append(v)` | Adjacency list |
| Grid neighbours | `for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):` + bounds check `0 <= r < R` | |

### Operations: Duplicates, Uniques & Counting

| Task | Python |
|---|---|
| Has any duplicate? | `len(a) != len(set(a))` |
| Remove duplicates, **keep order** | `list(dict.fromkeys(a))` |
| Remove duplicates, order doesn't matter | `list(set(a))` |
| Frequency of each item | `cnt = Counter(a)` → `cnt[x]` (missing key → 0) |
| Items that are duplicated (appear > 1) | `[x for x, c in Counter(a).items() if c > 1]` |
| Non-duplicates (appear exactly once) | `[x for x, c in Counter(a).items() if c == 1]` |
| Duplicates in one pass | `seen, dups = set(), set()` → `for x in a: (dups if x in seen else seen).add(x)` |
| First repeated element | Loop with `seen` set; return `x` when `x in seen` |
| First non-repeating char | `cnt = Counter(s); next((ch for ch in s if cnt[ch] == 1), None)` |
| Most common k | `Counter(a).most_common(k)` → `[(item, count), ...]` |
| Count one value | `a.count(x)` (O(n) each: use Counter for many) |
| Single number (others appear twice) | `functools.reduce(operator.xor, a)` |
| Missing number in 0..n | `n*(n+1)//2 - sum(a)` (or XOR of indices and values) |
| Missing numbers in 1..n | `set(range(1, n+1)) - set(a)` |
| Duplicate in 1..n with O(1) space | Floyd cycle on indices, or index marking (negate `a[abs(x)-1]`) |
| Common elements | `set(a) & set(b)`; **with counts**: `list((Counter(a) & Counter(b)).elements())` |
| In a but not in b | `set(a) - set(b)`; keep order: `sb = set(b); [x for x in a if x not in sb]` |
| In exactly one of a, b | `set(a) ^ set(b)` |
| Union | `set(a) \| set(b)` |
| Anagram check | `Counter(s) == Counter(t)` or `sorted(s) == sorted(t)` |
| Group anagrams | `groups[tuple(sorted(w))].append(w)` (or a 26-count tuple key) |
| Majority element | Boyer-Moore: `if cnt == 0: cand = x; cnt += 1 if x == cand else -1` |
| Remove dupes from a **sorted** list in place | Write pointer: copy `a[i]` when `a[i] != a[w-1]` |

### Operations: Lists, Dicts & Matrices

| Task | Python |
|---|---|
| Reverse | `a[::-1]` (copy), `a.reverse()` (in place), `reversed(a)` (iterator) |
| Rotate right by k | `k %= n; a[-k:] + a[:-k]`, or `deque.rotate(k)`; in place: reverse all, reverse first k, reverse rest |
| Sort | `a.sort()` (in place, **returns None**), `sorted(a)` (new list); both stable |
| Sort by multiple keys | `sorted(a, key=lambda p: (-p.score, p.name))` (score desc, name asc) |
| Max/min + index | `i = max(range(len(a)), key=a.__getitem__)` or `a.index(max(a))` |
| Second largest (distinct) | `sorted(set(a))[-2]` or `heapq.nlargest(2, set(a))[-1]` |
| Is sorted? | `all(x <= y for x, y in zip(a, a[1:]))` |
| Adjacent pairs | `zip(a, a[1:])` or `itertools.pairwise(a)` |
| Prefix sums | `list(accumulate(a))`; range sum `pre[r+1] - pre[l]` with `pre = [0, *accumulate(a)]` |
| Flatten 2-D | `[x for row in m for x in row]` / `list(chain.from_iterable(m))` |
| Chunk into size k | `[a[i:i+k] for i in range(0, len(a), k)]` |
| Index + value | `for i, x in enumerate(a):` |
| Parallel iteration | `for x, y in zip(a, b):` (stops at shortest) |
| Create 2-D grid | `[[0] * C for _ in range(R)]` (**not** `[[0]*C]*R`: rows are the same object) |
| Transpose | `list(zip(*m))` |
| Rotate matrix 90° clockwise | `[list(r) for r in zip(*m[::-1])]` |
| Merge dicts | `d1 \| d2` (3.9+, right wins) or `{**d1, **d2}` |
| Invert dict | `{v: k for k, v in d.items()}` |
| Sort dict by value | `sorted(d.items(), key=lambda kv: kv[1], reverse=True)` |
| Default values | `d.get(k, 0)`, `d.setdefault(k, []).append(v)`, `defaultdict(list)` |
| Group by key | `g = defaultdict(list); for x in a: g[key(x)].append(x)` |

### Operations: Strings

| Task | Python |
|---|---|
| Reverse / palindrome | `s[::-1]`; `s == s[::-1]` |
| Palindrome ignoring case & punctuation | `t = [c.lower() for c in s if c.isalnum()]; t == t[::-1]` |
| Reverse words | `" ".join(s.split()[::-1])` (`split()` with no args also drops extra spaces) |
| Count vowels | `sum(c in "aeiou" for c in s.lower())` |
| Remove duplicate chars, keep order | `"".join(dict.fromkeys(s))` |
| Char ↔ code | `ord("a") == 97`, `chr(97) == "a"`, alphabet index `ord(c) - ord("a")` |
| Char checks | `isdigit()`, `isalpha()`, `isalnum()`, `isspace()`, `isupper()` |
| Case | `lower()`, `upper()`, `title()`, `capitalize()`, `swapcase()` |
| Find | `"x" in s` (bool), `s.find(x)` (−1 if missing), `s.index(x)` (raises), `s.count(x)` |
| Build a string | Collect parts in a list, then `"".join(parts)` (`+=` in a loop can be O(n²)) |
| Run-length compress | `"".join(f"{k}{len(list(g))}" for k, g in groupby(s))` → `"aaabcc"` → `"a3b1c2"` |
| Digits of a number | `sum(map(int, str(n)))`; reverse number `int(str(n)[::-1])` |
| Binary | `bin(n)[2:]`, `int("101", 2)`, `f"{n:08b}"`, set bits `n.bit_count()` (3.10+) |
| Format | `f"{x:.2f}"`, `f"{n:,}"` (thousands), `f"{s:>10}"` (right-align) |
| Strings are immutable | To edit chars: `chars = list(s)` → modify → `"".join(chars)` |

### Operations: Math & Bits

| Task | Python |
|---|---|
| Integer division / modulo | `//` floors toward −∞ (`-7 // 2 == -4`); `int(-7 / 2) == -3`; `divmod(17, 5) == (3, 2)`; `-7 % 3 == 2` |
| GCD / LCM | `math.gcd(a, b)`, `math.lcm(a, b)` |
| Prime check | `n > 1 and all(n % i for i in range(2, math.isqrt(n) + 1))` |
| All primes ≤ n | Sieve of Eratosthenes: mark multiples from `i*i` |
| Fast power mod | `pow(a, b, mod)` |
| Factorial / nCr | `math.factorial(n)`, `math.comb(n, k)`, `math.perm(n, k)` |
| Integer sqrt | `math.isqrt(n)` (exact, no float error) |
| Even / odd | `n % 2` or `n & 1` |
| Power of two | `n > 0 and n & (n - 1) == 0` |
| Clear lowest set bit | `n & (n - 1)`; lowest set bit `n & -n` |
| Swap | `a, b = b, a` |
| Fibonacci O(n) | `a, b = 0, 1` → loop `a, b = b, a + b` |

### Pattern Templates

```python
# Hash map: Two Sum (complement lookup) — O(n)
def two_sum(nums, target):
    seen = {}
    for i, x in enumerate(nums):
        if target - x in seen: return [seen[target - x], i]
        seen[x] = i

# Two pointers on a sorted array — O(n)
def pair_sum_sorted(a, target):
    l, r = 0, len(a) - 1
    while l < r:
        s = a[l] + a[r]
        if s == target: return l, r
        if s < target: l += 1
        else: r -= 1

# Read/write pointers: move zeroes in place — O(n), O(1) space
def move_zeroes(a):
    w = 0
    for x in a:
        if x != 0: a[w] = x; w += 1
    a[w:] = [0] * (len(a) - w)

# Sliding window (variable): longest substring without repeating chars — O(n)
def longest_unique(s):
    last, left, best = {}, 0, 0
    for right, ch in enumerate(s):
        if last.get(ch, -1) >= left: left = last[ch] + 1   # shrink past the repeat
        last[ch] = right
        best = max(best, right - left + 1)
    return best

# Sliding window (fixed size k): max sum — O(n)
def max_sum_k(a, k):
    win = best = sum(a[:k])
    for i in range(k, len(a)):
        win += a[i] - a[i - k]          # add new, drop old
        best = max(best, win)
    return best

# Prefix sum + hash map: count subarrays summing to k (works with negatives) — O(n)
def subarray_sum_k(nums, k):
    count, pre, seen = 0, 0, Counter({0: 1})
    for x in nums:
        pre += x
        count += seen[pre - k]          # earlier prefix p with pre - p == k
        seen[pre] += 1
    return count

# Kadane: max subarray sum — O(n)
def kadane(a):
    cur = best = a[0]
    for x in a[1:]:
        cur = max(x, cur + x)           # extend or restart
        best = max(best, cur)
    return best
```

```python
# Binary search (exact) — O(log n)
def binary_search(a, target):
    lo, hi = 0, len(a) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if a[mid] == target: return mid
        if a[mid] < target: lo = mid + 1
        else: hi = mid - 1
    return -1

# Binary search on the answer: smallest speed that finishes in h hours
def min_eating_speed(piles, h):
    lo, hi = 1, max(piles)
    while lo < hi:                      # find first value where ok(mid) is True
        mid = (lo + hi) // 2
        if sum(math.ceil(p / mid) for p in piles) <= h: hi = mid
        else: lo = mid + 1
    return lo

# Stack: valid parentheses — O(n)
def is_valid(s):
    pairs, stack = {")": "(", "]": "[", "}": "{"}, []
    for ch in s:
        if ch in pairs:
            if not stack or stack.pop() != pairs[ch]: return False
        else: stack.append(ch)
    return not stack

# Monotonic stack: next greater element — O(n)
def next_greater(a):
    res, stack = [-1] * len(a), []     # stack holds indices still waiting
    for i, x in enumerate(a):
        while stack and a[stack[-1]] < x:
            res[stack.pop()] = x
        stack.append(i)
    return res

# Heap of size k: kth largest — O(n log k)
def kth_largest(a, k):
    h = []
    for x in a:
        heapq.heappush(h, x)
        if len(h) > k: heapq.heappop(h)  # drop the smallest
    return h[0]

# Intervals: merge overlapping — O(n log n)
def merge_intervals(iv):
    iv.sort(key=lambda x: x[0]); out = []
    for s, e in iv:
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
```

```python
# Linked list: reverse — O(n)
def reverse_list(head):
    prev, cur = None, head
    while cur:
        cur.next, prev, cur = prev, cur, cur.next
    return prev

# Fast & slow pointers: cycle detection (use the same loop for the middle node: return slow)
def has_cycle(head):
    slow = fast = head
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
        if slow is fast: return True
    return False

# Merge two sorted lists with a dummy head
def merge_two(l1, l2):
    dummy = tail = ListNode(0)
    while l1 and l2:
        if l1.val <= l2.val: tail.next, l1 = l1, l1.next
        else: tail.next, l2 = l2, l2.next
        tail = tail.next
    tail.next = l1 or l2
    return dummy.next

# Tree DFS: depth / validate BST / LCA
def max_depth(root):
    return 0 if not root else 1 + max(max_depth(root.left), max_depth(root.right))

def is_bst(node, lo=-math.inf, hi=math.inf):
    if not node: return True
    return lo < node.val < hi and is_bst(node.left, lo, node.val) and is_bst(node.right, node.val, hi)

def lca(root, p, q):
    if not root or root.val in (p, q): return root
    left, right = lca(root.left, p, q), lca(root.right, p, q)
    return root if left and right else left or right

# Tree BFS: level order
def level_order(root):
    res, q = [], deque([root] if root else [])
    while q:
        level = []
        for _ in range(len(q)):          # exactly one level per outer loop
            node = q.popleft(); level.append(node.val)
            if node.left: q.append(node.left)
            if node.right: q.append(node.right)
        res.append(level)
    return res
# Traversal orders: preorder = node, L, R · inorder = L, node, R (sorted for a BST) · postorder = L, R, node
```

```python
# Grid BFS: number of islands — O(R·C)
def num_islands(grid):
    R, C, seen, count = len(grid), len(grid[0]), set(), 0
    for r in range(R):
        for c in range(C):
            if grid[r][c] == "1" and (r, c) not in seen:
                count += 1
                q = deque([(r, c)]); seen.add((r, c))
                while q:
                    i, j = q.popleft()
                    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ni, nj = i + di, j + dj
                        if 0 <= ni < R and 0 <= nj < C and grid[ni][nj] == "1" and (ni, nj) not in seen:
                            seen.add((ni, nj)); q.append((ni, nj))
    return count

# Topological sort (Kahn): returns [] if there is a cycle — O(V + E)
def topo_sort(n, edges):
    graph, indeg = defaultdict(list), [0] * n
    for u, v in edges: graph[u].append(v); indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0); order = []
    while q:
        u = q.popleft(); order.append(u)
        for v in graph[u]:
            indeg[v] -= 1
            if indeg[v] == 0: q.append(v)
    return order if len(order) == n else []

# Dijkstra: graph[u] = [(v, weight)] — O(E log V)
def dijkstra(graph, src):
    dist, pq = {src: 0}, [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]: continue         # stale entry
        for v, w in graph[u]:
            if d + w < dist.get(v, math.inf):
                dist[v] = d + w; heapq.heappush(pq, (d + w, v))
    return dist

# Union-Find with path compression
class DSU:
    def __init__(self, n): self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):               # False → already connected (cycle)
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return False
        self.p[ra] = rb; return True

# Trie
class Trie:
    def __init__(self): self.root = {}
    def insert(self, word):
        node = self.root
        for ch in word: node = node.setdefault(ch, {})
        node["$"] = True                 # end-of-word marker
```

```python
# Backtracking: subsets (choose → explore → un-choose) — O(2ⁿ)
def subsets(nums):
    res = []
    def bt(i, path):
        if i == len(nums): res.append(path[:]); return   # copy!
        path.append(nums[i]); bt(i + 1, path)            # take
        path.pop(); bt(i + 1, path)                      # skip
    bt(0, [])
    return res

# Permutations — O(n·n!)
def permute(nums):
    res = []
    def bt(path, used):
        if len(path) == len(nums): res.append(path[:]); return
        for i, x in enumerate(nums):
            if used[i]: continue
            used[i] = True; path.append(x)
            bt(path, used)
            path.pop(); used[i] = False
    bt([], [False] * len(nums))
    return res

# DP top-down: memoize the recursion
@cache
def fib(n): return n if n < 2 else fib(n - 1) + fib(n - 2)

# DP bottom-up 1-D: coin change (min coins) — O(amount · coins)
def coin_change(coins, amount):
    dp = [0] + [math.inf] * amount
    for x in range(1, amount + 1):
        for c in coins:
            if c <= x: dp[x] = min(dp[x], dp[x - c] + 1)
    return dp[amount] if dp[amount] != math.inf else -1

# DP 2-D: longest common subsequence — O(n·m)
def lcs(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i-1][j-1] + 1 if a[i-1] == b[j-1] else max(dp[i-1][j], dp[i][j-1])
    return dp[-1][-1]

# LIS in O(n log n): tails[i] = smallest tail of an increasing subsequence of length i+1
def lis(nums):
    tails = []
    for x in nums:
        i = bisect_left(tails, x)
        if i == len(tails): tails.append(x)
        else: tails[i] = x
    return len(tails)
```

**DP recipe:** 1) define the state (`dp[i]` = answer for the first i items) → 2) recurrence (choices at step i) → 3) base cases → 4) iteration order → 5) answer location → 6) compress space if only the last row is used.

### Classic Problems → Key Trick

| Problem | Key trick | Time |
|---|---|---|
| Two Sum | Hash map of value → index; look up `target - x` | O(n) |
| Contains Duplicate | `len(set(a)) != len(a)` | O(n) |
| Valid Anagram / Group Anagrams | `Counter` equality / key `tuple(sorted(w))` | O(n) / O(n·k log k) |
| Best Time to Buy & Sell Stock | Track the min price so far; best = `max(p - lo)` | O(n) |
| Maximum Subarray | Kadane: `cur = max(x, cur + x)` | O(n) |
| Product of Array Except Self | Prefix products left pass × suffix products right pass, no division | O(n) |
| 3Sum | Sort + fix i + two pointers; skip equal neighbours to avoid duplicate triplets | O(n²) |
| Container With Most Water | Two pointers; move the shorter side | O(n) |
| Trapping Rain Water | Two pointers with `left_max`/`right_max`; water = max − height | O(n) |
| Longest Consecutive Sequence | Set; only start counting at `x` where `x - 1` is not in the set | O(n) |
| Longest Substring Without Repeats | Sliding window + last-seen index | O(n) |
| Minimum Window Substring | Window + `need` Counter + `missing` count; shrink when valid | O(n) |
| Subarray Sum Equals K | Prefix sum + Counter of seen prefixes | O(n) |
| Find Duplicate Number (1..n) | Floyd's cycle on `i → nums[i]`, O(1) space | O(n) |
| Find All Duplicates / Missing (1..n) | Index marking: negate `a[abs(x) - 1]` | O(n) |
| Missing Number | `n(n+1)/2 − sum` or XOR | O(n) |
| Single Number | XOR everything | O(n) |
| Majority Element | Boyer-Moore voting | O(n) |
| Rotate Array | Reverse all, reverse first k, reverse rest | O(n), O(1) space |
| Valid Parentheses | Stack + closing → opening map | O(n) |
| Daily Temperatures / Next Greater | Monotonic decreasing stack of indices | O(n) |
| Sliding Window Maximum | Monotonic deque of indices | O(n) |
| Kth Largest / Top K Frequent | Min-heap of size k / `Counter.most_common(k)` or bucket sort | O(n log k) |
| Merge K Sorted Lists | Heap of `(val, i, node)` | O(N log k) |
| Find Median from Data Stream | Two heaps, balance sizes | O(log n) |
| Merge Intervals / Meeting Rooms II | Sort by start / min-heap of end times | O(n log n) |
| Search in Rotated Sorted Array | Binary search; one half is always sorted → check if target is in it | O(log n) |
| Koko Eating Bananas / Ship Capacity | Binary search on the answer | O(n log max) |
| Reverse Linked List | `prev, cur` pointers | O(n) |
| Linked List Cycle / Middle | Fast & slow pointers | O(n) |
| Merge Two Sorted Lists | Dummy head + tail pointer | O(n + m) |
| Remove Nth From End | Move fast n steps ahead, then both together | O(n) |
| Max Depth / Invert / Same Tree | Simple recursion on left & right | O(n) |
| Validate BST | Pass `(lo, hi)` bounds down (not just parent vs child) | O(n) |
| Lowest Common Ancestor | Return node if it matches; if both sides return non-null → current node | O(n) |
| Level Order / Right Side View | BFS, process `len(q)` nodes per level | O(n) |
| Number of Islands | DFS/BFS flood fill marking visited | O(R·C) |
| Course Schedule | Topological sort; cycle if not all nodes processed | O(V + E) |
| Network Delay Time | Dijkstra | O(E log V) |
| Redundant Connection / # Provinces | Union-Find | ~O(n) |
| Climbing Stairs / House Robber | 1-D DP, only the last two values needed | O(n), O(1) space |
| Coin Change | Unbounded knapsack DP | O(amount·coins) |
| Longest Increasing Subsequence | Patience sorting with `bisect` | O(n log n) |
| LCS / Edit Distance | 2-D DP over prefixes | O(n·m) |
| Word Break | `dp[i]` = some `dp[j]` true and `s[j:i]` in the word set | O(n²) |
| Longest Palindromic Substring | Expand around each center (odd + even) | O(n²) |
| Subsets / Permutations / Combination Sum | Backtracking; sort + skip equal neighbours for unique results | exponential |
| LRU Cache | `OrderedDict` + `move_to_end` + `popitem(last=False)` | O(1) |
| Implement Trie | Nested dicts + end marker | O(len) |

### Python Pitfalls in Coding Rounds

| Pitfall | Fix |
|---|---|
| `[[0]*C]*R` | All rows are the same list → `[[0]*C for _ in range(R)]` |
| `list.pop(0)` / `insert(0, x)` in a loop | O(n) each → `deque.popleft()` / `appendleft()` |
| `x in list` inside a loop | O(n) → convert to a `set` first |
| `s += ch` in a loop | Collect in a list, `"".join(...)` once |
| `a = a.sort()` | `sort()` returns `None` → `a.sort()` or `a = sorted(a)` |
| Appending `path` in backtracking | Appends a reference that later changes → append `path[:]` |
| Mutating a list while iterating | Iterate over a copy or build a new list |
| Recursion > ~1000 deep | `sys.setrecursionlimit` or rewrite iteratively |
| `@cache` with list args | Lists are unhashable → pass tuples |
| `mid = (lo + hi) // 2` with `lo = mid` | Infinite loop when `hi = lo + 1` → use `lo = mid + 1` or `mid = (lo + hi + 1) // 2` |
| Negative `//` and `%` | Floor toward −∞; use `int(a / b)` for truncation toward 0 |
| Comparing floats | `math.isclose(a, b)` instead of `==` |
| Shadowing built-ins | Don't name variables `list`, `dict`, `sum`, `max`, `id`, `input` |

---

## 15. Python & Coding Refreshers

```python
# Async rate-limited LLM fan-out with timeout & error capture
import asyncio

sem = asyncio.Semaphore(10)
async def safe_call(q: str, timeout: float = 15.0):
    async with sem:
        return await asyncio.wait_for(call_llm(q), timeout=timeout)

results = await asyncio.gather(*(safe_call(q) for q in queries), return_exceptions=True)

# Numerically stable Scaled Dot-Product Attention (with causal mask)
import numpy as np
def causal_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    T, d_k = Q.shape
    scores = (Q @ K.T) / np.sqrt(d_k)
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.where(mask, -np.inf, scores)
    w = np.exp(scores - scores.max(axis=-1, keepdims=True))
    w /= w.sum(axis=-1, keepdims=True)
    return w @ V

# LoRA forward pass: h = Wx + (alpha / r) * B(Ax)
def lora_linear(x: np.ndarray, W: np.ndarray, A: np.ndarray, B: np.ndarray, alpha: float) -> np.ndarray:
    r = A.shape[0]
    return x @ W.T + (alpha / r) * ((x @ A.T) @ B.T)
```

**Also practice:** Softmax + cross-entropy gradient, BPE / chunker with overlap, `OrderedDict` LRU cache + TTL, token-bucket rate limiter, FastAPI `StreamingResponse` (SSE), and core DSA (hash maps, heaps/top-k, sliding window, topological sort / cycle detection for agent graphs).

---

## 16. Questions to Ask the Interviewer

1. How do you gate prompt, retrieval, or model updates today — offline golden sets, trajectory evals, or shadow traffic?
2. Where do you draw the line between API frontier models and self-hosted / fine-tuned open models?
3. What's the biggest production bottleneck right now: retrieval precision, agent reliability, latency, or GPU cost?
4. How are human-in-the-loop reviews and user feedback wired back into evals or post-training data?
5. What would a strong 90-day impact look like in this role?

---

## 17. Final-Week Plan

| Day | Focus |
|---|---|
| 1 | ML fundamentals, metrics & classic algorithms (§1) |
| 2 | Modern Transformers, BERT/encoder internals, RoPE/GQA/MLA, attention & LoRA in NumPy (§2, §15) |
| 3 | Post-training deep dive: SFT masking, LoRA/QLoRA math, DPO vs GRPO, forgetting (§3) |
| 4 | RAG architecture, bi- vs cross-encoder vs ColBERT, ACLs, hybrid RRF, LLM-as-judge biases (§4) |
| 5 | LangGraph internals, multi-agent failure modes, MCP, sandboxing & agent evals (§5) |
| 6 | Inference roofline/KV/goodput math, VLM invoices & Voice barge-in + 2 mock designs (§6, §7, §8) |
| 7 | STAR stories with hard numbers + 60s pitch out loud (§0, §10, §11) + Python/backend rapid pass (§12, §13) + 5 pattern problems (§14) |

**Good luck, Joseph! 🚀**
   
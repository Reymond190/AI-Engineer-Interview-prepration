# LLM internals course (runnable)

Understand every part of an LLM by building one: text → tokens → vectors →
attention blocks → logits → sampled text. The course starts from a toy GPT
you can watch train in the browser and ends by loading **real Qwen3-0.6B
weights into our own from-scratch code** and matching Hugging Face's logits.
If the logits match, every part is understood correctly.

Same style as `ml_course/` and `inference_course/`: each script opens with an
**"Interview topics"** docstring and prints `[tag] key=value` lines, and
`run_all.py` checks effects, not exact numbers. `INTERVIEW_GUIDE.md` will hold
the short answers, using numbers measured here.

How it fits with the other courses: `ml_course/15` covers attention basics, and
`inference_course/` covers serving speed (KV cache sizing, quantization,
kernels). This course covers **what the model computes and why it is built
that way**.

## Step 0: run the visual walkthrough (`how-llms-work`)

[w3cj/how-llms-work](https://github.com/w3cj/how-llms-work) is a Hono + Vite   
app with five demos. Each demo streams its training live over SSE. Everything  
is hand-written TypeScript with no ML libraries, so every op is readable.

It is cloned into `llm_internals_course/how-llms-work/`, which is gitignored and
has its own git repo (`git pull` there to update). It runs on **Windows**
with a portable Node 24 LTS in `%LOCALAPPDATA%\Programs\node`; the PowerShell
commands below put that folder on PATH for the current session only.

```powershell
$env:Path = "$env:LOCALAPPDATA\Programs\node;$env:Path"
cd llm_internals_course\how-llms-work
pnpm install          # first time only (esbuild build already approved in pnpm-workspace.yaml)
pnpm dev              # http://localhost:5173
```

From scratch on a new machine: `git clone --depth 1 https://github.com/w3cj/how-llms-work.git llm_internals_course/how-llms-work`,
then `pnpm install`, then `pnpm approve-builds esbuild`.

| Demo | What it is | Read | Course lessons that go deeper |
|---|---|---|---|
| 1 Simple Chat | ELIZA if-statements streamed word by word over SSE: the same transport as ChatGPT, with no model | `src/routes/simple-chat.ts` | 09 (generation loop) |
| 2 XOR Neural Net | A perceptron fails on XOR; an MLP with backprop succeeds | `src/routes/neural-net/train.ts` | `ml_course/08` |
| 3 Basic Tokenizer | BPE from scratch, with merges animated | `src/server/lib/bpe.ts` | 01 |
| 4 Train Embeddings | word2vec skip-gram with negative sampling | `src/routes/train-embed/train.ts` | 02 |
| 5 Train Transformer | Decoder-only GPT with hand-written forward and backward passes, Adam, and worker-thread data parallelism | `src/routes/train-transformer/transformer.ts` (905 lines, worth reading fully) | 03–08 |

**Measured here (demo 5, defaults):** 2 layers, d=32, 2 heads, ff=128,
vocab 392 (BPE over a corpus of 34 stories), **51,976 params**, 3,179
sequences of 16 tokens. One "epoch" in the app is one **full-batch** Adam step
(lr 1e-3). Loss went 6.05 (≈ ln 392 = 5.97, the uniform-guess loss) → 3.73 →
2.30 → **1.38** at epochs 0/100/200/300, in about 3 min on CPU. The samples went
from random words to "once upon a long journey to his door. they found the
princess…". The run writes cached weights to `.data/`, so a second run with the
same config returns instantly.

What the toy GPT does **not** have (and this course adds): RoPE (it uses
learned absolute positions), RMSNorm (it uses LayerNorm), SwiGLU (it uses
ReLU), GQA, QK-norm, tied embeddings, byte-level BPE, a chat template, a KV
cache, and mini-batches.

## Roadmap

Python lessons run in WSL, conda env `ft` (torch). Small models, so vLLM can
stay up, except for lesson 08 (GPU training) and lesson 12 (loads 0.6B).

| Part | # | Script | Core idea | Status |
|---|---|---|---|---|
| 0 Walkthrough | 00 | how-llms-work app | Run all 5 demos; read `transformer.ts` forward/backward | **done** |
| 1 Text → vectors | 01 | `01_tokenizer_bpe.py` | Byte-level BPE from scratch vs Qwen's tokenizer; tokens per word across languages, numbers, code; why vocab size is a tradeoff | planned |
| | 02 | `02_embeddings_lm_head.py` | Lookup = one-hot matmul; tied embeddings; logits → softmax → CE; init loss = ln V | planned |
| 2 The block | 03 | `03_attention.py` | Causal SDPA from scratch, √d, heads, attention-pattern printouts, parity with `F.scaled_dot_product_attention` | planned |
| | 04 | `04_positions_rope.py` | No positions → permutation invariance; learned vs sinusoidal vs RoPE; relative-distance property; extrapolation past train length | planned |
| | 05 | `05_norms_residual_stream.py` | LayerNorm vs RMSNorm, pre- vs post-norm at depth, the residual stream as a shared bus | planned |
| | 06 | `06_ffn_swiglu.py` | ReLU/GELU vs SwiGLU at equal params; where the parameters actually go (attn vs FFN vs embeddings) | planned |
| | 07 | `07_gqa_qknorm.py` | MHA → GQA → MQA (quality vs KV bytes), QK-norm and attention-logit growth | planned |
| 3 Mini LLM | 08 | `08_train_mini_llm.py` | A modern-architecture ~10M-param model trained on TinyStories on the GPU; loss vs steps/params; samples by checkpoint | planned |
| | 09 | `09_generation_sampling.py` | The generation loop; greedy / temperature / top-k / top-p / min-p; repetition; stop tokens | planned |
| | 10 | `10_kv_cache.py` | Cached vs uncached generation (identical tokens, speedup); prefill vs decode (sizing → `inference_course/01`) | planned |
| 4 Real model | 11 | `11_chat_template.py` | What the model actually sees: special tokens, roles, `<think>`, tool calls rendered as text | planned |
| | 12 | `12_qwen3_from_scratch.py` | Load Qwen3-0.6B safetensors into our own module; logits match HF within tolerance; same greedy continuation | planned |
| | 13 | `13_interpretability.py` | Logit lens per layer, induction heads, attention sinks on the real model | planned |
| | 14 | `14_moe_routing.py` | Top-k router, load-balancing loss, expert usage collapse | planned |
| | 15 | `15_training_pipeline.py` | Pretrain → SFT → preference tuning: what changes in the weights and the loss (links to `finetune_course/`) | planned |
| 5 Encoders | 16 | `16_bert_encoder.py` | BERT from scratch (token+pos+segment emb, post-LN, [CLS] pooler, MLM 80/10/10); parity with HF `BertModel`; bidirectional vs causal mask on masked palindromes | **done** |
| | 17 | `17_bi_vs_cross_encoder.py` | Real MiniLM bi-encoder vs cross-encoder: input format, recall@1/MRR with hard negatives, direction pairs, cost vs corpus size, retrieve→rerank | **done** |

### Encoders (16–17): how to run and what was measured

```bash
python llm_internals_course/16_bert_encoder.py [--quick]          # WSL, env ft; ~30 s, no download
python llm_internals_course/17_bi_vs_cross_encoder.py [--quick]   # downloads 2 x ~90 MB MiniLM models once
python llm_internals_course/run_all.py 16 17                      # 9 effect checks
```

- **16:** our BERT matches a random-init HF `BertModel` (2 layers, d=64) to 7e-7
on token states and 9e-8 on the pooled [CLS], with identical param counts.
bert-base shape = 109.5M params, 22% of them embeddings. MLM on palindromes
(12 letters, 20-symbol alphabet, 600 steps): bidirectional 1.00 / 1.00
accuracy on the left/right half; the same model with a causal mask 0.047 /
1.00, which is chance (0.05) on the half that needs right context.
- **17** (all-MiniLM-L6-v2 vs ms-marco-MiniLM-L-6-v2, 20 queries, 24 docs with
hard negatives): recall@1 bi 0.85, cross 0.95, bi top-5 → cross rerank 0.95
(same as full cross, with 5 cross passes instead of 24). Direction/role twins
("Paris to London" vs "London to Paris", "acquired by" vs "acquired"): bi
3/6 (cosines within 0.05), cross 5/6 (it still misses one Paris/London
direction). Cost per query on the RTX 5080: bi ~8 ms flat across 100 → 5,000
docs (docs pre-encoded); cross 35 → 183 → 884 ms, linear in N. GPU timings
are noisy run to run; the trend is stable.

Suggested order is numeric; 12 is the capstone (everything from 01–07 has to
be right for the logits to match).

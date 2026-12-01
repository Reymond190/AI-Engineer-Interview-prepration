"""
17 - Bi-encoder vs cross-encoder (retrieval and reranking)
===========================================================

Interview topics
----------------
- Both are BERT-style encoders (lesson 16); they differ in WHEN the query and
  the document meet.
  * Bi-encoder (dual encoder, "embedding model"): encode query and document
    SEPARATELY into one vector each (mean-pool or [CLS]), score = cosine / dot.
    Document vectors are computed once, offline, and stored in a vector index
    (FAISS / HNSW / pgvector); a query costs 1 encoder pass + a nearest-
    neighbour search, even over millions of docs. Examples: all-MiniLM, E5,
    BGE, GTE, OpenAI/Cohere embeddings.
  * Cross-encoder: feed the PAIR `[CLS] query [SEP] doc [SEP]` (segment ids
    0/1) through one encoder, every query token attends to every doc token in
    every layer, and a head on [CLS] outputs one relevance score. More
    accurate (full token-level interaction), but nothing can be precomputed:
    N candidates = N forward passes per query. Examples: ms-marco-MiniLM
    cross-encoders, bge-reranker, Cohere Rerank.
- The bottleneck of a bi-encoder: the doc is squeezed into one vector BEFORE
  it knows the question. Fine-grained distinctions (direction "A to B" vs
  "B to A", negation, numbers, which entity does what) are easy to lose.
- Standard pipeline = retrieve-then-rerank: bi-encoder (and/or BM25) gets the
  top-k (~50-200) cheaply, a cross-encoder reorders only those k. You pay k
  cross passes instead of N and get most of the cross-encoder's quality.
- Training: bi-encoders with contrastive loss (InfoNCE / MultipleNegatives-
  RankingLoss, in-batch negatives + mined hard negatives); cross-encoders as
  a pointwise classifier (BCE on relevant/not) or listwise; cross-encoders are
  often used to distil labels into bi-encoders.
- In between: late interaction (ColBERT): keep one vector PER TOKEN, score =
  sum over query tokens of max similarity to doc tokens (MaxSim). Docs still
  precomputable, much richer than one vector, but the index is ~100x bigger.
- Asymmetric vs symmetric: bi-encoder cosine is symmetric (s(q,d) = s(d,q));
  a cross-encoder is not, since the segments are different roles.

Sections
--------
1. What each model sees: shapes and the pair input of a cross-encoder.
2. Quality on a small corpus with hard negatives: recall@1 and MRR for
   bi-encoder, cross-encoder, and bi-retrieve-then-cross-rerank.
3. Direction-sensitive pairs ("X to Y" vs "Y to X"): which model tells them apart.
4. Cost: ms per query vs corpus size (bi: docs pre-encoded; cross: N passes).

Models (downloaded on first run, ~90 MB each; plain transformers, our own
mean pooling, no sentence-transformers needed):
  bi:    sentence-transformers/all-MiniLM-L6-v2      (6 layers, d=384)
  cross: cross-encoder/ms-marco-MiniLM-L-6-v2        (same backbone size)

Run:  python llm_internals_course/17_bi_vs_cross_encoder.py [--quick]
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from common import device, kv, parse_args, section, table

BI = "sentence-transformers/all-MiniLM-L6-v2"
CROSS = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Small corpus with deliberate hard negatives (same words, different meaning).
DOCS = [
    "Direct flights from Paris to London depart every hour from Charles de Gaulle.",          # 0
    "Direct flights from London to Paris depart every hour from Heathrow.",                   # 1
    "Aspirin can increase the risk of stomach bleeding when taken with alcohol.",             # 2
    "Aspirin is commonly used to reduce fever and relieve mild pain.",                        # 3
    "Python lists are mutable, so you can append and remove elements in place.",              # 4
    "Python tuples are immutable: once created, their elements cannot be changed.",           # 5
    "The Eiffel Tower was completed in 1889 for the World's Fair in Paris.",                  # 6
    "The Statue of Liberty was dedicated in 1886 in New York Harbor.",                        # 7
    "To reset your password, click 'Forgot password' on the login page.",                    # 8
    "To change your username, open account settings and edit your profile.",                 # 9
    "Dogs need regular exercise; most breeds should be walked at least twice a day.",         # 10
    "Cats are crepuscular and are most active at dawn and dusk.",                             # 11
    "The mitochondria produce ATP, the main energy currency of the cell.",                    # 12
    "Ribosomes translate messenger RNA into proteins.",                                       # 13
    "Our store does not accept returns on sale items.",                                       # 14
    "Our store accepts returns on all items within 30 days with a receipt.",                  # 15
    "Ice melts at 0 degrees Celsius at standard atmospheric pressure.",                       # 16
    "Water boils at 100 degrees Celsius at sea level.",                                       # 17
    "The GPU has 16 GB of VRAM, enough to serve a 9B model quantised to 4 bits.",             # 18
    "KV cache memory grows linearly with the sequence length and the batch size.",            # 19
    "The company was acquired by Microsoft in 2016 for 26 billion dollars.",                  # 20
    "The company acquired a small startup in 2016 for 26 million dollars.",                   # 21
    "Vaccines train the immune system to recognise a pathogen without causing disease.",      # 22
    "Antibiotics kill bacteria but have no effect on viruses.",                               # 23
]

QUERIES = [  # (query, index of the relevant doc)
    ("flights from Paris to London", 0),
    ("flights from London to Paris", 1),
    ("is it safe to drink alcohol while taking aspirin", 2),
    ("what is aspirin used for", 3),
    ("can I modify a tuple in python", 5),
    ("how to add an item to a python list", 4),
    ("when was the Eiffel Tower built", 6),
    ("I forgot my password", 8),
    ("how often should I walk my dog", 10),
    ("when are cats most active", 11),
    ("which organelle makes proteins", 13),
    ("what produces energy in a cell", 12),
    ("can I return something I bought on sale", 14),
    ("what is the return window for regular purchases", 15),
    ("at what temperature does water boil", 17),
    ("at what temperature does ice melt", 16),
    ("why does the KV cache use so much memory", 19),
    ("who bought the company", 20),
    ("do antibiotics work against the flu virus", 23),
    ("how do vaccines work", 22),
]

# Direction / role pairs: (query, right doc, swapped twin)
DIRECTIONAL = [
    ("flights from Paris to London", 0, 1),
    ("flights from London to Paris", 1, 0),
    ("who bought the company", 20, 21),
    ("what did the company buy", 21, 20),
    ("can I return items bought on sale", 14, 15),
    ("which items can I return within 30 days", 15, 14),
]


class BiEncoder:
    def __init__(self, dev: str) -> None:
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(BI)
        self.model = AutoModel.from_pretrained(BI).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def encode(self, texts: list[str], batch: int = 64) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok(texts[i:i + batch], padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.dev)
            h = self.model(**enc).last_hidden_state                     # (b, n, 384)
            m = enc["attention_mask"].unsqueeze(-1).float()
            out.append(F.normalize((h * m).sum(1) / m.sum(1), dim=-1))   # MEAN pooling over real tokens, unit norm
        return torch.cat(out)


class CrossEncoder:
    def __init__(self, dev: str) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(CROSS)
        self.model = AutoModelForSequenceClassification.from_pretrained(CROSS).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def score(self, query: str, docs: list[str], batch: int = 64) -> torch.Tensor:
        out = []
        for i in range(0, len(docs), batch):
            chunk = docs[i:i + batch]
            enc = self.tok([query] * len(chunk), chunk, padding=True, truncation=True, max_length=256,
                           return_tensors="pt").to(self.dev)
            out.append(self.model(**enc).logits.squeeze(-1))             # one relevance logit per pair
        return torch.cat(out)


def sync(dev: str) -> None:
    if dev == "cuda":
        torch.cuda.synchronize()


def what_each_sees(bi: BiEncoder, cross: CrossEncoder) -> None:
    section("1. What each model sees")
    q, d = QUERIES[0][0], DOCS[0]
    eq, ed = bi.tok(q), bi.tok(d)
    print(f"  bi-encoder, query alone : {bi.tok.convert_ids_to_tokens(eq['input_ids'])}")
    print(f"  bi-encoder, doc alone   : {len(ed['input_ids'])} tokens -> mean-pooled to ONE 384-d vector")
    pair = cross.tok(q, d)
    toks = cross.tok.convert_ids_to_tokens(pair["input_ids"])
    print(f"  cross-encoder, the pair : {toks[:12]} ...")
    print(f"  token_type_ids          : {pair['token_type_ids'][:12]} ... (0 = query segment, 1 = doc segment)")
    print("  -> in the cross-encoder, every query token attends to every doc token in all 6 layers.")
    kv("inputs", bi_query_tokens=len(eq["input_ids"]), bi_doc_tokens=len(ed["input_ids"]),
       cross_pair_tokens=len(pair["input_ids"]), cross_segments=len(set(pair["token_type_ids"])))


def rank_metrics(ranks: list[int]) -> tuple[float, float]:
    """ranks are 0-based positions of the relevant doc."""
    return sum(r == 0 for r in ranks) / len(ranks), sum(1 / (r + 1) for r in ranks) / len(ranks)


def quality(bi: BiEncoder, cross: CrossEncoder, k: int = 5) -> None:
    section("2. Quality: recall@1 and MRR on 20 queries over 24 docs (with hard negatives)")
    D = bi.encode(DOCS)                                     # offline: once per corpus
    ranks = {"bi": [], "cross": [], "bi+rerank": []}
    misses = []
    for q, gold in QUERIES:
        s_bi = (bi.encode([q]) @ D.T).squeeze(0)
        order_bi = s_bi.argsort(descending=True).tolist()
        ranks["bi"].append(order_bi.index(gold))

        order_cross = cross.score(q, DOCS).argsort(descending=True).tolist()
        ranks["cross"].append(order_cross.index(gold))

        top = order_bi[:k]                                  # retrieve k cheaply, rerank only those
        rr = [top[i] for i in cross.score(q, [DOCS[j] for j in top]).argsort(descending=True).tolist()]
        rr += [j for j in order_bi if j not in rr]
        ranks["bi+rerank"].append(rr.index(gold))
        if order_bi[0] != gold:
            misses.append((q, DOCS[order_bi[0]][:60], ranks["cross"][-1] == 0))
    rows = []
    for name, r in ranks.items():
        r1, mrr = rank_metrics(r)
        rows.append({"method": name, "recall@1": r1, "MRR": mrr, "cross_passes_per_query": {"bi": 0, "cross": len(DOCS), "bi+rerank": k}[name]})
        kv(f"quality-{name.replace('+', '-')}", r1=r1, mrr=mrr)
    table(rows)
    print("  bi-encoder top-1 misses (query -> what it picked; does the cross-encoder get it right?):")
    for q, picked, fixed in misses:
        print(f"    {q!r:52} -> {picked!r}  cross_ok={fixed}")


def directional(bi: BiEncoder, cross: CrossEncoder) -> None:
    section("3. Direction / role pairs: rank the right doc above its swapped twin")
    rows, bi_ok, cross_ok = [], 0, 0
    for q, right, twin in DIRECTIONAL:
        e = bi.encode([q, DOCS[right], DOCS[twin]])
        b_r, b_t = (e[0] @ e[1]).item(), (e[0] @ e[2]).item()
        c_r, c_t = cross.score(q, [DOCS[right], DOCS[twin]]).tolist()
        bi_ok += b_r > b_t
        cross_ok += c_r > c_t
        rows.append({"query": q[:38], "bi_right": b_r, "bi_twin": b_t, "cross_right": c_r, "cross_twin": c_t})
    table(rows)
    n = len(DIRECTIONAL)
    print("  Bi-encoder: the twins' cosines are close (same words -> similar mean-pooled vector), so it is")
    print("  near coin-flip on these. Cross-encoder: query and doc tokens interact in every layer, so it")
    print("  usually separates the twins by several logits. It is not perfect: a 6-layer reranker trained")
    print("  on MS MARCO can still miss a direction ('Paris to London'). Scores are on different scales")
    print("  (cosine vs logit), so compare the right-vs-twin ORDER, not the raw gaps.")
    kv("directional", bi_correct=bi_ok / n, cross_correct=cross_ok / n,
       bi_mean_gap=sum(abs(r["bi_right"] - r["bi_twin"]) for r in rows) / n)


def cost(bi: BiEncoder, cross: CrossEncoder, dev: str, quick: bool) -> None:
    section("4. Cost per query vs corpus size (bi: docs pre-encoded offline; cross: one pass per doc)")
    q = "how do I reset my password"
    sizes = [100, 1000] if quick else [100, 1000, 5000]
    rows = []
    for n in sizes:
        docs = [DOCS[i % len(DOCS)] + f" (copy {i})" for i in range(n)]
        t0 = time.perf_counter()
        D = bi.encode(docs, batch=256)
        sync(dev)
        index_s = time.perf_counter() - t0

        for _ in range(3):                                  # warm-up (CUDA/cuBLAS init would dominate n=100)
            (bi.encode([q]) @ D.T).topk(10)
        sync(dev)
        t0 = time.perf_counter()
        reps = 20
        for _ in range(reps):
            (bi.encode([q]) @ D.T).topk(10)
        sync(dev)
        bi_ms = (time.perf_counter() - t0) / reps * 1e3

        cross.score(q, docs[:64])                           # warm-up
        sync(dev)
        t0 = time.perf_counter()
        cross.score(q, docs, batch=256)
        sync(dev)
        cross_ms = (time.perf_counter() - t0) * 1e3
        rows.append({"docs": n, "bi_index_build_s": index_s, "bi_ms_per_query": bi_ms, "cross_ms_per_query": cross_ms,
                     "cross/bi": cross_ms / bi_ms})
        kv(f"cost-n{n}", bi_ms=bi_ms, cross_ms=cross_ms, ratio=cross_ms / bi_ms)
    table(rows)
    print("  Bi-encoder query cost is ~flat in N (one short encode + a matmul; an ANN index makes the search")
    print("  sublinear too). Cross-encoder cost grows linearly with N: that's why it only reranks the top-k.")
    print("  (Building the bi-encoder index is also N passes, but it happens once, offline, not per query.)")


def main() -> None:
    args = parse_args(__doc__)
    dev = device()
    bi, cross = BiEncoder(dev), CrossEncoder(dev)
    print(f"  device={dev}  bi={BI}  cross={CROSS}")
    what_each_sees(bi, cross)
    quality(bi, cross)
    directional(bi, cross)
    cost(bi, cross, dev, args.quick)


if __name__ == "__main__":
    main()

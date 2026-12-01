"""
16 - BERT: a bidirectional encoder from scratch
================================================

Interview topics
----------------
- BERT = the transformer ENCODER stack: the same block as GPT (attention +
  FFN + residual + LayerNorm) but with NO causal mask. Every token attends to
  every other token, left and right. Output: one contextual vector per token,
  not a next-token distribution. Use it to UNDERSTAND text (classify, tag,
  embed, rank), not to generate it.
- Inputs = token + learned absolute position + segment (token_type) embeddings,
  summed, then LayerNorm. Segments A/B exist for sentence-pair tasks:
  `[CLS] sentence A [SEP] sentence B [SEP]`. That pair format is exactly what a
  cross-encoder uses (lesson 17).
- Original BERT is POST-LN: x = LN(x + Attn(x)); x = LN(x + FFN(x)), GELU,
  4x FFN. (Modern decoders are pre-LN / RMSNorm; see lesson 05.)
- [CLS]: the first token; its final vector (through a tanh "pooler") is the
  sequence summary used for classification. For embeddings, MEAN pooling over
  tokens usually works better (sentence-transformers default).
- Pretraining objective = Masked LM: pick 15% of tokens; of those 80% ->
  [MASK], 10% -> random token, 10% -> unchanged; predict the original only at
  those positions. The 10/10 keeps the model from learning "only [MASK]
  positions matter" (no [MASK] at fine-tune time). Only ~15% of positions give
  loss per step, vs 100% for a causal LM -> MLM is less sample-efficient.
  (BERT also had Next Sentence Prediction; RoBERTa showed it doesn't help and
  dropped it.)
- Why bidirectional matters (section 3): a masked token may be determined by
  what comes AFTER it. A causal model can't see that; an encoder can. That is
  why encoders beat decoders of the same size on understanding/retrieval
  tasks, and why they can't generate left-to-right without tricks.
- Family: BERT (2018), RoBERTa (more data, no NSP, dynamic masking), DistilBERT
  / MiniLM (distilled, small), ELECTRA (replaced-token detection: loss on 100%
  of positions), DeBERTa (disentangled relative positions), ModernBERT (2024:
  RoPE, GeGLU, pre-norm, 8k context, alternating local/global attention).
  Encoder-decoder (T5, BART) = encoder + causal decoder with cross-attention.

Sections
--------
1. A BERT encoder in ~60 lines of torch.
2. Parity: copy the weights of a randomly initialised HF `BertModel` into ours
   and match its outputs (no download needed).
3. Bidirectional vs causal on a task that needs right context: palindromes
   with masked tokens. Same model, same data; only the attention mask differs.

Run:  python llm_internals_course/16_bert_encoder.py [--quick]
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import device, kv, parse_args, section, table


# ---------------------------------------------------------------------------
# 1. The model
# ---------------------------------------------------------------------------

class BertLayer(nn.Module):
    """Post-LN encoder block: x = LN(x + Attn(x)); x = LN(x + FFN(x))."""

    def __init__(self, d: int, heads: int, ff: int, eps: float = 1e-12) -> None:
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.ln1, self.ln2 = nn.LayerNorm(d, eps=eps), nn.LayerNorm(d, eps=eps)
        self.ff1, self.ff2 = nn.Linear(d, ff), nn.Linear(ff, d)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        split = lambda t: t.view(b, n, self.heads, d // self.heads).transpose(1, 2)  # noqa: E731
        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        logits = q @ k.transpose(-2, -1) / math.sqrt(d // self.heads)
        logits = logits.masked_fill(~attn_mask, float("-inf"))      # padding (and causal, if asked)
        h = (logits.softmax(-1) @ v).transpose(1, 2).reshape(b, n, d)
        x = self.ln1(x + self.o(h))
        return self.ln2(x + self.ff2(F.gelu(self.ff1(x))))


class Bert(nn.Module):
    def __init__(self, vocab: int, d: int = 64, layers: int = 2, heads: int = 4, ff: int = 256,
                 max_len: int = 64, type_vocab: int = 2, eps: float = 1e-12) -> None:
        super().__init__()
        self.tok, self.pos, self.seg = nn.Embedding(vocab, d), nn.Embedding(max_len, d), nn.Embedding(type_vocab, d)
        self.ln_emb = nn.LayerNorm(d, eps=eps)
        self.layers = nn.ModuleList(BertLayer(d, heads, ff, eps) for _ in range(layers))
        self.pool = nn.Linear(d, d)                                   # [CLS] pooler (tanh)
        # MLM head: dense + GELU + LN, then a decoder tied to the token embeddings
        self.mlm_dense, self.mlm_ln = nn.Linear(d, d), nn.LayerNorm(d, eps=eps)
        self.mlm_bias = nn.Parameter(torch.zeros(vocab))

    def forward(self, ids: torch.Tensor, token_type: torch.Tensor | None = None,
                pad_mask: torch.Tensor | None = None, causal: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        b, n = ids.shape
        pos = torch.arange(n, device=ids.device)
        token_type = torch.zeros_like(ids) if token_type is None else token_type
        x = self.ln_emb(self.tok(ids) + self.pos(pos) + self.seg(token_type))
        keep = torch.ones(b, 1, n, n, dtype=torch.bool, device=ids.device)
        if pad_mask is not None:                       # pad_mask: (b, n) True = real token
            keep = keep & pad_mask[:, None, None, :]
        if causal:                                     # the ONLY difference between BERT and GPT attention
            keep = keep & torch.ones(n, n, dtype=torch.bool, device=ids.device).tril()
        for layer in self.layers:
            x = layer(x, keep)
        return x, torch.tanh(self.pool(x[:, 0]))       # per-token states, pooled [CLS]

    def mlm_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlm_ln(F.gelu(self.mlm_dense(h))) @ self.tok.weight.T + self.mlm_bias


# ---------------------------------------------------------------------------
# 2. Parity with Hugging Face
# ---------------------------------------------------------------------------

def load_from_hf(ours: Bert, hf: nn.Module) -> None:
    """Map HF BertModel parameter names onto ours. If outputs match, the architecture is right."""
    e, sd = hf.embeddings, {}
    sd["tok.weight"], sd["pos.weight"] = e.word_embeddings.weight, e.position_embeddings.weight
    sd["seg.weight"] = e.token_type_embeddings.weight
    sd["ln_emb.weight"], sd["ln_emb.bias"] = e.LayerNorm.weight, e.LayerNorm.bias
    for i, L in enumerate(hf.encoder.layer):
        a = L.attention
        for ours_name, lin in [("q", a.self.query), ("k", a.self.key), ("v", a.self.value), ("o", a.output.dense),
                               ("ff1", L.intermediate.dense), ("ff2", L.output.dense)]:
            sd[f"layers.{i}.{ours_name}.weight"], sd[f"layers.{i}.{ours_name}.bias"] = lin.weight, lin.bias
        sd[f"layers.{i}.ln1.weight"], sd[f"layers.{i}.ln1.bias"] = a.output.LayerNorm.weight, a.output.LayerNorm.bias
        sd[f"layers.{i}.ln2.weight"], sd[f"layers.{i}.ln2.bias"] = L.output.LayerNorm.weight, L.output.LayerNorm.bias
    sd["pool.weight"], sd["pool.bias"] = hf.pooler.dense.weight, hf.pooler.dense.bias
    missing, _ = ours.load_state_dict({k: v.detach().clone() for k, v in sd.items()}, strict=False)
    assert all(m.startswith("mlm_") for m in missing), missing


def parity() -> None:
    section("2. Parity: our BERT vs transformers.BertModel (random init, same weights)")
    from transformers import BertConfig, BertModel

    cfg = BertConfig(vocab_size=500, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                     intermediate_size=256, max_position_embeddings=64, attn_implementation="eager")
    hf = BertModel(cfg).eval()
    ours = Bert(500, 64, 2, 4, 256, 64).eval()
    load_from_hf(ours, hf)

    ids = torch.randint(0, 500, (3, 20))
    tt = torch.zeros_like(ids)
    tt[:, 10:] = 1                                          # sentence B starts at position 10
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[1, 15:] = False                                    # row 1 is padded
    with torch.no_grad():
        out = hf(input_ids=ids, token_type_ids=tt, attention_mask=mask.long())
        h, pooled = ours(ids, tt, mask)
    real = mask[..., None]
    d_tok = ((out.last_hidden_state - h).abs() * real).max().item()   # padded positions are don't-care
    d_pool = (out.pooler_output - pooled).abs().max().item()
    n_params = sum(p.numel() for n, p in ours.named_parameters() if not n.startswith("mlm_"))
    hf_params = sum(p.numel() for p in hf.parameters())
    print(f"  params ours={n_params:,} hf={hf_params:,}")
    kv("parity", max_diff_tokens=d_tok, max_diff_pooled=d_pool, params_equal=n_params == hf_params)


# ---------------------------------------------------------------------------
# 3. Masked LM: bidirectional vs causal
# ---------------------------------------------------------------------------
# Vocab: 0 [PAD], 1 [CLS], 2 [SEP], 3 [MASK], 4.. "letters".
PAD, CLS, SEP, MASK, FIRST = 0, 1, 2, 3, 4


def palindromes(batch: int, half: int, letters: int, gen: torch.Generator) -> torch.Tensor:
    """[CLS] a b c d | d c b a [SEP]: every token is determined by its mirror on the other side."""
    left = torch.randint(FIRST, FIRST + letters, (batch, half), generator=gen)
    body = torch.cat([left, left.flip(1)], 1)
    return torch.cat([torch.full((batch, 1), CLS), body, torch.full((batch, 1), SEP)], 1)


def mask_tokens(ids: torch.Tensor, vocab: int, gen: torch.Generator, p: float = 0.15) -> tuple[torch.Tensor, torch.Tensor]:
    """BERT's 80/10/10 recipe. Returns (corrupted input, labels with -100 where no loss)."""
    special = ids < FIRST
    chosen = (torch.rand(ids.shape, generator=gen) < p) & ~special
    labels = torch.where(chosen, ids, torch.full_like(ids, -100))
    r = torch.rand(ids.shape, generator=gen)
    x = ids.clone()
    x[chosen & (r < 0.8)] = MASK
    rand_pos = chosen & (r >= 0.8) & (r < 0.9)
    x[rand_pos] = torch.randint(FIRST, vocab, (int(rand_pos.sum()),), generator=gen)
    return x, labels                                   # the last 10%: unchanged, but still predicted


def train_mlm(causal: bool, steps: int, dev: str, half: int = 6, letters: int = 20) -> dict[str, float]:
    torch.manual_seed(0)
    vocab = FIRST + letters
    model = Bert(vocab, d=64, layers=2, heads=4, ff=256, max_len=2 * half + 2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    gen = torch.Generator().manual_seed(1)
    for step in range(steps):
        x, y = mask_tokens(palindromes(256, half, letters, gen), vocab, gen)
        h, _ = model(x.to(dev), causal=causal)
        loss = F.cross_entropy(model.mlm_logits(h).flatten(0, 1), y.to(dev).flatten(), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Eval: mask exactly ONE token, in the left half (needs right context) or right half (mirror is to the left).
    model.eval()
    gen = torch.Generator().manual_seed(123)
    res = {}
    for side, lo, hi in [("left", 1, 1 + half), ("right", 1 + half, 1 + 2 * half)]:
        ids = palindromes(2000, half, letters, gen)
        pos = torch.randint(lo, hi, (2000,), generator=gen)
        x = ids.clone()
        x[torch.arange(2000), pos] = MASK
        with torch.no_grad():
            h, _ = model(x.to(dev), causal=causal)
            pred = model.mlm_logits(h)[torch.arange(2000), pos.to(dev)].argmax(-1).cpu()
        res[side] = (pred == ids[torch.arange(2000), pos]).float().mean().item()
    res["loss"] = loss.item()
    return res


def bidirectional_vs_causal(quick: bool, dev: str) -> None:
    section("3. Masked LM on palindromes: bidirectional (BERT) vs causal mask (GPT-style)")
    steps = 600 if quick else 2000
    rows = []
    for name, causal in [("bidirectional", False), ("causal", True)]:
        r = train_mlm(causal, steps, dev)
        rows.append({"attention": name, "final_loss": r["loss"], "acc_left_half": r["left"], "acc_right_half": r["right"]})
        kv(f"mlm-{name}", left=r["left"], right=r["right"], loss=r["loss"])
    table(rows)
    print("  Left-half tokens are only predictable from their mirror on the RIGHT. The causal model")
    print("  can't look there, so it stays at chance (1/20 = 0.05) on the left half while still")
    print("  solving the right half. Same weights shape, same data: the mask is the whole difference.")
    kv("chance", acc=1 / 20)


def main() -> None:
    args = parse_args(__doc__)
    dev = device()

    section("1. Model: token + position + segment embeddings -> post-LN encoder blocks -> per-token states")
    m = Bert(vocab=30522, d=768, layers=12, heads=12, ff=3072, max_len=512)
    n = sum(p.numel() for name, p in m.named_parameters() if not name.startswith("mlm_"))
    emb = sum(p.numel() for name, p in m.named_parameters() if name.startswith(("tok", "pos", "seg", "ln_emb")))
    print(f"  bert-base shape: {n / 1e6:.1f}M params (paper: 110M), of which embeddings {emb / 1e6:.1f}M ({emb / n:.0%})")
    kv("bert-base", params_m=n / 1e6, emb_frac=emb / n)
    del m

    parity()
    bidirectional_vs_causal(args.quick, dev)


if __name__ == "__main__":
    main()

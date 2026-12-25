"""Idea 2: how predictable each passage is to a small language model that did not write it.

Reads each passage once with a causal model and saves per-passage statistics.
Usage: python src/token_fingerprint.py [model]
"""
import os
import re
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import baseline as B

NAMES = ["nll_mean", "nll_std", "nll_per_char", "nll_p10", "nll_p50", "nll_p90", "rank_log_mean", "top1", "top10", "top100",
         "entropy_mean", "entropy_std", "surprise_gap", "punct_nll", "newline_nll", "word_start_nll", "word_inside_nll",
         "sent_nll_std", "sent_first", "sent_last", "first_minus_last", "half_diff", "tokens_per_char"]


@torch.no_grad()
def read_batch(texts, tok, model, dev):
    """Per-token surprise, rank and entropy for a few passages at once."""
    enc = [tok(t, return_offsets_mapping=True, truncation=True, max_length=1024) for t in texts]
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    n = max(len(e["input_ids"]) for e in enc) + 1
    x = torch.full((len(texts), n), start)
    mask = torch.zeros((len(texts), n), dtype=torch.long)
    for i, e in enumerate(enc):                       # padded on the right, so earlier tokens never see padding
        x[i, 1:len(e["input_ids"]) + 1] = torch.tensor(e["input_ids"])
        mask[i, :len(e["input_ids"]) + 1] = 1
    x = x.to(dev)
    lp = torch.log_softmax(model(x, attention_mask=mask.to(dev)).logits[:, :-1].float(), -1)
    own = lp.gather(2, x[:, 1:, None])
    out = torch.stack([-own[..., 0], (lp > own).sum(2).float(), -(lp.exp() * lp).sum(2)]).cpu().numpy()
    return [(e["offset_mapping"], *out[:, i, :len(e["input_ids"])]) for i, e in enumerate(enc)]


def passage_stats(text, spans, nll, rank, ent):
    piece = [text[a:b] for a, b in spans]
    punct = np.array([bool(re.fullmatch(r"\s*[^\w\s]+\s*", p)) for p in piece])
    newline = np.array(["\n" in p for p in piece])
    begins = np.array([p[:1].isspace() for p in piece])
    ends = np.array([bool(re.search(r"[.!?]$", p)) for p in piece])
    sent = np.r_[0, np.cumsum(ends)[:-1]]
    per = np.array([nll[sent == s].mean() for s in np.unique(sent)])
    m = lambda k: nll[k].mean() if k.any() else np.nan
    h = len(nll) // 2
    return [nll.mean(), nll.std(), nll.sum() / len(text), *np.percentile(nll, [10, 50, 90]), np.log1p(rank).mean(),
            (rank == 0).mean(), (rank < 10).mean(), (rank < 100).mean(), ent.mean(), ent.std(), (nll - ent).mean(),
            m(punct), m(newline), m(begins & ~punct), m(~begins & ~punct), per.std(), per[0], per[-1], per[0] - per[-1],
            nll[:h].mean() - nll[h:].mean(), len(nll) / len(text)]


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16 if dev == "mps" else torch.float32).to(dev).eval()
    tr, t0 = B.load_train(), time.time()
    order, rows = np.argsort(tr.text.str.len().to_numpy()), [None] * len(tr)
    for k in range(0, len(order), 4):
        some = order[k:k + 4]
        for i, r in zip(some, read_batch([tr.text.iloc[i] for i in some], tok, model, dev)):
            rows[i] = passage_stats(tr.text.iloc[i], *r)
        if k % 200 == 0:
            print(k, "of", len(order), f"{time.time() - t0:.0f}s", flush=True)
    out = pd.DataFrame(rows, columns=NAMES).assign(id=tr.id.astype(str))
    path = B.DATA / f"fingerprint_{name.split('/')[-1]}.parquet"
    out.to_parquet(path, index=False)
    print(f"{len(out)} passages in {time.time() - t0:.0f}s -> {path.name}")
    print(out[NAMES].groupby(tr.model).mean()[["nll_mean", "top10", "entropy_mean", "punct_nll"]].round(3).to_string())

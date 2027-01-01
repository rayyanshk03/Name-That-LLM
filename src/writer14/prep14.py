"""Data for the writer model: the same filters, prompts and hold-outs as src/reader27/prep27.py, tokenised for Qwen3-14B-Base."""
import json, os, sys

import numpy as np
import pandas as pd

from prep27 import LABELS, clean, host

# The format of the public writer stage, so that the trained adapter fits it.
CFG = dict(prefix="Model: {c}\n", max_text_tokens=288,
           context=dict(first="Other answers to the same request:\n", mark="[{j}] ", end="\n", max_tokens=480, max_mate=200, most=3))


def save(df, tok, labels, counts, out, cfg=CFG):
    os.makedirs(out, exist_ok=True)
    enc = lambda s: list(tok(s, add_special_tokens=False)["input_ids"])
    ids = []
    for i in range(0, len(df), 5000):
        ids += tok(df.text.iloc[i:i + 5000].tolist(), add_special_tokens=False)["input_ids"]
    assert min(map(len, ids)) > 0
    np.savez(f"{out}/tokens.npz", tok=np.concatenate([np.array(x, np.int32) for x in ids]),
             off=np.cumsum([0] + [len(x) for x in ids]), label=df.model.map({l: i for i, l in enumerate(labels)}).to_numpy(np.int32),
             weight=df.weight.to_numpy(np.float32), prompt=pd.factorize(df.prompt)[0], split=df.split.to_numpy(np.int32))
    C = cfg["context"]
    pieces = dict(tags=[enc(cfg["prefix"].format(c=l)) for l in labels], first=enc(C["first"]), end=enc(C["end"]),
                  mark=[enc(C["mark"].format(j=k + 1)) for k in range(C["most"])])
    json.dump(dict(labels=labels, cfg=cfg, pieces=pieces, counts=counts), open(f"{out}/data_meta.json", "w"), indent=1)


def main(pool_file, train_file, tokenizer_dir, out, public=""):
    from transformers import AutoTokenizer
    if public:
        pc = json.load(open(public))
        cfg = {k: pc[k] for k in ("prefix", "max_text_tokens", "context")}
        print("format equal to the public writer:", cfg == CFG, json.dumps(cfg))
    else:
        cfg = CFG
    pool, train = pd.read_parquet(pool_file), pd.read_csv(train_file)
    d, n = clean(pool, train)
    df = pd.concat([d, host(train)], ignore_index=True)
    for k, v in n.items():
        print(f"{v:>8}  {k}")
    print("rows by split", df.split.value_counts().sort_index().to_dict())
    held = set(df.prompt[df.split >= 2])
    assert not held & set(df.prompt[df.split < 2]), "a hold-out prompt is also in training"
    save(df, AutoTokenizer.from_pretrained(tokenizer_dir), LABELS, n, out, cfg)


if __name__ == "__main__":
    main(*sys.argv[1:])

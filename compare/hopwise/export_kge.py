"""Turn a trained TransE checkpoint into the .useremb / .entityemb / .relationemb files PGPR and CAFE load
(same steps as hopwise's run_example/train_transe_and_preprocess_embeddings.ipynb).
usage: python repro/export_kge.py saved/TransE-....pth"""
import os
import sys

import pandas as pd
import torch

from hopwise.data import create_dataset

ckpt = torch.load(sys.argv[1], weights_only=False)
cfg = ckpt["config"]
name, path = cfg["dataset"], os.path.join(cfg["data_path"])
dataset = create_dataset(cfg)
maps = {"user": {i: t for t, i in dataset.field2token_id["user_id"].items()},
        "entity": {i: t for t, i in dataset.field2token_id["tail_id"].items()},
        "relation": {i: t for t, i in dataset.field2token_id["relation_id"].items()}}
sd = ckpt["state_dict"]
assert len(maps["entity"]) == sd["entity_embedding.weight"].shape[0]
assert len(maps["relation"]) == sd["relation_embedding.weight"].shape[0]
for key, w in sd.items():
    kind = key.split("_")[0]
    if kind not in maps or not key.endswith("_embedding.weight"):
        continue
    w = w.detach().cpu().numpy()
    df = pd.DataFrame({f"{kind}_embedding_id:token": [maps[kind][i] for i in range(1, w.shape[0])],
                       f"{kind}_embedding:float_seq": [" ".join(map(str, r)) for r in w[1:]]})
    out = os.path.join(path, f"{name}.{kind}emb")
    df.to_csv(out, sep="\t", index=False)
    print("saved", out, w.shape)

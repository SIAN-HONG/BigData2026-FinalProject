"""Check the conversion: test NDCG@10 / HR@10 of the converted SASRec and of RecSAE's own SAE reconstruction must
match ReChorus' logs (repro_logs/sasrec_train.log: 0.0884; sae_k8_s16_test.log: NDCG@10 0.0768, HR@10 0.1409)."""
import torch

from common import cases, load_model, load_sae, ndcg_hr, tensor
from recircuit.config import BATCH
from recircuit.model import dev

C = cases()
print({p: len(r) for p, r in C.rows.items()}, "items", C.n)
net = load_model(C.n)
X = tensor([h for _, h, _ in C.rows["test"]])
with torch.no_grad():
    H = torch.cat([net(b)[:, -1] for b in X.split(BATCH)])
    print("SASRec           NDCG@10 %.4f  HR@10 %.4f" % ndcg_hr(net.score(H), C, C.rows["test"]))
    for k in (8, 32):
        sae = load_sae(k)
        print(f"RecSAE k={k:<2d} recon NDCG@10 %.4f  HR@10 %.4f" % ndcg_hr(net.score(sae.dec(sae.enc(H))), C, C.rows["test"]))

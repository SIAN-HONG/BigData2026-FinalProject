"""Re-evaluate a saved hopwise checkpoint on the test split and report
(a) standard RecBole NDCG@10 (idcg over min(|test|,10)) and
(b) the NDCG used by the original PEARLM repo (pathlm/evaluation/utility_metrics.py):
    idcg = DCG of the *retrieved hit list* sorted, i.e. normalised only by the hits found.
MRR / Precision / Recall are the same formula in both code bases.
usage: python eval_both_ndcg.py <hopwise .pth>   (for PEARLM pass the hopwise-*.pth file)
"""
import json, os, sys
import numpy as np
import torch
from hopwise.evaluator import metrics as M
from hopwise.quick_start.quick_start import load_data_and_model
from hopwise.utils import get_trainer
import hopwise.utils.logger as _hl
_hl._progress_bar = _hl.ProgressBar(False)  # hopwise leaves this None outside run_hopwise

STORE = {}
_orig = M.NDCG.calculate_metric

def patched(self, dataobject):
    pos_index, pos_len = self.used_info(dataobject)
    pi = pos_index[:, :10].astype(np.float64)
    disc = 1.0 / np.log2(np.arange(2, 12))
    dcg = (pi * disc).sum(1)
    nh = pi.sum(1).astype(int)
    idcg_hits = np.array([disc[:h].sum() for h in nh])
    paper = np.where(idcg_hits > 0, dcg / np.maximum(idcg_hits, 1e-12), 0.0)
    STORE["paper_ndcg"] = float(paper.mean())
    STORE["n_users"] = int(len(paper))
    return _orig(self, dataobject)

M.NDCG.calculate_metric = patched

f = sys.argv[1]
config, model, dataset, train_data, valid_data, test_data = load_data_and_model(f)
trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)
if os.path.basename(f).startswith("hopwise-"):
    trainer.resume_checkpoint(f)
    res = trainer.evaluate(test_data, load_best_model=False)
else:
    res = trainer.evaluate(test_data, load_best_model=True, model_file=f)
out = {k: float(v) for k, v in res.items()}
out.update(STORE)
print("RESULT", json.dumps(out))

"""Model, dictionary and circuit hyperparameters (plain Python constants; edit here for ablations).
Eval constants (users, contexts, LLM) are at the top of each eval file."""

# SASRec, one model per dataset and seed
MODEL = dict(d=64, layers=2, heads=2, drop=0.2)
LR = 1e-3
TRAIN = {"ml1m": dict(bs=64, epochs=500, every=5, patience=5),       # per data.DATASETS family; every = epochs between validations
         "amazon": dict(bs=512, epochs=60, every=2, patience=3)}
N_VALID = 20000      # users for the validation NDCG during training

# data split: fit users (dictionaries, means, naming contexts) and held users (all evaluations)
MAX_HELD = 20000

# dictionaries (tc, sae, saestd): features, active features per position, Adam steps, batch
# (cached dictionaries store this dict and refuse to load when it changes)
DICT = dict(size=512, topk=16, steps=8000, bs=2048, lr=1e-3)

# circuits
OURS = ("tc", "ig")  # our dictionary and ranking; the evals compare every other dictionary / ranking with these
IG_STEPS = 10        # integral from the mean (alpha 0) to the actual values (alpha 1), midpoints
N_MEAN = 2000        # fit users for the attention-edge means
BATCH = 256          # users per forward pass
CHUNK = 8192         # positions per dictionary encoding pass
N_USERS = 3000       # held users per evaluation
K_LIST = [4, 8, 16, 32, 64, 128]
LAST = 12            # E2 / trace.py: deletion candidates are a user's last 12 items (users need >= 12)

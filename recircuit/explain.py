"""Three-layer explanation: films --(weights)--> concepts --(weights)--> recommendation.
films: exact Shapley values (evals.items.kernel_shap) of the last `last` films for val(t);
concepts: active tc features (all layers) at the last position, top by signed IG to val(t);
film->concept = (z(intact) - z(film deleted)) / z(intact), the share of the concept that goes away without the film."""
import torch

from evals.items import cand_mask, drop, kernel_shap, model_val
from recircuit.model import dev


def explain(net, tr, x, t, last=12, n_films=3, n_concepts=5):
    """x: users x L, t: users (the model's top-1). Returns a dict of tensors:
    shap (users x last), film (users x n_films, index into the last films), film_shap, concept (users x n_concepts, index
    over nl x n0 features: layer = id // n0), concept_score (signed IG = concept -> recommendation weight),
    z (users x n_concepts, concept values), w (users x n_films x n_concepts, film -> concept, share of z), v_full / v_none (val(t) intact / with all last films deleted),
    eff_err (|sum shap - (v_full - v_none)|)."""
    ig = tr.attribute(x, "rank1", signed=True)[:, tr.nE:]     # needs grad; the rest does not
    with torch.no_grad():
        return _explain(net, tr, x, t, last, n_films, n_concepts, ig)


def _explain(net, tr, x, t, last, n_films, n_concepts, ig):
    shap = kernel_shap(net, x, t, last)
    film = shap.topk(n_films, 1).indices
    za = torch.cat(tr.capture(x).z, 1)
    if tr.dic[0].sparse:      # an inactive feature is not a concept the user has
        ig = ig.masked_fill(za <= 0, -float("inf"))
    cs, concept = ig.topk(n_concepts, 1)
    z = lambda h: torch.cat(tr.capture(h).z, 1).gather(1, concept)
    z0 = za.gather(1, concept)
    w = torch.stack([(z0 - z(drop(x, cand_mask(x, film[:, j:j + 1] == torch.arange(last, device=dev), last)))) / z0.abs().clamp(min=1e-6)
                     for j in range(n_films)], 1)
    v_full = model_val(net, x, t)
    v_none = model_val(net, drop(x, cand_mask(x, torch.ones(1, last, dtype=torch.bool, device=dev), last)), t)
    return dict(shap=shap, film=film, film_shap=shap.gather(1, film), concept=concept, concept_score=cs, z=z0, w=w,
                v_full=v_full, v_none=v_none, eff_err=(shap.sum(1) - (v_full - v_none)).abs())

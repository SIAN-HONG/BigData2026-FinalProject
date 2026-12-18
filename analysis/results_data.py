"""Long-form results table for the dashboard: reads out/*.json, compare/out/*.json, compare/results/ and writes out/results_data.json.
Same sources / picks as concept_table.py, items_table.py, e1_paired.py, e2_paired.py, compare/summarize_rerun.py.
Row = {section, table, metric, method, dataset, seed, k, value, n_seeds, note}; one row per (dataset, seed) result.
Paired tests: metric "<m>:diff" (mean paired difference) and "<m>:sig" (+1 CI above 0, -1 below, 0 crosses) of "method" minus/vs `note`.
Rerunnable: picks up new files (e.g. out/concept_del_*_gdc.json) when they exist."""
import json, os, math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT, COMP, RES = ROOT / "out", ROOT / "compare" / "out", ROOT / "compare" / "results"
DS, SEEDS = ["ml1m", "baby", "pet", "elec"], [0, 1, 2]
RUNS = [(d, s) for d in DS for s in SEEDS]
rows = []


def add(section, table, metric, method, dataset, seed, k, value, note=""):
    value = float(value)
    assert math.isfinite(value), (section, table, metric, method, dataset, seed, k)
    rows.append(dict(section=section, table=table, metric=metric, method=method, dataset=dataset, seed=seed, k=k, value=value, n_seeds=0, note=note))


def sig(ci):  # [mean, lo, hi] -> sign of the bootstrap CI
    return 1 if ci[1] > 0 else -1 if ci[2] < 0 else 0


def paired(section, table, metric, method, ds, seed, k, ci, note):
    add(section, table, metric + ":diff", method, ds, seed, k, ci[0], note)
    add(section, table, metric + ":sig", method, ds, seed, k, sig(ci), note)


def load(p):
    return json.load(open(p))


def pick(name, *suffixes):  # *_gdc.json > *_gd.json > plain, as concept_table.py (+ the control runs)
    for s in suffixes:
        if (OUT / name.replace(".json", s + ".json")).exists():
            return OUT / name.replace(".json", s + ".json")
    return OUT / name


# 1 faithfulness: E1 (recon) / E2 (restore), three ablations
for abl, suf in (("mean", ""), ("zero", "_zero"), ("resample", "_resample")):
    for d, s in RUNS:
        r = load(OUT / f"recon_{d}_s{s}_d0_rank1{suf}.json")
        for m, v in r["rows"].items():
            for met, arr in v.items():
                for i, k in enumerate(r["K"]):
                    add("faith", f"e1_{abl}", met, m, d, s, k, arr[i])
        for key, dd in r["diff_tc_ig_minus"].items():
            m, k = key.split("|")
            for met, ci in dd.items():
                paired("faith", f"e1_{abl}", met, m, d, s, int(k), ci, "tc_ig minus method")
        e = load(OUT / f"restore_{d}_s{s}_d0_rank1{suf}.json")
        for m, v in e["rows"].items():
            if not (m.endswith("_ig") or m in ("tc_random", "tc_size", "tc_edges_only", "tc_features_only")):
                continue
            for w in ("with_own", "without_own"):
                for i, k in enumerate(e["K"]):
                    add("faith", f"e2_{abl}", "recovery_" + w, m, d, s, k, v[w][i][0])
        for key, dd in e["diff_tc_ig_minus"].items():
            m, k = key.split("|")
            paired("faith", f"e2_{abl}", "recovery_with_own", m, d, s, int(k), dd["with_own"], "tc_ig minus method")

# 2 alignment (concept AUC M1, purity M2, probe ceiling), untrained sanity
for d, s in RUNS:
    c = load(OUT / f"concept_{d}_s{s}.json")
    for m in ("tc", "sae", "saestd", "pca", "neurons", "random"):
        add("align", "concept_auc", "M1_auc", m, d, s, None, c[m]["M1_recovery"])
        add("align", "concept_auc", "M2_purity", m, d, s, None, c[m]["M2_purity"])
    add("align", "concept_auc", "M1_auc", "probe", d, s, None, c["probe_M1"])
    z = load(OUT / f"sanity_{d}_s{s}.json")
    for state in ("trained", "untrained"):
        for m, v in z["concept"]["label_trained_top1"][state].items():
            add("align", "sanity_auc", "M1_auc_" + state, m, d, s, None, v)
        for m, v in z["e2"][state].items():
            add("align", "sanity_e2", "recovery_with_own_" + state, m, d, s, 16, v["with_own"][0])
for s in SEEDS:
    add("align", "concept_auc", "M1_auc", "recsae", "ml1m", s, None, load(COMP / f"concept_recsae_ml1m_s{s}.json")["M1_recovery"], "RecSAE latents, k=8, 1024")

# 3 concept deletion / type match; 4 steering
KMET = ("del_flip@1", "del_drop@1", "del_rank@1", "del_flip@3", "del_drop@3", "del_rank@3", "del_flip@5", "del_drop@5", "del_rank@5", "del_flip@10", "del_drop@10", "del_rank@10", "match@1", "match@3", "labelled")
for d, s in RUNS:
    p = pick(f"concept_del_{d}_s{s}.json", "_gdc", "_gd")
    j = load(p)
    for m, v in j["rows"].items():
        for met in KMET:
            if met in v:
                add("cdel", "concept_del", met, m, d, s, None, v[met][0] if isinstance(v[met], list) else v[met], p.name)
    for m, dd in j["diff_ours_minus"].items():
        for met, ci in dd.items():
            paired("cdel", "concept_del", met, m, d, s, None, ci, "ours minus method")
    p = pick(f"steer_{d}_s{s}.json", "_gdc", "_gd")
    j = load(p)
    for m, v in j["mean"].items():
        for met in ("top10_share", "top1"):
            add("steer", "steer", met, m, d, s, None, v[met], p.name)

# 5 film level (items)
for d, s in RUNS:
    j = load(OUT / f"items_{d}_s{s}.json")
    for m, v in j["rows"].items():
        for met, ci in v.items():
            if met.startswith(("del_flip", "ins_top1")):
                add("film", "items", met, m, d, s, None, ci[0])
    for m, dd in j["diff_ours_minus"].items():
        for met, ci in dd.items():
            if met.startswith(("del_flip", "ins_top1")):
                paired("film", "items", met, m, d, s, None, ci, "ours minus method")
    for m, dd in j.get("diff_spinrec_minus", {}).items():
        for met, ci in dd.items():
            if met.startswith(("del_flip", "ins_top1")):
                paired("film", "items_spinrec", met, m, d, s, None, ci, "spinrec minus method")

# 6 vs prior work: RecSAE / LOO (ours, 3 seeds, ML-1M)
for s in SEEDS:
    b = load(COMP / f"baselines_ml1m_s{s}.json")
    ks, k2 = b["cfg"]["K"], b["E2_K"]
    for m, v in b["E1"].items():
        for met in ("top10", "share"):
            for i, k in enumerate(ks):
                add("prior", "e1_curve", met, m, "ml1m", s, k, v[met][i])
    for m, v in b["E2"].items():
        for w in ("with_own", "without_own"):
            for i, k in enumerate(k2):
                add("prior", "e2", "recovery_" + w, m, "ml1m", s, k, v[w][i][0])
    for key, ci in b["E1_diff_tc_ig_minus"].items():
        m, k = key.split("|")
        paired("prior", "e1_curve", "top10", m, "ml1m", s, int(k), ci, "tc_ig minus method")
    for key, ci in b["E2_diff_tc_ig_minus"].items():
        m, k = key.split("|")
        paired("prior", "e2", "recovery_with_own", m, "ml1m", s, int(k), ci, "tc_ig minus method")
# teammate, 1 seed: PGPR / PEARLM (paths), RecSAE-bench (E1/E2/E3)
t = load(RES / "ml1m" / "paths_ml1m.json")
for m, v in t["E1"].items():
    for met in ("top10", "share"):
        for i, k in enumerate(t["cfg"]["K"]):
            add("prior", "paths_e1", met, m, "ml1m", 0, k, v[met][i], "teammate, 1 seed")
for m, v in t["E2"].items():
    for i, k in enumerate(t["E2_K"]):
        add("prior", "paths_e2", "recovery_with_own", m, "ml1m", 0, k, v["with_own"][i][0], "teammate, 1 seed")
for key, f in t["coverage"].items():
    add("prior", "paths_cov", "positions_with_path", key.split("_")[0], "ml1m", 0, None, f["positions_with_path"], key)
bn = load(RES / "recsae_bench" / "bench.json")
for m, v in bn["E1"].items():
    for met in ("top10", "share"):
        for i, k in enumerate(bn["cfg"]["K"]):
            add("prior", "bench_e1", met, m, "recsae_bench", 0, k, v[met][i], "teammate, 1 seed")
for m, v in bn["E2"].items():
    for i, k in enumerate(t["E2_K"]):
        add("prior", "bench_e2", "recovery_with_own", m, "recsae_bench", 0, k, v["with_own"][i][0], "teammate, 1 seed")
nb = load(RES / "recsae_bench" / "naming_recsae_bench.json")["summary"]
for m, v in nb.items():
    add("prior", "bench_e3", "names_auc", m, "recsae_bench", 0, None, 100 * v["auc"][0], "teammate, 1 seed")
    add("prior", "bench_e3", "share_auc70", m, "recsae_bench", 0, None, 100 * v["share_70"], "teammate, 1 seed")
for f, m in (("naming_ours_rerun_ml1m.json", "tc"), ("naming_recsae_ml1m.json", "recsae")):
    v = load(RES / "ml1m" / f)["summary"][m]
    add("prior", "e3_ml1m", "names_auc", m, "ml1m", 0, None, 100 * v["auc"][0], "teammate, 1 seed")

# n_seeds: distinct seeds behind each (table, metric, method, dataset, k)
g = defaultdict(set)
for r in rows:
    g[r["table"], r["metric"], r["method"], r["dataset"], r["k"]].add(r["seed"])
for r in rows:
    r["n_seeds"] = len(g[r["table"], r["metric"], r["method"], r["dataset"], r["k"]])

if __name__ == "__main__":
    meta = [dict(label="results_data.py", value=Path(__file__).read_text(), type="code", lang="python"),
            dict(label="Inputs", value="out/{recon,restore,concept,concept_del,steer,items,sanity}_*.json, compare/out/*.json, compare/results/")]
    ctl = sorted(p.name for p in OUT.glob("concept_del_*_gdc.json"))
    meta.append(dict(label="Control runs (gdc)", value=f"{len(ctl)} files" + (": " + ", ".join(ctl) if ctl else " (none yet)")))
    s = json.dumps(dict(rows=rows, meta=meta), allow_nan=False)
    (OUT / "results_data.json").write_text(s)
    # self-check: tables recomputed from the long file equal the raw files
    R = {(r["table"], r["metric"], r["method"], r["dataset"], r["seed"], r["k"]): r["value"] for r in rows}
    j = load(OUT / "recon_baby_s1_d0_rank1.json")
    assert R["e1_mean", "top10", "neurons_ig", "baby", 1, 16] == j["rows"]["neurons_ig"]["top10"][0]
    assert abs(R["concept_auc", "M1_auc", "tc", "ml1m", 0, None] - 67.8) < 1e-9
    assert R["items", "del_flip@3", "ours", "ml1m", 0, None] == load(OUT / "items_ml1m_s0.json")["rows"]["ours"]["del_flip@3"][0]
    assert all(r["n_seeds"] in (1, 3) for r in rows) and all(r["n_seeds"] == 1 for r in rows if r["note"].startswith("teammate"))
    assert {r["section"] for r in rows} == {"faith", "align", "cdel", "steer", "film", "prior"}
    assert len(rows) > 5000  # allow_nan=False above already rejects NaN
    print(f"{len(rows)} rows, {len(s) / 1e6:.2f} MB -> out/results_data.json; gdc files: {len(ctl)}")

"""Additional analyses requested in pre-submission review (no LLM calls).

For every query of the main runs (3 seeds x 300 queries, budgets 0.1-1.0) it adds:
  * Value-ranked closure: a baseline with the SAME access to claim values as EPS. DFT claims at
    the requested level are taken in decreasing value, each with its generic closure (1-hop
    neighbourhood plus the evidence's provenance and derivation) and the closures of the claims
    that contradict it; then every exclusion record with its 1-hop neighbourhood. Closures are
    accepted whole if they fit; no unit definition is used.
  * EPS (non-atomic): the EPS priority order, but nodes are added one at a time until the budget
    is spent, so units may be left partial (isolates the effect of atomic acceptance).
  * Answer oracle: size of the smallest subgraph that the method-independent auditor can accept
    (all candidates accounted for + contradictions of the answer-determining claims only). A
    budget below it admits NO auditable answer for any method; at or above it, one exists.
  * Certificate size: number of certificate entries (units) and its JSON length in characters.
Usage: python scripts/review_experiments.py configs/qmof_main.json 1
Writes results/review/seed_<s>.csv and checks that the rebuilt graph matches the released run.
"""
import json, os, sys, csv, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from eps_audit.data import load_table, functionals, sha256
from eps_audit.graph import build_graph
from eps_audit.units import make_queries, neighbourhood, audit_units, justification, certificate
from eps_audit.select import budget, eps, _closure
from eps_audit.readers import conservative
from eps_audit.metrics import evaluate


def _dft_at(g, c, f):
    m, t = c.split(":", 2)[1:]
    return g.attr[f"K:{m}:{t}"]["level_of_theory"] == f and g.attr[f"Q:{m}:{t}"]["kind"] == "dft"


def value_ranked_closure(g, q, N, k):
    f = q["cond"]
    S = {f"M:{m}" for m in q["cands"]}
    dft = [c for m in q["cands"] for c in g.claims_of[m] if c in N and _dft_at(g, c, f)]
    for c in sorted(dft, key=lambda c: (-g.attr[c]["value"], c)):
        u = _closure(g, N, c).union(*[_closure(g, N, cc) for cc in sorted(g.contra[c]) if cc in N])
        if len(S | u) <= k:
            S |= u
    for m in q["cands"]:
        x = f"X:{m}:{f}"
        if x in N:
            u = {x} | {v for v in g.adj[x] if v in N}
            if len(S | u) <= k:
                S |= u
    return S


def eps_non_atomic(g, q, k, units):
    S = {f"M:{m}" for m in q["cands"]}
    seq = []
    for s in sorted([u for u in units if u["kind"] == "support"], key=lambda u: (-u["value"], u["cand"])):
        m, f = s["cand"], q["cond"]
        seq += [f"C:{m}:{f}", f"K:{m}:{f}", f"Q:{m}:{f}", f"E:{m}:{f}", "P:snapshot", f"D:extract:{f}"]
        for u in units:
            if u["kind"] == "contradiction" and u["cand"] == m:
                seq += sorted(u["nodes"] - s["nodes"])
    for u in units:
        if u["kind"] == "exclusion":
            seq += [f"X:{u['cand']}:{q['cond']}", "P:snapshot", f"D:lookup:{q['cond']}"]
    for n in seq:
        if len(S) >= k:
            break
        S.add(n)
    return S


def answer_oracle_size(g, q, units, ref):
    """Smallest node set the independent auditor accepts: every candidate's support or exclusion
    unit, plus the contradiction units of the answer-determining claims."""
    need = [u for u in units if u["kind"] in ("support", "exclusion")]
    if q["op"] == "argmax":
        det = set(ref["used"])
    else:
        det = set(ref["used"])
    need += [u for u in units if u["kind"] == "contradiction" and u["parent"] in det]
    return len(justification(need) | {f"M:{m}" for m in q["cands"]})


def main(cfg_path, seed):
    cfg = json.load(open(cfg_path))
    sha = sha256(cfg["data"])
    assert sha == cfg["sha256"], "snapshot checksum mismatch"
    df = load_table(cfg["data"])
    funcs = functionals(df)
    g = build_graph(df, funcs, cfg["target"], cfg.get("snapshot_id", "QMOF"), sha, seed, cfg["contra_ev"])
    meta = json.load(open(os.path.join(cfg["out"], f"meta_seed_{seed}.json")))
    assert len(g.ntype) == meta["n_nodes"] and g.meta["n_contradictions"] == meta["n_contradictions"], \
        ("graph differs from released run", len(g.ntype), g.meta["n_contradictions"])
    conds = [f for f in cfg["conditions"] if f in funcs]
    qs = make_queries(df["qmof_id"].astype(str).tolist(), conds, cfg["n_queries"], cfg["n_candidates"], seed, cfg["threshold"])
    assert qs == json.load(open(os.path.join(cfg["out"], f"queries_seed_{seed}.json"))), "queries differ"
    out = os.path.join("results", "review"); os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"seed_{seed}.csv")
    fh, w, t0 = open(path, "w", newline=""), None, time.time()
    for q in qs:
        units = audit_units(g, q)
        ref = conservative(g, q, set(g.ntype))
        N = neighbourhood(g, q)
        ora = answer_oracle_size(g, q, units, ref)
        J = len(justification(units))
        for frac in cfg["budgets"]:
            k = budget(q, N, frac)
            S_eps = eps(g, q, k, units=units)
            cert = certificate(units, S_eps)
            for name, S in (("EPS", S_eps), ("Value-ranked closure", value_ranked_closure(g, q, N, k)),
                            ("EPS (non-atomic)", eps_non_atomic(g, q, k, units))):
                assert len(S) <= k
                row = dict(seed=seed, qid=q["qid"], op=q["op"], cond=q["cond"], budget=frac, k=k, N=len(N), J=J,
                           answer_oracle=ora, oracle_feasible=int(ora <= k), method=name,
                           cert_entries=len(cert["units"]), cert_chars=len(json.dumps(cert)),
                           contested_ref=int(bool(ref["contested"])), **evaluate(g, q, S, units, ref))
                if w is None:
                    w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader()
                w.writerow(row)
    fh.close()
    print(f"seed {seed}: {time.time() - t0:.0f}s -> {path}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))

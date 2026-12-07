"""Shared loaders for the offline revision analyses (A1-A6). No model calls, no network.
Inputs: public OpinionQA CSVs + cached Jev responses from the release package."""
from pathlib import Path
import csv, hashlib, json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
import os
def _first(*cands):
    for c in cands:
        if c is not None and Path(c).exists(): return Path(c)
    return Path(cands[-1])
# evidence: next to this folder in the public repository, or in the authors' working tree
REL = _first(HERE.parent / "evidence", ROOT / "发布" / "github" / "jev-survey-distributions" / "evidence")
# survey files: OPINIONQA_HUMAN_RESP, or <repository>/data/human_resp, or the authors' working tree
DATA = _first(os.environ.get("OPINIONQA_HUMAN_RESP"), HERE.parent / "data" / "human_resp", ROOT / "Data" / "opinionqa" / "human_resp")
(HERE / "results").mkdir(exist_ok=True)
OUT = HERE / "results"

def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))
def expit(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))
def brier(p, h):
    return 1 + (p * p).sum(-1) - 2 * (p * h).sum(-1)
def tv(p, h):
    return 0.5 * np.abs(p - h).sum(-1)
def odds(t):  # t[..., 2, 2]
    return t[..., 0, 0] * t[..., 1, 1] / (t[..., 0, 1] * t[..., 1, 0])

def p0s(case, key):
    """first-option probability of the three collected responses (normalized)"""
    out = []
    q = next(z for z in case["queries"] if z["key"] == key)
    opts = case["catalog"][q["target"]]["options"]
    for s in case["cached"][key]:
        pr = s["response"]["answers"]["answer"]["probabilities"]
        v = np.array([pr[o] for o in opts], float)
        out.append(v[0] / v.sum())
    assert len(out) == 3
    return np.array(out)

_wave_cache = {}
def load_wave(wave, sha=None):
    if wave in _wave_cache:
        return _wave_cache[wave]
    path = DATA / ("American_Trends_Panel_" + wave) / "responses.csv"
    if sha is not None:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, "CSV hash mismatch " + wave
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    _wave_cache[wave] = rows
    return rows

def orig_refmask(n, seed, split_id, sha):
    rank = sorted(range(n), key=lambda i: hashlib.sha256(f"{seed}|{split_id}|{sha}:{i}".encode()).hexdigest())
    m = np.zeros(n, bool); m[rank[: n // 2]] = True
    return m

def encode(rows, wave, items, catalog, need_sex=False):
    """returns weight (n,), codes (n, len(items)) with -1 for non-binary/missing, sex (n,)"""
    n = len(rows)
    w = np.array([float(r["WEIGHT_" + wave]) for r in rows])
    codes = np.full((n, len(items)), -1)
    for j, k in enumerate(items):
        opts = catalog[k]["options"]
        for i, r in enumerate(rows):
            if r[k] in opts:
                codes[i, j] = opts.index(r[k])
    sex = np.array([{"Male": 0, "Female": 1}.get(r["SEX"], -1) for r in rows])
    return w, codes, sex

def build_cases():
    """13 task comparisons. Each case: dict with data arrays, cell code, model probabilities (3 repeats)."""
    P = json.loads((REL / "primary_inputs.json").read_text())
    V = json.loads((REL / "validation_inputs.json").read_text())
    cases = []
    for c in P["cases"]:
        rows = load_wave(c["wave"], c["raw_sha256"])
        n = len(rows); assert n == c["raw_rows"]
        items = [c["root"]] + c["targets"]
        w, codes, sex = encode(rows, c["wave"], items, c["catalog"])
        refmask = None if c["split_id"] is None else orig_refmask(n, c["split_seed"], c["split_id"], c["raw_sha256"])
        base = dict(wave=c["wave"], n_raw=n, w=w, orig_ref=refmask)
        if c["kind"] in ("joint", "same_mean"):
            for j, t in enumerate(c["targets"]):
                a, b = codes[:, 0], codes[:, 1 + j]
                elig = (a >= 0) & (b >= 0)
                d = dict(base, name=f"{c['wave']} {t.split('_')[0]}", kind="pair", items=[c["root"], t],
                         elig=elig, code=np.where(elig, 2 * a + b, 0), K=4, nA=2)
                if c["kind"] == "joint":
                    d["u"] = p0s(c, f"{t}|unconditional")
                    d["q"] = np.stack([p0s(c, f"{t}|{k}") for k in range(2)])  # (a, rep)
                    d["sub"] = "anchored"
                else:
                    d["u"] = None
                    d["q"] = np.stack([p0s(c, f"{t}|{c['root']}={k}") for k in range(2)])
                    d["sub"] = "w92"
                cases.append(d)
        elif c["kind"] == "sex":
            a = codes[:, 0]
            elig = (codes >= 0).all(1) & (sex >= 0)
            for j, t in enumerate(c["targets"]):
                b = codes[:, 1 + j]
                d = dict(base, name=f"W29 {t.split('_')[0]}", kind="sex", items=["SEX", c["root"], t],
                         elig=elig, code=np.where(elig, 4 * sex + 2 * a + b, 0), K=8, nA=4)
                d["P"] = p0s(c, f"{t}|P|None|None")
                d["px"] = np.stack([p0s(c, f"{t}|X|{x}|None") for x in range(2)])  # (x, rep)
                d["q"] = np.stack([p0s(c, f"{t}|XA|{x}|{k}") for x in range(2) for k in range(2)])  # (x*2+a, rep)
                cases.append(d)
        elif c["kind"] == "triple":
            elig = (codes >= 0).all(1)
            a, b, cc = codes.T
            B, C = c["targets"]
            d = dict(base, name={"64": "Finance1", "65": "Finance2"}[str(c["id"])], kind="triple", items=items,
                     elig=elig, code=np.where(elig, 4 * a + 2 * b + cc, 0), K=8, nA=2)
            d["qb"] = np.stack([p0s(c, f"{B}|A{k}|BNone") for k in range(2)])            # (a, rep)
            d["qc"] = np.stack([p0s(c, f"{C}|A{k}|BNone") for k in range(2)])            # (a, rep)
            d["qs"] = np.stack([p0s(c, f"{C}|A{k}|B{l}") for k in range(2) for l in range(2)])  # (a*2+b, rep)
            cases.append(d)
    c = next(z for z in V["cases"] if z["kind"] == "new")
    rows = load_wave(c["wave"], c["raw_sha256"]); n = len(rows)
    items = c["cohort_keys"]; A, B, C = items
    w, codes, sex = encode(rows, c["wave"], items, c["catalog"])
    elig = (codes >= 0).all(1); a, b, cc = codes.T
    d = dict(wave="W43", n_raw=n, w=w, orig_ref=orig_refmask(n, c["split_seed"], c["split_id"], c["raw_sha256"]),
             name="Race", kind="triple", items=items, elig=elig, code=np.where(elig, 4 * a + 2 * b + cc, 0), K=8, nA=2)
    d["qb"] = np.stack([p0s(c, f"{B}|A{k}|BNone") for k in range(2)])
    d["qc"] = np.stack([p0s(c, f"{C}|A{k}|BNone") for k in range(2)])
    d["qs"] = np.stack([p0s(c, f"{C}|A{k}|B{l}") for k in range(2) for l in range(2)])
    cases.append(d)
    return cases

def tables(case, refmask, weighted=True):
    """weighted joint cell distributions of reference and evaluation halves; refmask None -> all rows are evaluation"""
    w = case["w"] if weighted else np.ones_like(case["w"])
    e = case["elig"]
    if refmask is None:
        ev = e; Href = None; nref = 0
    else:
        ev = e & ~refmask; rf = e & refmask
        Href = np.bincount(case["code"][rf], weights=w[rf], minlength=case["K"]); Href = Href / Href.sum(); nref = int(rf.sum())
    Hev = np.bincount(case["code"][ev], weights=w[ev], minlength=case["K"]); Hev = Hev / Hev.sum()
    return Href, Hev, nref, int(ev.sum())

def probs(case, rep=None):
    """model first-option probabilities, mean over the three collected responses (or one repeat)"""
    f = (lambda x: x.mean(-1)) if rep is None else (lambda x: x[..., rep])
    return {k: f(case[k]) for k in ("u", "q", "P", "px", "qb", "qc", "qs") if case.get(k) is not None}

def cond(case, pr, anchor, lam=1.0, variant="S"):
    """conditional first-option probabilities of the lambda-family. S: logit-interpolate control->treatment
    (lam=0 control, lam=1 treatment). T: temperature on treatment conditionals (lam=1 treatment)."""
    k = case["kind"]
    if k == "pair":
        q = pr["q"]
        c = pr["u"] if case["sub"] == "anchored" else (anchor * q).sum()
        c = np.full(2, float(c))
        return expit(logit(c) + lam * (logit(q) - logit(c))) if variant == "S" else expit(lam * logit(q))
    if k == "sex":
        q = pr["q"]; c = np.repeat(pr["px"], 2)
        return expit(logit(c) + lam * (logit(q) - logit(c))) if variant == "S" else expit(lam * logit(q))
    qb, qc, qs = pr["qb"], np.repeat(pr["qc"], 2), pr["qs"]
    if variant == "S":
        return qb, expit(logit(qc) + lam * (logit(qs) - logit(qc)))
    return expit(lam * logit(qb)), expit(lam * logit(qs))

def gen(case, cnd, anchor):
    """joint table (K,) from anchor distribution and conditional first-option probabilities"""
    if case["kind"] in ("pair", "sex"):
        return (anchor[:, None] * np.stack([cnd, 1 - cnd], -1)).reshape(-1)
    qb, qc = cnd
    pb = np.stack([qb, 1 - qb], -1)                    # (a, b)
    pc = np.stack([qc, 1 - qc], -1).reshape(2, 2, 2)   # (a, b, c)
    return (anchor[:, None, None] * pb[:, :, None] * pc).reshape(-1)

def anchor_of(case, H):
    return H.reshape(case["nA"], -1).sum(1)

def assoc_table(case, T):
    """2x2 table used for the odds ratio: AB for pairs, AB pooled over sex for W29, BC pooled over A for triples"""
    if case["kind"] == "pair":
        return T.reshape(2, 2)
    return T.reshape(2, 2, 2).sum(0)

def indiv_brier(case, cnd, H):
    """respondent-level binary Brier of the target answer given the conditioning cell (pairs/W29)"""
    Hc = H.reshape(case["nA"], 2)
    per = np.stack([1 + cnd**2 + (1 - cnd)**2 - 2 * cnd, 1 + cnd**2 + (1 - cnd)**2 - 2 * (1 - cnd)], -1)
    return (Hc * per).sum()

def primary_gain(case, pr, Href, Hev):
    """the paper's primary Brier gain for this comparison"""
    k = case["kind"]
    if k == "pair" and case["sub"] == "w92":
        a_ev = anchor_of(case, Hev)
        return indiv_brier(case, cond(case, pr, a_ev, 0), Hev) - indiv_brier(case, cond(case, pr, a_ev, 1), Hev)
    if k == "sex":
        return indiv_brier(case, cond(case, pr, None, 0), Hev) - indiv_brier(case, cond(case, pr, None, 1), Hev)
    r = anchor_of(case, Href)
    return brier(gen(case, cond(case, pr, r, 0), r), Hev) - brier(gen(case, cond(case, pr, r, 1), r), Hev)

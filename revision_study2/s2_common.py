"""Study 2 (pre-specified random sample): shared paths, survey loading and small numerical helpers.
Standard library + NumPy only."""
from pathlib import Path
import ast, csv, hashlib, json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / "Data" / "opinionqa" / "human_resp"
DESIGN = HERE / "design"
RUNS = HERE / "runs"
RESULTS = HERE / "results"
NONSUBSTANTIVE = {"Refused"}

def read_json(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def write_json(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(obj): return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()

def waves():
    return sorted((d.name.split("_")[-1] for d in DATA.iterdir() if d.name.startswith("American_Trends_Panel_W")), key=lambda w: int(w[1:]))
def wave_dir(w): return DATA / ("American_Trends_Panel_" + w)

_cache = {}
def load_rows(w):
    if w not in _cache:
        with (wave_dir(w) / "responses.csv").open(encoding="utf-8-sig", newline="") as f:
            _cache[w] = list(csv.DictReader(f))
    return _cache[w]

def catalog(w):
    """item -> {question, options}; options are the substantive answer options in questionnaire order"""
    out = {}
    with (wave_dir(w) / "info.csv").open(encoding="utf-8-sig", newline="") as f:
        for q in csv.DictReader(f):
            refs = [str(o) for o in ast.literal_eval(q["references"])]
            opts = [o for o in refs if o not in NONSUBSTANTIVE]
            out[q["key"]] = dict(question=" ".join(q["question"].split()), options=opts)
    return out

_memo = {}
def weights(w):
    if ("w", w) not in _memo: _memo[("w", w)] = np.array([float(r["WEIGHT_" + w]) for r in load_rows(w)])
    return _memo[("w", w)]

def codes(w, item, options):
    """option index per respondent; -1 when not asked, refused or outside the listed options"""
    key = ("c", w, item, tuple(options))
    if key not in _memo:
        idx = {o: i for i, o in enumerate(options)}
        _memo[key] = np.array([idx.get(r[item], -1) for r in load_rows(w)])
    return _memo[key]

def split_mask(w, n, seed):
    """reference half (True) by hash rank of the raw row index; fixed before any model request"""
    key = ("s", w, n, seed)
    if key not in _memo:
        rank = sorted(range(n), key=lambda i: hashlib.sha256(f"{seed}|study2|{w}|{i}".encode()).hexdigest())
        m = np.zeros(n, bool); m[rank[: n // 2]] = True; _memo[key] = m
    return _memo[key]

def joint(code_list, shape, w, mask):
    """weighted joint distribution over the given item codes for respondents in mask (all codes >= 0)"""
    flat = np.zeros(mask.sum(), int)
    for c, k in zip(code_list, shape):
        flat = flat * k + c[mask]
    t = np.bincount(flat, weights=w[mask], minlength=int(np.prod(shape))).astype(float)
    return (t / t.sum()).reshape(shape)

P_CLIP = 0.005   # half the rounding unit of the coarsest interface (Jev returns two decimals); used for every model
def logit(p):
    p = np.clip(np.asarray(p, float), P_CLIP, 1 - P_CLIP); return np.log(p / (1 - p))
def expit(x): return 1 / (1 + np.exp(-np.asarray(x, float)))
def tv(p, q): return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())
def l2(p, q): return float(((np.asarray(p) - np.asarray(q)) ** 2).sum())
def log_or(t):
    t = np.clip(np.asarray(t, float), 1e-9, None); return float(np.log(t[0, 0] * t[1, 1] / (t[0, 1] * t[1, 0])))

"""Sampling frame and seeded random sample of survey tasks for Study 2.
Everything here uses only item metadata, answer availability and cell counts. No model output is read.
Run:  python3 s2_frame.py            (writes design/frame.json and design/sample.json)"""
import itertools, sys
from s2_common import *

RULES = dict(
    seed=20261207,
    binary=dict(n_options=2, min_answered=1000, min_option_share=0.10),
    multicategory=dict(min_options=3, max_options=5, min_answered=1000, min_option_share=0.05),
    pair=dict(min_complete=1000, min_cell_count_binary=25),
    triple=dict(min_complete=1000, min_pairwise_cell_count=25),
    per_wave_quota=dict(triples=3, binary_pairs=8, multicategory_pairs=3),
    targets=dict(triples=36, binary_pairs=100, multicategory_pairs=30),
    disjoint_items=True,
    substudy=dict(prompt_variant_pairs=24, repeat_pairs=12),
)

def build_frame():
    excluded = set(read_json(DESIGN / "excluded_items.json")["items"])
    frame = {}
    for w in waves():
        cat = catalog(w); wt = weights(w); items = {}
        for k, q in cat.items():
            if k in excluded or k not in load_rows(w)[0]: continue
            n_opt = len(q["options"])
            kind = "binary" if n_opt == 2 else ("multi" if 3 <= n_opt <= 5 else None)
            if kind is None: continue
            c = codes(w, k, q["options"]); ok = c >= 0
            rule = RULES["binary"] if kind == "binary" else RULES["multicategory"]
            if ok.sum() < rule["min_answered"]: continue
            share = np.bincount(c[ok], weights=wt[ok], minlength=n_opt); share = share / share.sum()
            if share.min() < rule["min_option_share"]: continue
            items[k] = dict(kind=kind, n_answered=int(ok.sum()), weighted_shares=[round(float(s), 4) for s in share])
        frame[w] = items
    return frame

def pair_ok(w, a, b, cat, binary):
    ca, cb = codes(w, a, cat[a]["options"]), codes(w, b, cat[b]["options"]); m = (ca >= 0) & (cb >= 0)
    if m.sum() < RULES["pair"]["min_complete"]: return False
    if binary:
        cnt = np.bincount(2 * ca[m] + cb[m], minlength=4)
        return bool(cnt.min() >= RULES["pair"]["min_cell_count_binary"])
    return True

def triple_ok(w, t, cat):
    cs = [codes(w, k, cat[k]["options"]) for k in t]; m = (cs[0] >= 0) & (cs[1] >= 0) & (cs[2] >= 0)
    if m.sum() < RULES["triple"]["min_complete"]: return False
    for i, j in ((0, 1), (0, 2), (1, 2)):
        if np.bincount(2 * cs[i][m] + cs[j][m], minlength=4).min() < RULES["triple"]["min_pairwise_cell_count"]: return False
    return True

def draw(frame):
    rng = np.random.default_rng(RULES["seed"])
    quota, target = RULES["per_wave_quota"], RULES["targets"]
    wave_order = [str(x) for x in rng.permutation(waves())]
    used = {w: set() for w in frame}; units = []
    # candidate streams per wave, each a seeded random order; items are used at most once across all units
    def stream(w, kind):
        cat = catalog(w)
        b = sorted(k for k, v in frame[w].items() if v["kind"] == "binary"); m = sorted(k for k, v in frame[w].items() if v["kind"] == "multi")
        if kind == "triples":
            cand = list(itertools.combinations(b, 3))
        elif kind == "binary_pairs":
            cand = list(itertools.combinations(b, 2))
        else:  # at least one multicategory item
            cand = [c for c in itertools.combinations(sorted(b + m), 2) if any(frame[w][x]["kind"] == "multi" for x in c)]
        order = rng.permutation(len(cand))
        for i in order:
            c = cand[int(i)]
            if any(x in used[w] for x in c): continue
            ok = triple_ok(w, c, cat) if kind == "triples" else pair_ok(w, c[0], c[1], cat, kind == "binary_pairs")
            if ok:
                c = [c[int(j)] for j in rng.permutation(len(c))]      # random role order (A, B[, C])
                used[w].update(c); yield c
    for kind in ("triples", "binary_pairs", "multicategory_pairs"):
        gens = {w: stream(w, kind) for w in wave_order}; count = {w: 0 for w in wave_order}; alive = set(wave_order); total = 0
        # round robin over waves in the seeded order; each wave capped by its quota, shortfalls are simply not replaced
        while total < target[kind] and alive:
            for w in wave_order:
                if w not in alive or total >= target[kind]: continue
                if count[w] >= quota[kind]: alive.discard(w); continue
                c = next(gens[w], None)
                if c is None: alive.discard(w); continue
                count[w] += 1; total += 1
                units.append(dict(id=f"{kind[0].upper()}{len([u for u in units if u['kind']==kind])+1:03d}", kind=kind, wave=w, items=c))
    # substudies: seeded random subsets of the sampled binary pairs
    bp = [u["id"] for u in units if u["kind"] == "binary_pairs"]
    perm = [bp[int(i)] for i in rng.permutation(len(bp))]
    sub = dict(prompt_variant_pairs=sorted(perm[: RULES["substudy"]["prompt_variant_pairs"]]),
               repeat_pairs=sorted(perm[: RULES["substudy"]["repeat_pairs"]]))
    return units, sub

if __name__ == "__main__":
    frame = build_frame()
    write_json(DESIGN / "frame.json", dict(rules=RULES, excluded_items_sha256=sha_file(DESIGN / "excluded_items.json"),
                                           raw_sha256={w: sha_file(wave_dir(w) / "responses.csv") for w in waves()}, items=frame))
    units, sub = draw(frame)
    for u in units:
        cat = catalog(u["wave"]); u["catalog"] = {k: cat[k] for k in u["items"]}
        cs = [codes(u["wave"], k, cat[k]["options"]) for k in u["items"]]
        u["n_complete"] = int(np.all([c >= 0 for c in cs], axis=0).sum())
    write_json(DESIGN / "sample.json", dict(rules=RULES, frame_sha256=sha_file(DESIGN / "frame.json"), units=units, substudy=sub))
    import collections
    print("eligible items per wave (binary/multi):", {w: (sum(v["kind"] == "binary" for v in it.values()), sum(v["kind"] == "multi" for v in it.values())) for w, it in frame.items()})
    print("units:", dict(collections.Counter(u["kind"] for u in units)))
    print("per wave:", {w: dict(collections.Counter(u["kind"][0] for u in units if u["wave"] == w)) for w in waves()})
    print("sample sha256:", sha_file(DESIGN / "sample.json"))

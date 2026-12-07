"""A1 check: which noise floor? Jev's TV is scored against the evaluation half (n_ev people), anchor from the reference half.
(a) oracle floor: a generator with the true conditional table (full-sample table treated as truth), anchor from an independent
    reference-size sample, scored against an independent evaluation-size sample. This is what a perfect model would score.
(b) split-half: an independent human sample of reference size scored against the evaluation-size sample (= full linked-data baseline).
Samples are respondent bootstraps from the full eligible cohort with survey weights."""
from common import *
B = 4000; rng = np.random.default_rng(20261207); cases = build_cases(); out = {}
print(f"{'case':14s} n_ref n_ev | (a) oracle TV mean q95 q99 | (b) split-half mean q95 | ratio b/a | Jev ctrl trt (orig split) | P(oracle>=Jev trt) P(split>=Jev trt)")
for c in cases:
    e = np.flatnonzero(c["elig"]); w = c["w"][e]; code = c["code"][e]; K = c["K"]
    Hfull = np.bincount(code, weights=w, minlength=K); Hfull /= Hfull.sum()
    condfull = Hfull.reshape(c["nA"], -1) / Hfull.reshape(c["nA"], -1).sum(1, keepdims=True)
    if c["orig_ref"] is None:
        nr = ne = len(e) // 2
    else:
        nr = int((c["elig"] & c["orig_ref"]).sum()); ne = int((c["elig"] & ~c["orig_ref"]).sum())
    a_tv, b_tv = [], []
    for _ in range(B):
        ir = rng.integers(0, len(e), nr); ie = rng.integers(0, len(e), ne)
        Hr = np.bincount(code[ir], weights=w[ir], minlength=K); Hr /= Hr.sum()
        He = np.bincount(code[ie], weights=w[ie], minlength=K); He /= He.sum()
        oracle = (anchor_of(c, Hr)[:, None] * condfull).reshape(-1)
        a_tv.append(tv(oracle, He)); b_tv.append(tv(Hr, He))
    a_tv, b_tv = np.array(a_tv), np.array(b_tv)
    S = json.loads((OUT / "a1_a4_splits.json").read_text())[c["name"]]
    jc, jt = (S["orig"]["tv_ctrl"], S["orig"]["tv_trt"]) if "orig" in S else (S["tv_ctrl"]["mean"], S["tv_trt"]["mean"])
    out[c["name"]] = dict(n_ref=nr, n_ev=ne, oracle=dict(mean=float(a_tv.mean()), q95=float(np.quantile(a_tv, .95)), q99=float(np.quantile(a_tv, .99))),
                          split_half=dict(mean=float(b_tv.mean()), q95=float(np.quantile(b_tv, .95))), jev_tv_control=jc, jev_tv_treatment=jt,
                          p_oracle_ge_jev_trt=float((a_tv >= jt).mean()), p_split_ge_jev_trt=float((b_tv >= jt).mean()))
    print(f"{c['name']:14s} {nr:5d} {ne:5d} | {100*a_tv.mean():4.1f} {100*np.quantile(a_tv,.95):4.1f} {100*np.quantile(a_tv,.99):4.1f} | {100*b_tv.mean():4.1f} {100*np.quantile(b_tv,.95):4.1f} | "
          f"{b_tv.mean()/a_tv.mean():.2f} | {100*jc:5.1f} {100*jt:5.1f} | {(a_tv>=jt).mean():.4f} {(b_tv>=jt).mean():.4f}")
(OUT / "a1b_floor_check.json").write_text(json.dumps(out, indent=1))

"""End-to-end test of the Study 2 pipeline. Uses a temporary sandbox with synthetic survey data and a local mock
server; it never touches the real design, runs or results and makes no external request.
  python3 s2_test.py
Checks: (1) a perfectly coherent oracle model gives zero incoherence and floor-level error, (2) an over-confident,
noisy model is detected as such, (3) the runner resumes, retries, enforces the frozen design and never stores the key,
(4) the adapters for the other request styles reach the same numbers."""
import http.server, json, os, shutil, subprocess, sys, tempfile, threading
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
KEY = "testkey-0123456789"

def synth(root):
    rng = np.random.default_rng(7)
    for wave in ("W29", "W41", "W92"):
        n = 4000; z = rng.normal(size=n); z2 = rng.normal(size=n); d = root / "Data" / "opinionqa" / "human_resp" / f"American_Trends_Panel_{wave}"; d.mkdir(parents=True)
        form = rng.integers(1, 3, n); w = np.exp(rng.normal(0, .5, n)); cols = {}; info = []
        for j in range(18):                                   # binary items; 0-3 only on Form 1, 4-7 only on Form 2
            key = f"BIN{j:02d}_{wave}"; a, b, c = rng.normal(0, .7), rng.normal(0, 1.2), rng.normal(0, .6)
            p = 1 / (1 + np.exp(-(a + b * z + c * z2))); y = np.where(rng.random(n) < p, "Yes, option one", "No, option two").astype(object)
            y[rng.random(n) < .03] = "Refused"
            if j < 4: y[form == 2] = ""
            elif j < 8: y[form == 1] = ""
            cols[key] = y; info.append((key, f"Synthetic binary question {j} of wave {wave}: which applies to you?", ["Yes, option one", "No, option two", "Refused"]))
        for j in range(8):                                    # multi-category items
            key = f"MUL{j:02d}_{wave}"; k = 3 + j % 3; opts = [f"Level {i + 1} of {k}" for i in range(k)]
            s = rng.normal(0, 1) * z + rng.normal(0, .5) * z2 + rng.normal(size=n); cut = np.quantile(s, np.linspace(0, 1, k + 1)[1:-1])
            y = np.array(opts, dtype=object)[np.searchsorted(cut, s)]; y[rng.random(n) < .03] = "Refused"
            cols[key] = y; info.append((key, f"Synthetic graded question {j} of wave {wave}: how much do you agree?", opts + ["Refused"]))
        import csv
        with (d / "info.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f); wr.writerow(["", "key", "option_mapping", "question", "references", "option_ordinal"])
            for i, (k, q, refs) in enumerate(info): wr.writerow([i, k, "{}", q, repr(refs), "[]"])
        with (d / "responses.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f); keys = list(cols); wr.writerow(["QKEY", "SEX", f"FORM_{wave}", f"WEIGHT_{wave}"] + keys)
            for i in range(n): wr.writerow([i, "Male" if i % 2 else "Female", f"Form {form[i]}", f"{w[i]:.6f}"] + [cols[k][i] for k in keys])

def outer():
    box = Path(tempfile.mkdtemp(prefix="s2_test_")); work = box / "work" / "revision_study2"; (work / "design").mkdir(parents=True)
    for f in HERE.glob("s2_*.py"): shutil.copy(f, work / f.name)
    shutil.copy(HERE / "design" / "field_periods.json", work / "design" / "field_periods.json")
    (work / "PROTOCOL.md").write_text("test protocol\n"); (work / "design" / "excluded_items.json").write_text(json.dumps(dict(items=["BIN17_W92"])))
    synth(box)
    try:
        r = subprocess.run([sys.executable, str(work / "s2_test.py"), "--inside"], cwd=work)
    finally:
        shutil.rmtree(box, ignore_errors=True)
    sys.exit(r.returncode)

def inside():
    sys.path.insert(0, str(HERE))
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=HERE, check=True, capture_output=True, text=True).stdout
    print(run("s2_frame.py").strip().splitlines()[1]); print(run("s2_requests.py").strip().splitlines()[0])
    from s2_common import DESIGN, RUNS, read_json, write_json, digest
    import s2_run, s2_analyze
    sample = read_json(DESIGN / "sample.json"); units = {u["id"]: u for u in sample["units"]}
    assert not any("BIN17_W92" in u["items"] for u in sample["units"]), "excluded item was sampled"
    assert len({x for u in sample["units"] for x in u["items"]}) == sum(len(u["items"]) for u in sample["units"]), "items reused across units"
    reqs = read_json(DESIGN / "requests.json")["requests"]; lookup = {digest(r["payload"]): r for r in reqs}; humans = {}
    noise = np.random.default_rng(11); seen_fail = set(); stats = dict(calls=0, unauth=0)

    def truth(r, mode):
        u = units[r["unit"]]
        if r["unit"] not in humans: humans[r["unit"]] = s2_analyze.Human(u).full
        T = humans[r["unit"]]; idx = [slice(None)] * T.ndim
        for item, v in r["given"]: idx[u["items"].index(item)] = v
        sub = T[tuple(idx)]; axes = [x for x in u["items"] if x not in [g[0] for g in r["given"]]]
        p = sub.sum(tuple(a for a, x in enumerate(axes) if x != r["target"])); p = p / p.sum()
        if mode == "noisy":
            if r["given"]: p = p ** 2 / (p ** 2).sum()                        # conditional predictions twice as extreme on the logit scale
            p = np.clip(p + noise.normal(0, .01, len(p)), .005, None); p = np.round(p / p.sum(), 2); p = p / p.sum()
        return dict(zip(r["options"], [float(x) for x in p]))

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            b = json.dumps(dict(version="mock", path=self.path)).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); mode = self.path.split("/")[1]; stats["calls"] += 1
            def send(code, obj):
                b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            if mode in ("lp1", "lp2"):                                           # token log-probability endpoint, two response formats
                top = {"A": float(np.log(.70)), " B": float(np.log(.20)), "B": float(np.log(.05)), " the": float(np.log(.05))}
                lp = dict(top_logprobs=[top]) if mode == "lp1" else dict(content=[dict(token="A", logprob=top["A"], top_logprobs=[dict(token=t, logprob=v) for t, v in top.items()])])
                return send(200, dict(choices=[dict(text="A", logprobs=lp)]))
            if mode == "probe":
                opts = list(body["questions"]["answer"]["criteria"]); stats["probe"] = stats.get("probe", 0) + 1
                return send(200, dict(model=body.get("model"), answers=dict(answer=dict(type="choice", probabilities={o: 1 / len(opts) for o in opts}))))
            if mode == "noisy" and self.headers.get("Authorization") != "Bearer " + KEY:
                stats["unauth"] += 1; return send(401, dict(error="unauthorized"))
            model = body.pop("model", None)
            if isinstance(body["state"], str): body["state"] = json.loads(body["state"])
            crit = body["questions"]["answer"]["criteria"]; body["questions"]["answer"]["criteria"] = {o: None for o in crit}
            r = lookup.get(digest(body))
            if r is None: return send(400, dict(error="unknown request"))
            if mode == "noisy" and hash(r["id"]) % 41 == 0 and r["id"] not in seen_fail:
                seen_fail.add(r["id"]); return send(503, dict(error="try again"))
            p = truth(r, mode); wrap = dict(type="choice", choice=max(p, key=p.get), confidence=max(p.values()), probabilities=p)
            send(200, dict(model=model, answers=dict(answer=wrap)) if mode != "flat" else dict(results=[dict(name="answer", **wrap)]))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); port = srv.server_address[1]; threading.Thread(target=srv.serve_forever, daemon=True).start()
    (HERE / "key.txt").write_text(KEY + "\n"); base = f"http://127.0.0.1:{port}"
    write_json(HERE / "models.json", {
        "oracle": dict(backend="systemone", base_url=base + "/oracle", model=None, criteria_style="null_dict", state_style="json", deterministic=True, info_paths=["/v1/version"], revision="mock@0", runtime="mock runtime"),
        "oracle-alt": dict(backend="systemone", base_url=base + "/flat", model="m", criteria_style="list", state_style="string", deterministic=True),
        "noisy": dict(backend="systemone", base_url=base + "/noisy", model="mock-1.0", require_model_echo=True, key_file=str(HERE / "key.txt"), criteria_style="null_dict", state_style="json", deterministic=False)})
    os.environ["S2_RETRY_SLEEP"] = "0"
    for text in (KEY, "\ufeff" + KEY + "\n", "# note\n\nTYPESAFE_API_KEY=" + KEY, 'export TYPESAFE_API_KEY="' + KEY + '"', "api_key: '" + KEY + "'", "Bearer " + KEY, "  " + KEY + "  \nsecond line"):
        assert s2_run.clean_key(text) == KEY, "key file format: " + repr(text.replace(KEY, "K"))
    assert s2_run.clean_key("abcDEF==") == "abcDEF==" and s2_run.clean_key("\n \n") is None
    rep = s2_run.key_report(dict(key_env="S2_NO_SUCH_VARIABLE", key_file=str(HERE / "key.txt")))
    assert rep["key_found"] and rep["key_length"] == len(KEY) and KEY not in json.dumps(rep), "key report"
    assert s2_run.key_report(dict(key_file=str(HERE / "missing.txt")))["key_file_exists"] is False
    for mode in ("lp1", "lp2"):
        p, _, meta = s2_run.ask_logprob(dict(base_url=base + "/" + mode, model="x"), reqs[0]["payload"], reqs[0]["options"], None)
        assert abs(p[0] - .70 / .95) < 1e-9 and abs(p[1] - .25 / .95) < 1e-9 and meta["letters_outside_top_k"] == [], "token log-probability readout"
    cfgs = read_json(HERE / "models.json"); cfgs["probe"] = dict(backend="systemone", base_url=base + "/probe", model="p", info_paths=["/v1/version"]); write_json(HERE / "models.json", cfgs); s2_run.probe("probe")
    pr = read_json(RUNS / "probe" / "probe.json")
    assert stats["probe"] == 4 and pr["max_abs_difference"] == 0 and abs(pr["card"]["Clubs"] - .25) < 1e-9 and pr["server_info"]["/v1/version"]["version"] == "mock", "probe record"
    try: s2_run.run("oracle", None, 0); raise AssertionError("collected without a frozen design")
    except SystemExit as e: assert "not frozen" in str(e)
    run("s2_freeze.py", "--commit=test")
    for m in ("oracle", "oracle-alt", "noisy"): s2_run.run(m, None, 0)
    before = stats["calls"]; s2_run.run("noisy", None, 0); assert stats["calls"] == before, "resume made new calls"
    st = s2_run.Store("noisy"); planned = len(s2_run.planned(read_json(HERE / "models.json")["noisy"])[1])
    assert st.n_responses() == planned and st.n_attempts() == planned + len(seen_fail) and len(seen_fail) > 0, "retry bookkeeping"
    assert stats["unauth"] == 0, "missing Authorization header"
    rc = s2_run.repeat_check("oracle"); assert rc["requests_with_two_responses"] == 30 and rc["max_abs_difference"] == 0, "determinism check of a local model"
    si = read_json(RUNS / "oracle" / "server_info.json"); assert si[0]["info"]["/v1/version"]["version"] == "mock" and si[0]["revision"] == "mock@0", "server self-report not stored"
    meta = json.loads(s2_run.Store("oracle").db.execute("SELECT meta FROM responses LIMIT 1").fetchone()[0]); assert meta["revision"] == "mock@0" and meta["runtime"] == "mock runtime", "revision not copied into responses"
    for p in RUNS.rglob("*"):
        if p.is_file(): assert KEY.encode() not in p.read_bytes(), f"key leaked into {p}"
    blob = (DESIGN / "requests.json").read_text(); (DESIGN / "requests.json").write_text(blob + " ")
    try: s2_run.run("oracle", None, 0); raise AssertionError("collected with a modified design")
    except SystemExit as e: assert "differ" in str(e)
    (DESIGN / "requests.json").write_text(blob)

    so, sa, sn = (s2_analyze.analyze(m) for m in ("oracle", "oracle-alt", "noisy"))
    for s in (so, sn): s2_analyze.show(s)
    eo, en = so["estimands"]["all"], sn["estimands"]["all"]
    zero = ["E1_marginal_error", "E4_bayes_tv", "E4_totprob_gap", "E4_own_joint_tv", "E4_logor_direction_gap", "E3_abs_logor_error", "E5_order_tv_max", "E5_triple_totprob_gap", "E5_order_tv_same_anchor"]
    for k in zero: assert eo[k]["max"] < 1e-6, f"oracle should be exactly coherent and accurate: {k}={eo[k]['max']}"
    assert eo["E4_share_range_violation"]["share"] == 0 and eo["E3_share_within_human_ci"]["share"] == 1 and eo["E3_share_same_sign"]["share"] == 1
    assert abs(eo["E3_slope_model_on_human_logor"]["slope"] - 1) < 1e-6
    assert eo["E3_detectable_share_same_sign"]["share"] == 1 and abs(eo["E3_detectable_ratio_model_to_human_logor"]["median"] - 1) < 1e-6
    assert 1.7 < en["E3_detectable_ratio_model_to_human_logor"]["median"] < 2.3
    assert eo["E2_share_above_floor_q95"]["share"] <= .15, "oracle generator should sit at the sampling floor"
    assert abs(eo["E2_tv_conditional"]["median"] - eo["E2_oracle_floor_tv"]["median"]) < .01 and abs(eo["E5_tv_sequential"]["median"] - eo["E5_oracle_floor_tv"]["median"]) < .012
    assert eo["E2_share_conditional_beats_uniform_L2"]["share"] > .9 and .75 <= eo["E7_recal_lambda"]["median"] <= 1.3
    assert eo["E6_n_equivalent_tv"]["median"] > 300, "an oracle should be worth many linked respondents"
    assert so["substudies"]["prompt_variants"]["variant_range"]["max"] < 1e-9 and so["substudies"]["identical_request_first_two_responses_max_abs_diff"]["max"] < 1e-12
    assert json.dumps(so["estimands"], sort_keys=True) == json.dumps(sa["estimands"], sort_keys=True), "adapters disagree"
    z = so["sensitivity"]; assert abs(z["primary"]["E2_tv_conditional_median"] - eo["E2_tv_conditional"]["median"]) < 1e-12
    assert so["interface"]["share_responses_with_at_most_two_decimals"] < .5 and sn["interface"]["share_responses_with_at_most_two_decimals"] > .7, "interface precision"
    zn = sn["sensitivity"]; assert abs(zn["rounded_two_decimals"]["E2_tv_conditional_median"] - zn["primary"]["E2_tv_conditional_median"]) < .01 and abs(z["rounded_two_decimals"]["E2_tv_conditional_median"] - z["primary"]["E2_tv_conditional_median"]) < .01
    lo, hi = z["alternative_splits_min_max"]["E2_tv_conditional_median"]; assert 0 < lo <= hi < .08 and z["equal_weight"]["E1_marginal_error_median"] > 0
    assert en["E4_bayes_tv"]["median"] > .02 and en["E5_order_tv_max"]["median"] > .03 and en["E3_slope_model_on_human_logor"]["slope"] > 1.6
    assert .35 <= en["E7_recal_lambda"]["median"] <= .65, f"over-confident conditionals should need lambda near 0.5, got {en['E7_recal_lambda']['median']}"
    assert en["E7_tv_after_recalibration"]["median"] < en["E2_tv_conditional"]["median"]
    assert "repeats" in sn["substudies"] and sn["substudies"]["repeats"]["sd_across_20"]["median"] > .003
    assert sn["substudies"]["prompt_variants"]["variant_range"]["median"] > 0
    srv.shutdown(); print("ALL TESTS PASSED")

if __name__ == "__main__":
    inside() if "--inside" in sys.argv else outer()

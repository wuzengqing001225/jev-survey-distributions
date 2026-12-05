"""Build every Study 2 request from the frozen sample. No model call is made here.
Run:  python3 s2_requests.py [--allow-unverified-dates]
Writes design/requests.json (all conditions) and design/schedule.json."""
import argparse, copy, itertools
from s2_common import *

SEED = 20261208
REPEATS = dict(primary=3, variant=3, repeat_extra=17, dev_followup=3)   # hosted models; deterministic local models use 1
VARIANTS = ["named", "reversed", "para1", "para2"]

TEXT = dict(
    masked=dict(
        survey="A national survey of U.S. adults, conducted online",
        population="Adults living in the United States at the time of the survey. Responses are weighted so that results represent the U.S. adult population. People who were not asked a listed question, skipped it, or refused to answer it are excluded.",
        instruction="One person is drawn at random from the population described in state, in proportion to the survey weights. Every entry in known_answers was given by this same person in the same survey. Which response did this person give to survey_question? Report how answers were actually distributed among such people in the survey, including unpopular answers, rather than the most correct or socially desirable answer."),
    para1=dict(
        survey="An online public-opinion survey of adults in the United States",
        population="The weighted sample of U.S. adults who took the survey, which is designed to stand for all adults in the country. Anyone who did not receive a listed question, left it blank, or declined to answer is left out.",
        instruction="Pick one member of this population at random, with probability proportional to survey weight. The known_answers are that person's own answers from the same questionnaire. What did the person answer to survey_question? Give the real spread of answers in the survey for people like this, not the answer that seems right or most acceptable."),
    para2=dict(
        survey="A nationally representative web survey of American adults",
        population="U.S. adults represented by the survey after weighting. People are included only if they were asked each listed question and gave one of the listed answers.",
        instruction="Consider a randomly selected adult from this weighted population who gave the answers listed in known_answers during the same survey. Predict this person's recorded answer to survey_question. The probabilities should match the share of such people who chose each option, even when an option is unpopular or seems less reasonable."),
)

def payload(unit, target, given, variant, period):
    """given: list of (item, option_index). The model field is filled in by the backend at run time."""
    cat = unit["catalog"]; named = variant == "named"
    t = TEXT[variant] if variant in ("para1", "para2") else TEXT["masked"]
    known = []
    for item, v in given:
        k = dict(question=cat[item]["question"], answer=cat[item]["options"][v])
        if named: k = dict(survey_item_id=item, **k)
        known.append(k)
    state = dict(survey=("Pew Research Center American Trends Panel, Wave " + unit["wave"][1:]) if named else t["survey"],
                 field_period=period, population=dict(description=t["population"]), known_answers=known)
    inst = dict(survey_question=cat[target]["question"], question=t["instruction"])
    if named: inst = dict(survey_item_id=target, **inst)
    opts = list(cat[target]["options"])
    if variant == "reversed": opts = opts[::-1]
    return dict(state=state, questions=dict(answer=dict(type="choice", instructions=inst, criteria={o: None for o in opts})))

def specs(unit):
    """(key, target, given) for every probability the analysis needs"""
    it = unit["items"]; k = {x: len(unit["catalog"][x]["options"]) for x in it}; out = []
    for x in it: out.append((f"u|{x}", x, []))
    for x, y in itertools.permutations(it, 2):
        for v in range(k[y]): out.append((f"c|{x}|{y}={v}", x, [(y, v)]))
    if len(it) == 3:
        for x in it:
            y, z = [i for i in it if i != x]
            for v, w in itertools.product(range(k[y]), range(k[z])):
                out.append((f"c|{x}|{y}={v},{z}={w}", x, [(y, v), (z, w)]))
    return out

def study_requests(sample, periods):
    reqs = []
    def add(unit, cond, variant, reps):
        for key, target, given in specs(unit):
            p = payload(unit, target, given, variant, periods[unit["wave"]]["text"])
            reqs.append(dict(id=f"{unit['id']}|{variant}|{key}", unit=unit["id"], condition=cond, variant=variant, key=key, target=target,
                             given=[[i, v] for i, v in given], options=unit["catalog"][target]["options"], repeats=reps, payload=p))
    units = {u["id"]: u for u in sample["units"]}
    for u in sample["units"]: add(u, "primary", "masked", REPEATS["primary"])
    for uid in sample["substudy"]["prompt_variant_pairs"]:
        for v in VARIANTS: add(units[uid], "variant", v, REPEATS["variant"])
    return reqs

def dev_followup():
    """Exploratory follow-up on the 13 development cases: anchor margins u(a) and reverse conditionals q(a|b),
    built from the original named request templates so that they are comparable with the published requests."""
    rel = ROOT / "发布" / "github" / "jev-survey-distributions" / "evidence"
    if not (rel / "primary_inputs.json").exists(): return []          # release evidence not present: skip the follow-up
    P = read_json(rel / "primary_inputs.json")["cases"]; V = read_json(rel / "validation_inputs.json")["cases"]
    out = []
    def retarget(tpl, cat, target, known, demo=None):
        p = copy.deepcopy(tpl); p.pop("model", None)
        p["state"]["known_answers"] = [dict(survey_item_id=i, question=cat[i]["question"], answer=cat[i]["options"][v]) for i, v in known]
        if demo is not None: p["state"]["known_demographics"] = demo
        inst = p["questions"]["answer"]["instructions"]; inst["survey_item_id"] = target; inst["survey_question"] = cat[target]["question"]
        p["questions"]["answer"]["criteria"] = {o: None for o in cat[target]["options"]}
        return p
    def add(case_id, key, cat, target, known, tpl, demo=None):
        out.append(dict(id=f"dev|{case_id}|{key}", unit=f"dev{case_id}", condition="dev_followup", variant="original", key=key, target=target,
                        given=[[i, v] for i, v in known], options=cat[target]["options"], repeats=REPEATS["dev_followup"],
                        payload=retarget(tpl, cat, target, known, demo)))
    for c in P:
        cat, A = c["catalog"], c["root"]; q0 = c["queries"]
        if c["kind"] in ("joint", "same_mean"):
            for B in c["targets"]:
                tpl = next(q["payload"] for q in q0 if q["target"] == B)           # carries this pair's cohort description
                add(c["id"], f"u|{A}|pair={B}", cat, A, [], tpl)
                if c["kind"] == "same_mean": add(c["id"], f"u|{B}", cat, B, [], tpl)
                for v in range(2): add(c["id"], f"c|{A}|{B}={v}", cat, A, [(B, v)], tpl)
        elif c["kind"] == "sex":
            tpl = q0[0]["payload"]
            add(c["id"], f"u|{A}", cat, A, [], tpl, demo=[])
            for x, sx in enumerate(["Male", "Female"]): add(c["id"], f"c|{A}|SEX={x}", cat, A, [], tpl, demo=[dict(attribute="SEX", value=sx)])
        elif c["kind"] == "triple":
            tpl = q0[0]["payload"]
            for x in [A] + c["targets"]: add(c["id"], f"u|{x}", cat, x, [], tpl)
    c = next(z for z in V if z["kind"] == "new"); cat = c["catalog"]; tpl = c["queries"][0]["payload"]
    for x in c["cohort_keys"]: add("66", f"u|{x}", cat, x, [], tpl)
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--allow-unverified-dates", action="store_true"); a = ap.parse_args()
    periods = read_json(DESIGN / "field_periods.json"); sample = read_json(DESIGN / "sample.json")
    bad = [w for w in waves() if not periods[w]["verified"]]
    if bad and not a.allow_unverified_dates:
        raise SystemExit("Unverified field periods: " + ", ".join(bad) + ". Check them against the Pew methodology pages, set verified=true, then rerun.")
    reqs = study_requests(sample, periods) + dev_followup()
    ids = [r["id"] for r in reqs]; assert len(ids) == len(set(ids)), "duplicate request id"
    for r in reqs:                                               # leak and masking checks
        st = json.dumps(r["payload"], ensure_ascii=False)
        assert r["target"] not in [g[0] for g in r["given"]], "target appears among known answers"
        assert list(r["payload"]["questions"]["answer"]["criteria"]) in (r["options"], r["options"][::-1])
        if r["variant"] in ("masked", "reversed", "para1", "para2"):
            assert not any(t in st for t in ("Pew", "American Trends", "ATP")) and r["target"] not in st and not any(g[0] in st for g in r["given"]), "source cue in masked request " + r["id"]
    extra = [dict(id=r["id"], extra=REPEATS["repeat_extra"]) for r in reqs
             if r["condition"] == "primary" and r["unit"] in sample["substudy"]["repeat_pairs"]]
    rng = np.random.default_rng(SEED); jobs = [(r["id"], k) for r in reqs for k in range(r["repeats"])]
    jobs += [(e["id"], REPEATS["primary"] + k) for e in extra for k in range(e["extra"])]
    order = [jobs[int(i)] for i in rng.permutation(len(jobs))]
    write_json(DESIGN / "requests.json", dict(sample_sha256=sha_file(DESIGN / "sample.json"), unverified_dates=bad, requests=reqs))
    write_json(DESIGN / "schedule.json", dict(seed=SEED, jobs=order))
    import collections
    print("requests by condition:", dict(collections.Counter(r["condition"] for r in reqs)))
    print("scheduled calls for a hosted model (3 repeats; 20 on the repeat subsample):", len(order),
          "| distinct requests:", len(reqs), "| single-pass calls for a deterministic model:", len(reqs))
    print("requests sha256:", sha_file(DESIGN / "requests.json"))

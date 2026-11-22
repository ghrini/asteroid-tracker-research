import json

import numpy as np
import pandas as pd
import pytest

from asteroid_tracker_agent.eval import tracklet_metrics as tm
from asteroid_tracker_agent.llm import AuditLog, InstrumentedLLM
from asteroid_tracker_agent.llm.fake import ScriptedLLM
from asteroid_tracker_agent.pipeline import tracklets
from asteroid_tracker_agent.pipeline.blind import hide_labels
from asteroid_tracker_agent.triage import baselines, case_files, features, metrics, vetting
from asteroid_tracker_agent.triage.dataset import NightData

T0 = 2461000.6
RNG = np.random.default_rng(0)


def det(candid, ra, dec, jd, pid, name=None, fid=2, mag=19.0, drb=0.99, distpsnr1=-999.0, sgscore1=-999.0):
    return {"candid": candid, "ra": ra, "dec": dec, "jd": jd, "pid": pid, "fid": fid, "magpsf": mag,
            "sigmapsf": 0.05, "drb": drb, "rb": 0.8, "elong": 1.1, "fwhm": 2.3, "scorr": 12.0, "nbad": 0,
            "nneg": 1, "distpsnr1": distpsnr1, "sgscore1": sgscore1, "diffmaglim": 20.5, "ndethist": 1,
            "isdiffpos": True, "night": "20260929", "split": "tune", "ssnamenr": name,
            "ssdistnr": 0.0 if name else np.nan, "ssmagnr": np.nan,
            "truth_known": name is not None, "truth_name": name, "truth_stationary": False}


def mover(name, ra0, dec0, rate, pa, times_min, base, pid0, **kw):
    rows = []
    for n, t in enumerate(times_min):
        d = rate * t / 1440.0
        rows.append(det(base + n, ra0 + d * np.sin(np.radians(pa)) / np.cos(np.radians(dec0)),
                        dec0 + d * np.cos(np.radians(pa)), T0 + t / 1440.0, pid0 + n, name, **kw))
    return rows


def toy_night():
    rows = (mover("A", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1)          # triple, slow
            + mover("B", 101.0, 21.0, 0.25, 10.0, [0, 60], 20, 1)             # pair, slow
            + mover("C", 102.0, 22.0, 0.25, 10.0, [0], 30, 1)                 # single exposure
            + mover("D", 103.0, 23.0, 3.0, 90.0, [0, 60], 40, 1, distpsnr1=2.0, sgscore1=0.9))  # fast pair
    full = pd.DataFrame(rows)
    cands = hide_labels(full)
    members = tracklets.link_night(cands, **tracklets.PRESETS["wide"])
    feats = features.tracklet_table(cands, members, tracklets.PRESETS["wide"])
    labels = tm.classify_tracklets(members, full)[["tracklet_id", "cls", "name"]]
    table = feats.merge(labels, on="tracklet_id")
    table["y"] = table["cls"].map({"pure": 1, "wrong": 0})
    table.insert(0, "night", "20260929")
    table.insert(1, "split", "tune")
    return NightData("20260929", "tune", cands, members, table), full


# ------------------------------------------------------------------ features
def test_features_describe_each_tracklet_correctly():
    nd, _ = toy_night()
    t = nd.table.set_index("name")
    assert set(t.index) == {"A", "B", "D"}                      # C has one exposure: no tracklet
    assert t.loc["A", "n_det"] == 3 and t.loc["A", "kind_code"] == 3
    assert t.loc["B", "n_det"] == 2 and t.loc["D", "n_det"] == 2
    assert t.loc["A", "rate_deg_day"] == pytest.approx(0.25, rel=0.02)
    assert t.loc["D", "rate_deg_day"] == pytest.approx(3.0, rel=0.02)
    assert t.loc["A", "span_min"] == pytest.approx(120.0, abs=0.1)
    assert t.loc["A", "resid_mid_arcsec"] < 1.0 and t.loc["B", "resid_mid_arcsec"] == 0.0  # pairs have none
    assert t.loc["B", "pair_score"] == pytest.approx(abs(np.log10(0.25 / 0.2)), abs=0.02)
    assert t.loc["D", "pair_score"] > 1.0
    assert (t[features.FEATURE_COLUMNS].notna().all()).all()


def test_missing_value_sentinel_never_reaches_the_features():
    nd, _ = toy_night()
    t = nd.table.set_index("name")
    assert t.loc["A", "distpsnr1_min"] == 60.0 and t.loc["A", "sgscore1_max"] == 0.5   # -999 -> far / unknown
    assert t.loc["D", "distpsnr1_min"] == 2.0 and t.loc["D", "sgscore1_max"] == 0.9    # real values kept
    assert (nd.table[features.FEATURE_COLUMNS] > -900).all().all()


def test_features_refuse_labelled_input():
    nd, full = toy_night()
    with pytest.raises(ValueError):
        features.tracklet_table(full, nd.members)


def test_ambiguity_counts_alternative_links():
    rows = (mover("A", 100.0, 20.0, 0.25, 70.0, [0, 60], 10, 1)
            + [det(90, 100.0 + 0.002, 20.0 + 0.0003, T0 + 60 / 1440.0, 9)])  # a second possible partner
    cands = hide_labels(pd.DataFrame(rows))
    members = tracklets.link_night(cands)
    t = features.tracklet_table(cands, members)
    assert t["deg_max"].iloc[0] >= 2  # the first detection could link to either later detection


# ------------------------------------------------------------------ case files
def test_case_file_contains_evidence_but_no_labels_or_sentinels():
    nd, _ = toy_night()
    tid = int(nd.table[nd.table.name == "D"].tracklet_id.iloc[0])
    case = case_files.build_case(nd, tid)
    text = case_files.case_json(case)
    assert case["kind"] == "pair" and case["n_detections"] == 2 and len(case["detections"]) == 2
    assert case["motion"]["rate_deg_per_day"] == pytest.approx(3.0, rel=0.02)
    assert case["detections"][0]["t_min"] == 0.0 and case["detections"][1]["t_min"] == pytest.approx(60.0, abs=0.1)
    assert case["detections"][0]["dist_to_catalog_star_arcsec"] == 2.0
    assert case["motion"]["middle_point_off_straight_line_arcsec"] is None
    for banned in ("truth", "label", "pure", "wrong", "ssname", "known", "-999", "SYN"):
        assert banned not in text, banned
    nd2, _ = toy_night()
    a = int(nd2.table[nd2.table.name == "A"].tracklet_id.iloc[0])
    assert case_files.build_case(nd2, a)["detections"][0]["dist_to_catalog_star_arcsec"] is None  # was -999


def test_sample_cases_is_stratified_seeded_and_never_includes_unjudged():
    rows = []
    for i in range(40):
        rows.append({"tracklet_id": i, "night": "n", "y": 1.0 if i < 25 else (0.0 if i < 38 else np.nan),
                     "cls": "pure" if i < 25 else ("wrong" if i < 38 else "one_known"), "name": f"{i}"})
    nd = NightData("n", "test", pd.DataFrame(), pd.DataFrame(), pd.DataFrame(rows))
    s1 = case_files.sample_cases([nd], 10, seed=1)
    s2 = case_files.sample_cases([nd], 10, seed=1)
    assert s1.equals(s2) and (s1["sample"] == "real_pure").sum() == 10 and (s1["sample"] == "real_wrong").sum() == 10
    assert s1["y"].notna().all()
    assert not set(s1.tracklet_id) & {38, 39}


# ------------------------------------------------------------------ vetting agent
CASE = {"tracklet_id": 7, "detections": [], "motion": {"rate_deg_per_day": 0.2}}


def agent(responder, **kw):
    llm = ScriptedLLM(responder)
    return vetting.VettingAgent(InstrumentedLLM(llm, AuditLog()), **kw), llm


def test_decisions_are_parsed_and_scored():
    a, _ = agent({"decision": "accept", "confidence": 0.8, "reason": "slow, consistent"})
    r = a.decide(CASE)
    assert r.ok and r.decision == "accept" and r.score == pytest.approx(0.9)
    r2, _ = agent({"decision": "reject", "confidence": 0.8, "reason": "fast pair"})
    assert r2.decide(CASE).score == pytest.approx(0.1)
    r3, _ = agent({"decision": "uncertain", "confidence": 0.3, "reason": "?"})
    assert r3.decide(CASE).score == 0.5


def test_v2_prompt_uses_a_probability_and_ranks_by_it():
    a, _ = agent({"p_real": 0.82, "decision": "accept", "reason": "slow, clean"}, prompt_name="vetting_v2")
    r = a.decide(CASE)
    assert r.ok and r.p_real == pytest.approx(0.82) and r.score == pytest.approx(0.82)
    assert r.confidence == pytest.approx(0.82)
    low, _ = agent({"p_real": 0.4, "decision": "uncertain", "reason": "fast pair"}, prompt_name="vetting_v2")
    assert low.decide(CASE).score == pytest.approx(0.4)          # unlike v1, "uncertain" keeps its rank
    assert "{case}" not in a.build_prompt(CASE)


@pytest.mark.parametrize("bad", [{"p_real": 1.5, "decision": "accept", "reason": "r"},
                                 {"decision": "accept", "confidence": 0.5, "reason": "r"}])
def test_v2_rejects_answers_in_the_wrong_shape(bad):
    a, _ = agent(bad, prompt_name="vetting_v2")
    r = a.decide(CASE)
    assert not r.ok and r.error_kind == "schema" and r.p_real is None and r.score == 0.5


@pytest.mark.parametrize("bad,kind", [("{broken json", "bad_json"),
                                      ({"decision": "maybe", "confidence": 0.5, "reason": "r"}, "schema"),
                                      ({"decision": "accept", "confidence": 3.0, "reason": "r"}, "schema"),
                                      ({"decision": "accept"}, "schema")])
def test_invalid_model_output_becomes_uncertain_and_is_recorded_not_raised(bad, kind):
    a, _ = agent(bad)
    r = a.decide(CASE)
    assert not r.ok and r.error_kind == kind and r.decision == "uncertain" and r.score == 0.5


def test_prompt_embeds_the_case_once_and_optional_examples():
    a, llm = agent({"decision": "accept", "confidence": 0.5, "reason": "x"})
    prompt = a.build_prompt(CASE)
    assert prompt.count(json.dumps(CASE, separators=(",", ":"))) == 1 and "{case}" not in prompt
    shots = [({"tracklet_id": 1}, "accept"), ({"tracklet_id": 2}, "reject")]
    a2, _ = agent({"decision": "accept", "confidence": 0.5, "reason": "x"}, few_shot=shots)
    p2 = a2.build_prompt(CASE)
    assert '"true_answer":"accept"' in p2 and '"true_answer":"reject"' in p2


def test_few_shot_examples_come_before_the_case_under_judgement():
    shots = [({"tracklet_id": 1}, "accept"), ({"tracklet_id": 2}, "reject")]
    a, _ = agent({"p_real": 0.5, "decision": "uncertain", "reason": "x"}, prompt_name="vetting_v2", few_shot=shots)
    p = a.build_prompt({"tracklet_id": 9})
    assert p.index("Worked examples") < p.index("Case file (JSON):") < p.index('{"tracklet_id":9}')
    assert p.rstrip().endswith('{"tracklet_id":9}')


def test_run_batch_keeps_order_skips_done_keys_and_streams_results():
    a, llm = agent(lambda p, s: {"decision": "accept" if '"tracklet_id":1,' in p else "reject",
                                 "confidence": 0.7, "reason": "r"})
    cases = [(f"k{i}", {"tracklet_id": i}) for i in range(10)]
    seen = []
    out = a.run_batch(cases, workers=4, on_result=lambda r: seen.append(r.key), done={"k3", "k4"})
    assert [r.key for r in out] == [f"k{i}" for i in range(10) if i not in (3, 4)]
    assert sorted(seen) == sorted(r.key for r in out) and len(llm.calls) == 8


def test_few_shot_examples_are_balanced_and_seeded():
    pool = [({"i": i}, "accept") for i in range(20)] + [({"i": 100 + i}, "reject") for i in range(20)]
    a = vetting.few_shot_examples(pool, 8, seed=2)
    assert sum(1 for _, y in a if y == "accept") == 4 and len(a) == 8
    assert a == vetting.few_shot_examples(pool, 8, seed=2)


# ------------------------------------------------------------------ baselines and metrics
def toy_xy(n=400):
    X = pd.DataFrame(RNG.normal(size=(n, len(features.FEATURE_COLUMNS))), columns=features.FEATURE_COLUMNS)
    y = (X["rate_deg_day"] < 0.0).astype(int).to_numpy()
    return X, y


def test_baselines_learn_a_simple_rule():
    X, y = toy_xy()
    for b in (baselines.Stump(), baselines.LogReg(), baselines.GradBoost()):
        b.fit(X, y)
        assert metrics.auc(b.score(X), y) > 0.95, b.name
    s = baselines.Stump().fit(X, y)
    assert s.col == "rate_deg_day" and s.sign == -1


def test_fixed_rules_and_accept_all():
    X = pd.DataFrame({"rate_deg_day": [0.01, 0.2, 1.5, 5.0]})
    assert baselines.RateRule(1.0).decide(X).tolist() == [0, 1, 0, 0]
    assert baselines.RateRule(3.5).decide(X).tolist() == [0, 1, 1, 0]
    assert baselines.AcceptAll().score(X).tolist() == [1, 1, 1, 1]


def test_confusion_and_prevalence_formula():
    c = metrics.confusion([1, 1, 0, 0, 1, 0], [1, 1, 1, 0, 0, 0])
    assert (c["tp"], c["fn"], c["fp"], c["tn"]) == (2, 1, 1, 2)
    assert c["tpr"] == pytest.approx(2 / 3) and c["fpr"] == pytest.approx(1 / 3)
    # 5% false links, keep 90% of real, accept 10% of false: precision = .855/(.855+.005)
    assert metrics.precision_at_prevalence(0.9, 0.1, 0.05) == pytest.approx(0.855 / 0.86)
    assert metrics.precision_at_prevalence(0.0, 0.0, 0.05) != metrics.precision_at_prevalence(0.0, 0.0, 0.05)  # nan


def test_auc_and_tpr_at_fpr():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    perfect = np.array([.9, .8, .7, .3, .2, .1, .1, .1, .05, .0])
    assert metrics.auc(perfect, y) == 1.0 and metrics.auc(-perfect, y) == 0.0
    assert metrics.tpr_at_fpr(perfect, y, 0.1) == 1.0
    assert np.isnan(metrics.auc(perfect[:3], y[:3]))
    lo, hi = metrics.bootstrap_ci(lambda idx: float(y[idx].mean()), len(y), n_boot=200)
    assert lo <= 0.3 <= hi



def test_tpr_at_fpr_keeps_tied_scores_together_and_uses_the_best_allowed_threshold():
    # 20 false links, 10 real; scores in three levels like an LLM's stated probabilities
    y = np.array([0] * 20 + [1] * 10)
    s = np.array([0.1] * 19 + [0.9] + [0.9] * 8 + [0.1] * 2)
    # score >= 0.9 keeps 8 of 10 real and 1 of 20 false links (5%): allowed. The old rule set the threshold
    # at the false link scored 0.9 and kept only scores above it: nothing at all.
    assert metrics.tpr_at_fpr(s, y, 0.05) == 0.8
    assert metrics.tpr_at_fpr(s, y, 0.04) == 0.0           # even one false link is too many: accept nothing
    assert metrics.tpr_at_fpr(s, y, 1.0) == 1.0
    # a two-valued rule whose only useful operating point lets 23% through keeps nothing at 5%
    assert metrics.tpr_at_fpr(np.array([1.0] * 5 + [0.0] * 15 + [1.0] * 10), y, 0.05) == 0.0

# ------------------------------------------------------------------ resuming and quota handling
def test_a_slice_with_only_network_failures_for_some_cases_is_not_finished():
    saved = [{"key": "a", "ok": True, "error_kind": None},
             {"key": "b", "ok": False, "error_kind": "schema"},         # the model's own bad answer: measured
             {"key": "c", "ok": False, "error_kind": "timeout"}]        # infrastructure: must be retried
    assert vetting.unfinished_keys(saved, {"a", "b", "c", "d"}) == {"c", "d"}
    assert vetting.unfinished_keys(saved, {"a", "b"}) == set()


def test_finished_keys_keep_answers_and_model_failures_but_retry_infrastructure_failures():
    saved = [{"key": "a", "ok": True, "error_kind": None},
             {"key": "b", "ok": False, "error_kind": "schema"},
             {"key": "c", "ok": False, "error_kind": "bad_json"},
             {"key": "d", "ok": False, "error_kind": "timeout"},
             {"key": "e", "ok": False, "error_kind": "transient"},
             {"key": "f", "ok": False, "error_kind": "quota_daily"}]
    assert vetting.finished_keys(saved) == {"a", "b", "c"}


def test_shuffled_cases_are_a_fixed_permutation_so_prefixes_are_random_subsets():
    cases = [(f"k{i}", {"i": i}) for i in range(50)]
    a, b = vetting.shuffled_cases(cases, seed=0), vetting.shuffled_cases(cases, seed=0)
    assert a == b and a != cases and sorted(k for k, _ in a) == sorted(k for k, _ in cases)
    assert vetting.shuffled_cases(cases, seed=1) != a


def test_run_batch_stops_starting_cases_once_the_stop_flag_is_set():
    import threading
    stop = threading.Event()
    a, llm = agent({"decision": "accept", "confidence": 0.5, "reason": "x"})
    cases = [(f"k{i}", {"tracklet_id": i}) for i in range(20)]
    out = a.run_batch(cases, workers=1, on_result=lambda r: stop.set() if r.key == "k2" else None, stop=stop)
    assert len(out) == 3 and len(llm.calls) == 3


def test_gemini_client_stops_calling_the_api_after_a_daily_quota_error():
    from asteroid_tracker_agent.llm.gemini import GeminiClient

    class Boom(Exception):
        code = 429

    class FakeModels:
        calls = 0

        def generate_content(self, **kw):
            FakeModels.calls += 1
            raise Boom("RESOURCE_EXHAUSTED ... PerDay ...")

    class FakeClient:
        models = FakeModels()

    g = GeminiClient("m", client=FakeClient(), sleep=lambda s: None)
    first = g.complete_json("p", {"type": "object"})
    second = g.complete_json("p", {"type": "object"})
    assert first.error_kind == second.error_kind == "quota_daily" and g.quota_exhausted
    assert FakeModels.calls == 1                                  # the second call never reached the API

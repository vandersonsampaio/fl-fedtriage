import numpy as np
import pytest

from src.defense.adaaggrl_agent import compute_weights_and_penalty
from src.triage import TriageLearner, TriageRule
from src.triage.rule import minmax
from src.triage.signals import INVERSION, MEDIAN_COSINE, SERVER_COSINE, median_cosine, server_cosine
from tests.fixtures.mock_data import make_synthetic_participants


class TestSignals:
    def test_server_cosine_is_low_for_opposite_update(self):
        srv = np.array([1.0, 1.0, 0.0])
        cos = server_cosine([srv * 2, -srv, np.array([0.0, 0.0, 1.0])], srv)
        np.testing.assert_allclose(cos, [1.0, -1.0, 0.0], atol=1e-9)

    def test_median_cosine_is_low_for_minority_outlier(self):
        rng = np.random.default_rng(0)
        base = rng.standard_normal(8)
        updates = [base + rng.standard_normal(8) * 0.05 for _ in range(5)] + [-base]
        cos = median_cosine(updates)
        assert cos.argmin() == 5
        assert cos[:5].min() > 0.9


class TestTriageRule:
    def test_threshold_is_fraction_of_round_maximum(self):
        d = TriageRule([SERVER_COSINE], b=0.5).decide({SERVER_COSINE: np.array([0.0, 0.4, 0.6, 1.0])})
        assert d.thresholds[SERVER_COSINE] == pytest.approx(0.5)
        np.testing.assert_array_equal(d.included, [False, False, True, True])

    def test_uniform_weights_ignore_signal_magnitude(self):
        d = TriageRule([SERVER_COSINE]).decide({SERVER_COSINE: np.array([-1.0, 0.7, 0.8, 1.0])})
        np.testing.assert_allclose(d.weights, [0.0, 1 / 3, 1 / 3, 1 / 3])

    def test_samples_weighting(self):
        d = TriageRule([SERVER_COSINE], weighting="samples").decide(
            {SERVER_COSINE: np.array([-1.0, 0.9, 1.0])}, sample_sizes=[100, 10, 30])
        np.testing.assert_allclose(d.weights, [0.0, 0.25, 0.75])

    def test_samples_weighting_requires_sizes(self):
        with pytest.raises(ValueError):
            TriageRule([SERVER_COSINE], weighting="samples").decide({SERVER_COSINE: np.ones(3)})

    def test_any_and_all_combiners(self):
        raw = {INVERSION: np.array([0.0, 1.0, 1.0, 0.9]), SERVER_COSINE: np.array([1.0, 0.0, 1.0, 0.9])}
        any_ = TriageRule([INVERSION, SERVER_COSINE], combine="any").decide(raw)
        all_ = TriageRule([INVERSION, SERVER_COSINE], combine="all").decide(raw)
        np.testing.assert_array_equal(any_.included, [False, False, True, True])
        np.testing.assert_array_equal(all_.included, [True, True, True, True])

    def test_confidence_uses_the_signal_with_the_largest_gap(self):
        raw = {INVERSION: np.array([0.0, 0.1, 0.9, 1.0]), SERVER_COSINE: np.array([0.0, 0.4, 0.6, 1.0])}
        d = TriageRule([INVERSION, SERVER_COSINE], combine="confidence").decide(raw)
        np.testing.assert_array_equal(d.included, [False, False, True, True])
        assert d.reasons() == ["excluded:inversion", "excluded:inversion", "included", "included"]

    def test_min_rank_flags_the_lowest_rank_of_any_signal(self):
        raw = {INVERSION: np.array([0.1, 5.0, 4.0, 3.0, 2.0]), SERVER_COSINE: np.array([0.9, 0.1, 0.8, 0.7, 0.6])}
        d = TriageRule([INVERSION, SERVER_COSINE], b=0.25, combine="min_rank").decide(raw)
        np.testing.assert_array_equal(d.included, [False, False, True, True, True])
        assert d.reasons()[:2] == ["excluded:inversion", "excluded:server_cosine"]

    def test_mad_threshold_flags_only_outliers(self):
        raw = {SERVER_COSINE: np.array([-0.9, 0.80, 0.82, 0.85, 0.86, 0.88, 0.9, 0.91, 0.93, 0.95])}
        mad = TriageRule([SERVER_COSINE], threshold="mad", k=3.0).decide(raw)
        rel = TriageRule([SERVER_COSINE], b=0.5).decide(raw)
        np.testing.assert_array_equal(mad.included, [False] + [True] * 9)
        np.testing.assert_array_equal(rel.included, mad.included)
        no_attack = {SERVER_COSINE: np.array([0.80, 0.82, 0.85, 0.86, 0.88, 0.9, 0.91, 0.93, 0.95, 0.96])}
        assert TriageRule([SERVER_COSINE], threshold="mad").decide(no_attack).included.all()
        assert not TriageRule([SERVER_COSINE], b=0.5).decide(no_attack).included.all()

    def test_memory_counter_and_penalty(self):
        rule = TriageRule([SERVER_COSINE], lam=2.0)
        d1 = rule.decide({SERVER_COSINE: np.array([0.0, 1.0, 1.0])})
        np.testing.assert_array_equal(d1.h, [1, 0, 0])
        d2 = rule.decide({SERVER_COSINE: np.array([1.0, 1.0, 0.0])}, h=d1.h)
        np.testing.assert_array_equal(d2.h, [0, 0, 1])
        d3 = rule.decide({SERVER_COSINE: np.array([1.0, 1.0, 0.0])}, h=np.array([2.0, 0.0, 0.0]))
        np.testing.assert_allclose(d3.weights, [1 / 3, 2 / 3, 0.0])

    def test_all_excluded_falls_back_to_uniform(self):
        d = TriageRule([SERVER_COSINE], b=1.0).decide({SERVER_COSINE: np.array([0.3, 0.3, 0.3])})
        assert d.fallback
        np.testing.assert_allclose(d.weights, np.ones(3) / 3)
        assert d.reasons() == ["fallback"] * 3

    def test_soft_weighting_matches_adaaggrl_formula(self):
        rng = np.random.default_rng(1)
        score, h = rng.standard_normal(10), rng.integers(0, 3, 10).astype(float)
        d = TriageRule([INVERSION], b=0.25, weighting="soft", lam=2.0).decide({INVERSION: score}, h=h)
        ref_w, ref_h, _ = compute_weights_and_penalty(
            np.column_stack([score, np.zeros((10, 3))]), np.array([1.0, 0, 0, 0, 0.25]), h, lam=2.0)
        np.testing.assert_array_equal(d.weights, ref_w / ref_w.sum())
        np.testing.assert_array_equal(d.h, ref_h)

    def test_records_name_the_deciding_signal(self):
        raw = {INVERSION: np.array([0.0, 1.0, 1.0]), SERVER_COSINE: np.array([0.0, 0.0, 1.0])}
        d = TriageRule([INVERSION, SERVER_COSINE]).decide(raw)
        rows = d.records(3, ["a", "b", "c"])
        assert [r["reason"] for r in rows] == ["excluded:inversion+server_cosine", "excluded:server_cosine", "included"]
        assert rows[1]["round"] == 3 and rows[1]["client"] == "b"
        assert rows[1][f"{SERVER_COSINE}_flag"] and not rows[1][f"{INVERSION}_flag"]
        assert rows[2]["weight"] == pytest.approx(1.0)
        assert minmax(raw[INVERSION]).tolist() == pytest.approx([r[f"{INVERSION}_norm"] for r in rows])

    def test_soft_weighting_with_several_signals_uses_the_mean(self):
        raw = {INVERSION: np.array([0.0, 0.5, 1.0, 1.0]), SERVER_COSINE: np.array([0.0, 1.0, 1.0, 0.5])}
        d = TriageRule([INVERSION, SERVER_COSINE], combine="all", weighting="soft").decide(raw)
        expected = np.array([0.0, 0.75, 1.0, 0.75])
        np.testing.assert_allclose(d.weights, expected / expected.sum())

    @pytest.mark.parametrize("kwargs", [
        {"signals": []}, {"signals": ["norm"]}, {"signals": [INVERSION], "combine": "majority"},
        {"signals": [INVERSION], "weighting": "trust"},
        {"signals": [INVERSION], "lam": 0.5}, {"signals": [INVERSION], "threshold": "quantile"},
    ])
    def test_invalid_configuration(self, kwargs):
        with pytest.raises(ValueError):
            TriageRule(**kwargs)


class TestTriageLearner:
    def _train(self, attack_type="sign_flipping", seed=0, **rule_kwargs):
        participants = make_synthetic_participants()
        learner = TriageLearner(n_rounds=3, n_classes=2, attack_type=attack_type, byzantine_ids=[0, 1],
                                seed=seed, rule=TriageRule(**rule_kwargs))
        history = learner.train(participants, verbose=False)
        return learner, history

    def test_logs_one_record_per_client_and_round(self):
        learner, history = self._train(signals=[SERVER_COSINE, MEDIAN_COSINE])
        assert len(history) == 3
        assert len(learner.log) == 3 * 10
        assert {r["round"] for r in learner.log} == {1, 2, 3}

    def test_excludes_sign_flipping_attackers(self):
        learner, history = self._train(signals=[SERVER_COSINE])
        byz = {"client_0", "client_1"}
        assert all(not r["included"] for r in learner.log if r["client"] in byz)
        assert history[-1].global_accuracy > 0.8

    def test_same_seed_same_run(self):
        a, ha = self._train(signals=[SERVER_COSINE, MEDIAN_COSINE], seed=5)
        b, hb = self._train(signals=[SERVER_COSINE, MEDIAN_COSINE], seed=5)
        assert [r.global_accuracy for r in ha] == [r.global_accuracy for r in hb]
        np.testing.assert_array_equal(a.global_params, b.global_params)

    def test_inversion_requires_logistic_model(self):
        with pytest.raises(ValueError):
            TriageLearner(n_rounds=1, n_classes=10, model_type="cnn", input_shape=(28, 28, 1),
                          rule=TriageRule([INVERSION]))


class TestGridRoot:
    def _data(self):
        from scripts.triage_grid import make_root

        participants = make_synthetic_participants(n_clients=4, n_train=60)
        server = {"X": np.arange(600, dtype=np.float32).reshape(300, 2), "y": np.arange(300) % 10}
        return make_root, participants, server

    def test_default_tag_is_empty_and_variants_are_named(self):
        from scripts.triage_grid import root_tag

        assert root_tag() == ""
        assert root_tag(20) == "@r20"
        assert root_tag(100, client=2, noise=0.2) == "@c2-r100-n0.2"

    def test_server_root_matches_seeded_subsample(self):
        make_root, participants, server = self._data()
        root = make_root(participants, server, 20, None, 0.0, 10, seed=3)
        idx = np.random.default_rng(3).choice(300, size=20, replace=False)
        np.testing.assert_array_equal(root["X"], server["X"][idx])

    def test_anchor_root_comes_from_the_client(self):
        make_root, participants, server = self._data()
        root = make_root(participants, server, 30, 2, 0.0, 10, seed=0)
        rows = {tuple(r) for r in participants[2].X_train}
        assert len(root["y"]) == 30 and all(tuple(r) in rows for r in root["X"])
        with pytest.raises(ValueError):
            make_root(participants, server, 30, 0, 0.0, 10, seed=0)

    def test_noise_changes_about_that_fraction_of_labels(self):
        make_root, participants, server = self._data()
        clean = make_root(participants, server, 300, None, 0.0, 10, seed=1)
        noisy = make_root(participants, server, 300, None, 0.3, 10, seed=1)
        np.testing.assert_array_equal(clean["X"], noisy["X"])
        changed = (clean["y"] != noisy["y"]).mean()
        assert 0.2 < changed < 0.4
        assert noisy["y"].min() >= 0 and noisy["y"].max() < 10


class TestSecondStage:
    def _train(self, **kw):
        participants = make_synthetic_participants(n_clients=10, n_train=60)
        learner = TriageLearner(n_rounds=3, n_classes=2, seed=1, attack_type="sign_flipping",
                                byzantine_ids=[0, 1], rule=TriageRule([SERVER_COSINE]), **kw)
        return learner, learner.train(participants, verbose=False)

    def test_none_keeps_the_weighted_mean(self):
        a, _ = self._train()
        b, _ = self._train(second_stage=None)
        np.testing.assert_array_equal(a.global_params, b.global_params)

    def test_trimmed_mean_changes_the_aggregate(self):
        a, _ = self._train()
        b, hb = self._train(second_stage="trimmed_mean")
        assert not np.array_equal(a.global_params, b.global_params)
        assert len(hb) == 3

    def test_unknown_rule_is_rejected(self):
        with pytest.raises(ValueError):
            TriageLearner(n_rounds=1, n_classes=2, rule=TriageRule([SERVER_COSINE]), second_stage="nope")


class TestNormClip:
    def test_clips_to_the_median_norm_and_averages(self):
        from src.defense.aggregation_methods import NormClipStrategy
        updates = [np.array([1.0, 0.0]), np.array([0.0, 2.0]), np.array([30.0, 40.0])]
        delta, meta = NormClipStrategy().aggregate(updates)
        assert meta["bound"] == 2.0 and meta["n_clipped"] == 1
        np.testing.assert_allclose(delta, (np.array([1.0, 0.0]) + np.array([0.0, 2.0]) + np.array([1.2, 1.6])) / 3)

    def test_leaves_updates_below_the_median_unchanged(self):
        from src.defense.aggregation_methods import NormClipStrategy
        updates = [np.full(3, 1.0)] * 4
        delta, meta = NormClipStrategy().aggregate(updates)
        assert meta["n_clipped"] == 0
        np.testing.assert_allclose(delta, np.full(3, 1.0))

    def test_grid_names(self):
        from scripts.triage_grid import CONFIGS, RULE_STRATEGY, RULES
        assert "fedavg_clip" in RULES and RULE_STRATEGY["fedavg_clip"] == "norm_clip"
        assert CONFIGS["tri_all_clip"]["second_stage"] == "norm_clip"

    def test_second_stage_runs(self):
        participants = make_synthetic_participants(n_clients=10, n_train=60)
        learner = TriageLearner(n_rounds=2, n_classes=2, seed=1, attack_type="sign_flipping", byzantine_ids=[0, 1],
                                rule=TriageRule([SERVER_COSINE]), second_stage="norm_clip")
        assert len(learner.train(participants, verbose=False)) == 2


class TestFlame:
    def _updates(self):
        rng = np.random.default_rng(0)
        base = rng.standard_normal(20)
        honest = [base + 0.1 * rng.standard_normal(20) for _ in range(7)]
        return honest + [-3.0 * base + 0.1 * rng.standard_normal(20) for _ in range(3)]

    def test_excludes_the_opposite_minority(self):
        from src.defense.aggregation_methods import FlameNoNoiseStrategy
        _, meta = FlameNoNoiseStrategy().aggregate(self._updates())
        assert not any(meta["admitted"][7:]) and sum(meta["admitted"][:7]) >= 6

    def test_admitted_updates_are_clipped_to_the_median_norm(self):
        from src.defense.aggregation_methods import FlameNoNoiseStrategy
        updates = self._updates()
        delta, meta = FlameNoNoiseStrategy().aggregate(updates)
        norms = np.linalg.norm(np.stack(updates), axis=1)
        assert meta["bound"] == pytest.approx(float(np.median(norms)))
        clipped = [u * min(1.0, meta["bound"] / np.linalg.norm(u)) for u, ok in zip(updates, meta["admitted"]) if ok]
        np.testing.assert_allclose(delta, np.mean(clipped, axis=0))

    def test_noise_is_seeded(self):
        from src.defense.aggregation_methods import FlameNoNoiseStrategy, FlameStrategy
        updates = self._updates()
        a, _ = FlameStrategy(seed=1).aggregate(updates)
        b, _ = FlameStrategy(seed=1).aggregate(updates)
        c, _ = FlameNoNoiseStrategy().aggregate(updates)
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, c)

    def test_grid_names(self):
        from scripts.triage_grid import CONFIGS, RULES, SEEDED_RULES
        assert {"flame", "flame_nonoise"} <= set(RULES) and {"flame", "flame_nonoise"} == SEEDED_RULES
        assert CONFIGS["cos_bin_clip"]["second_stage"] == "norm_clip"
        assert CONFIGS["sr_bin_clip"]["signals"] == [INVERSION]

    def test_rule_learner_runs_flame(self):
        from scripts.triage_grid import build_rule_learner
        participants = make_synthetic_participants(n_clients=10, n_train=60)
        runs = []
        for _ in range(2):
            learner = build_rule_learner()(n_rounds=2, n_classes=2, attack_type="sign_flipping",
                                           byzantine_ids=[0, 1], rule="flame", seed=3)
            learner.train(participants, verbose=False)
            runs.append(learner.global_params)
        np.testing.assert_array_equal(runs[0], runs[1])


class TestNormCap:
    def test_caps_only_included_updates_above_k_times_median(self):
        from src.triage.learner import cap_included_norms

        updates = [np.full(4, 1.0), np.full(4, 1.0), np.full(4, 10.0), np.full(4, 50.0)]
        included = np.array([True, True, True, False])
        out, scales = cap_included_norms(updates, included, 3.0)
        bound = 3.0 * np.linalg.norm(updates[0])
        assert out[0] is updates[0] and out[1] is updates[1]
        assert np.isclose(np.linalg.norm(out[2]), bound) and scales[2] < 1
        assert out[3] is updates[3] and scales[3] == 1.0

    def _train(self, **kw):
        participants = make_synthetic_participants(n_clients=10, n_train=60)
        learner = TriageLearner(n_rounds=4, n_classes=2, seed=1, attack_type="gaussian_noise",
                                byzantine_ids=[0, 1], rule=TriageRule([SERVER_COSINE], combine="all"), **kw)
        return learner, learner.train(participants, verbose=False)

    def test_huge_cap_is_bit_identical_and_logs_scale(self):
        a, ha = self._train()
        b, hb = self._train(norm_cap=1e12)
        assert np.array_equal(a.global_params, b.global_params)
        assert [h.global_accuracy for h in ha] == [h.global_accuracy for h in hb]
        assert all(r["cap_scale"] == 1.0 for r in b.log) and "cap_scale" not in a.log[0]

    def test_rejects_second_stage_and_nonpositive(self):
        with pytest.raises(ValueError):
            TriageLearner(n_rounds=1, n_classes=2, rule=TriageRule([SERVER_COSINE]), norm_cap=3.0,
                          second_stage="trimmed_mean")
        with pytest.raises(ValueError):
            TriageLearner(n_rounds=1, n_classes=2, rule=TriageRule([SERVER_COSINE]), norm_cap=0.0)


class TestAdaptive:
    def _run(self, cls, **kw):
        participants = make_synthetic_participants(n_clients=10, n_train=60)
        learner = cls(n_rounds=3, n_classes=2, seed=1, byzantine_ids=[0, 1],
                      rule=TriageRule([SERVER_COSINE], combine="all"), **kw)
        learner.train(participants, root_data={"X": participants[2].X_train[:20],
                                               "y": participants[2].y_train[:20]}, verbose=False)
        return learner

    @pytest.mark.parametrize("base", ["sign", "noise", "label"])
    def test_always_passing_equals_the_base_attack(self, base):
        from src.triage.adaptive import BASES, AdaptiveTriageLearner

        class AlwaysPass(AdaptiveTriageLearner):
            def _passes(self, *a, **k):
                return True

        a = self._run(AlwaysPass, adaptive=f"evade_{base}")
        b = self._run(TriageLearner, attack_type=BASES[base])
        np.testing.assert_array_equal(a.global_params, b.global_params)
        assert [c["lam"] for c in a.crafted] == [1.0] * 3

    def test_never_passing_sends_honest_updates(self):
        from src.triage.adaptive import AdaptiveTriageLearner

        class NeverPass(AdaptiveTriageLearner):
            def _passes(self, *a, **k):
                return False

        a = self._run(NeverPass, adaptive="evade_sign")
        b = self._run(TriageLearner, attack_type="none")
        np.testing.assert_array_equal(a.global_params, b.global_params)

    def test_unknown_name_is_rejected(self):
        from src.triage.adaptive import AdaptiveTriageLearner, parse_adaptive

        assert parse_adaptive("evade_sign") == ("evade", "sign") and parse_adaptive("sign_flipping") is None
        with pytest.raises(ValueError):
            AdaptiveTriageLearner(n_rounds=1, n_classes=2, rule=TriageRule([SERVER_COSINE]), adaptive="nope")

    @pytest.mark.parametrize("base", ["agr", "agrsign", "agruv"])
    def test_agr_directions_share_the_norm_of_the_std_direction(self, base):
        from src.triage.adaptive import GAMMAS, AdaptiveTriageLearner

        rng = np.random.default_rng(0)
        honest = [rng.normal(size=12) + 1.0 for _ in range(10)]
        learner = AdaptiveTriageLearner(n_rounds=1, n_classes=2, rule=TriageRule([SERVER_COSINE]),
                                        byzantine_ids=[0, 1], adaptive=f"evade_{base}")
        grid = learner._grid(honest, {0: None, 1: None})
        ref = honest[2:]
        mu, std = np.mean(ref, axis=0), np.std(ref, axis=0)
        assert [g for g, _ in grid] == GAMMAS
        step = grid[-2][1][0] - mu  # gamma = 0.125
        assert np.linalg.norm(step) == pytest.approx(0.125 * np.linalg.norm(std))
        assert np.allclose(grid[-1][1][0], mu)  # gamma = 0 sends the honest mean

    def _run_rule(self, rule, adaptive):
        from scripts.triage_grid import build_rule_learner
        from src.triage.adaptive import make_adaptive_rule_learner

        participants = make_synthetic_participants(n_clients=10, n_train=60)
        learner = make_adaptive_rule_learner(build_rule_learner())(
            n_rounds=3, n_classes=2, seed=1, byzantine_ids=[0, 1], rule=rule, adaptive=adaptive)
        learner.train(participants, root_data={"X": participants[2].X_train[:20],
                                               "y": participants[2].y_train[:20]}, verbose=False)
        return learner

    def test_rule_attacker_maximizes_the_deviation_of_the_mean(self):
        a = self._run_rule("fedavg", "evade_agr")
        assert [c["lam"] for c in a.crafted] == [32.0] * 3

    @pytest.mark.parametrize("rule", ["median", "krum", "fltrust", "flame"])
    def test_rule_attacker_runs_on_each_rule(self, rule):
        from src.triage.adaptive import GAMMAS

        a = self._run_rule(rule, "evade_agruv")
        assert len(a.crafted) == 3 and all(c["lam"] in GAMMAS for c in a.crafted)

    def test_rule_attacker_rejects_triage_only_modes(self):
        with pytest.raises(ValueError):
            self._run_rule("median", "srmimic_agr")


class TestMechanism:
    def _train(self, rule, **kw):
        participants = make_synthetic_participants(n_clients=10, n_train=60)
        learner = TriageLearner(n_rounds=4, n_classes=2, seed=3, attack_type="sign_flipping",
                                byzantine_ids=[0, 1], rule=rule, **kw)
        return learner, learner.train(participants, verbose=False)

    @pytest.mark.parametrize("signals,combine,lam", [
        ([SERVER_COSINE], "any", 2.0), ([INVERSION], "any", 1.0), ([INVERSION, SERVER_COSINE], "any", 1.0),
        ([INVERSION, SERVER_COSINE], "all", 2.0)])
    def test_does_not_change_the_trajectory(self, signals, combine, lam):
        rule = dict(signals=signals, combine=combine, weighting="uniform", lam=lam)
        a, ha = self._train(TriageRule(**rule))
        b, hb = self._train(TriageRule(**rule), mechanism=True)
        np.testing.assert_array_equal(a.global_params, b.global_params)
        assert [h.global_accuracy for h in ha] == [h.global_accuracy for h in hb]
        assert len(b.round_log) == 4 and len(b.log) == 40

    def test_group_measures_add_up_to_the_applied_update(self):
        learner, _ = self._train(TriageRule([SERVER_COSINE], lam=2.0), mechanism=True)
        for r in learner.round_log:
            assert r["mass_byz"] + r["mass_hon"] == pytest.approx(1.0)
        rows = [x for x in learner.log if x["round"] == 2]
        assert sum(x["weight"] for x in rows) == pytest.approx(1.0)
        assert all(x["update_norm"] > 0 for x in rows)
        assert all((x["weight_raw"] == 0) == (not x["included"]) for x in rows)

    def test_group_measures_values(self):
        from src.triage.learner import group_measures

        updates = [np.array([1.0, 0.0]), np.array([0.0, 2.0]), np.array([3.0, 0.0])]
        m = group_measures(updates, np.array([0.0, 0.5, 0.5]), np.array([True, False, False]),
                           np.array([False, True, True]), root=np.array([1.0, 0.0]))
        assert m["mass_byz"] == 0.0 and m["norm_G_byz"] == 0.0
        assert np.isnan(m["cos_G_byz_root"])
        np.testing.assert_allclose(m["norm_G_hon"], np.linalg.norm([1.5, 1.0]))
        assert m["cos_G_hon_root"] == pytest.approx(1.5 / np.linalg.norm([1.5, 1.0]))
        assert m["fp_rate"] == 0.0 and m["fn_rate"] == 0.0

    def test_needs_record_and_no_second_stage(self):
        with pytest.raises(ValueError):
            TriageLearner(n_rounds=1, n_classes=2, rule=TriageRule([SERVER_COSINE]), record=False, mechanism=True)
        with pytest.raises(ValueError):
            TriageLearner(n_rounds=1, n_classes=2, rule=TriageRule([SERVER_COSINE]), second_stage="median",
                          mechanism=True)

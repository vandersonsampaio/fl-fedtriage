"""TRIAGE on the CNN: reproducibility, resuming, isolation of the signals from the training, and
the configurations that pair the server cosine with a model-agnostic signal."""

import numpy as np
import pytest

import scripts.triage_grid as grid
from src.fl.federated_learner import _CNNModel
from src.triage import TriageLearner, TriageRule
from src.triage.signals import INVERSION, NEG_MEDIAN_DISTANCE, SERVER_COSINE, TEMPORAL_COSINE
from tests.fixtures.mock_data import make_synthetic_participants

SHAPE = (4, 4, 1)
FACTORIAL = [f"cos_{x}_{c}{m}" for x in ("dist", "temp") for c in ("all", "any") for m in ("", "_lam1")]


@pytest.fixture(scope="module", autouse=True)
def deterministic_ops():
    import tensorflow as tf
    tf.config.experimental.enable_op_determinism()


def participants():
    return make_synthetic_participants(n_clients=6, n_features=16, n_train=64, n_test=16, seed=0)


def make(system="cos_dist_all", attack="sign_flipping", rounds=4, seed=3, **kw):
    return TriageLearner(attack_type=attack, byzantine_ids=[0, 1], rule=TriageRule(**grid.CONFIGS[system]),
                         n_rounds=rounds, n_classes=2, model_type="cnn", input_shape=SHAPE, local_epochs=2,
                         seed=seed, **kw)


def run(*args, **kw):
    learner = make(*args, **kw)
    history = learner.train(participants(), verbose=False)
    return learner.global_params, [h.global_accuracy for h in history], learner.log


class TestSharedModel:
    def test_instances_keep_their_own_parameters(self):
        p = participants()[0]
        a = _CNNModel(16, SHAPE, n_classes=2)
        b = _CNNModel(16, SHAPE, n_classes=2)
        before, proba = b.params, b.predict_proba(p.X_test)
        a.fit(p.X_train, p.y_train)
        np.testing.assert_array_equal(b.params, before)
        np.testing.assert_array_equal(b.predict_proba(p.X_test), proba)
        assert a._keras is b._keras

    def test_fit_returns_the_parameter_change(self):
        p = participants()[0]
        m = _CNNModel(16, SHAPE, n_classes=2)
        before = m.params
        delta = m.fit(p.X_train, p.y_train)
        assert np.abs(delta).max() > 0
        np.testing.assert_allclose(before + delta, m.params, rtol=0, atol=1e-12)


    def test_fit_equals_keras_fit(self):
        from tensorflow import keras
        p = participants()[0]
        X, y = p.X_train[:50], p.y_train[:50]  # 50 samples: the last mini-batch is partial
        m = _CNNModel(16, SHAPE, n_classes=2, lr=0.05, n_epochs=3, batch_size=16)
        ref = keras.models.clone_model(m._keras)
        ref.compile(optimizer=keras.optimizers.SGD(0.05), loss="sparse_categorical_crossentropy")
        ref.set_weights(m._unflatten(m.params))
        state = np.random.get_state()
        m.fit(X, y)
        np.random.set_state(state)
        for _ in range(3):
            perm = np.random.permutation(len(X))
            ref.fit(m._reshape(X)[perm], y[perm], batch_size=16, shuffle=False, verbose=0)
        np.testing.assert_allclose(m.params, np.concatenate([w.ravel() for w in ref.get_weights()]),
                                   rtol=0, atol=1e-6)


class TestReproducibility:
    def test_same_seed_same_run_and_other_seed_differs(self):
        p1, a1, l1 = run()
        p2, a2, l2 = run()
        np.testing.assert_array_equal(p1, p2)
        assert a1 == a2 and l1 == l2
        assert not np.array_equal(p1, run(seed=4)[0])

    def test_observed_signals_do_not_change_the_trajectory(self):
        system = dict(signals=[NEG_MEDIAN_DISTANCE], b=0.5, lam=2.0)
        out = []
        for observe in ((), (SERVER_COSINE, TEMPORAL_COSINE)):
            learner = TriageLearner(attack_type="sign_flipping", byzantine_ids=[0, 1], rule=TriageRule(**system),
                                    n_rounds=3, n_classes=2, model_type="cnn", input_shape=SHAPE,
                                    local_epochs=2, seed=3, observe=observe)
            learner.train(participants(), verbose=False)
            out.append(learner.global_params)
        np.testing.assert_array_equal(*out)

    def test_resumed_run_equals_uninterrupted_run(self, tmp_path, monkeypatch):
        full, accs, log = run(rounds=5)
        monkeypatch.setattr(grid, "CKPT_EVERY_SEC", 0.0)
        ckpt = str(tmp_path / "job.pkl")
        monkeypatch.setenv("TRIAGE_CKPT_STOP_AFTER", "2")
        first = make(rounds=5)
        grid.add_checkpointing(first, ckpt, [])
        with pytest.raises(SystemExit):
            first.train(participants(), verbose=False)
        monkeypatch.delenv("TRIAGE_CKPT_STOP_AFTER")
        np.random.seed(99)
        second = make(rounds=5)
        info = grid.add_checkpointing(second, ckpt, [])
        history = second.train(participants(), verbose=False)
        assert info["resumed_from"] == 2
        np.testing.assert_array_equal(second.global_params, full)
        assert [h.global_accuracy for h in history] == accs
        assert second.log == log


class TestFactorialConfigs:
    def test_pairs_differ_only_in_rule_and_memory(self):
        for x, signal in (("dist", NEG_MEDIAN_DISTANCE), ("temp", TEMPORAL_COSINE)):
            for combine in ("all", "any"):
                for suffix, lam in (("", 2.0), ("_lam1", 1.0)):
                    assert grid.CONFIGS[f"cos_{x}_{combine}{suffix}"] == dict(
                        signals=[SERVER_COSINE, signal], combine=combine, b=0.5, weighting="uniform", lam=lam)

    @pytest.mark.parametrize("system", FACTORIAL)
    def test_runs_on_the_cnn_with_and_without_attack(self, system):
        for attack in ("none", "fltrust_aligned"):
            params, accs, log = run(system, attack, rounds=2)
            assert np.all(np.isfinite(params)) and len(accs) == 2 and len(log) == 12
            assert any(r["is_byz"] for r in log) == (attack != "none")

    def test_inversion_is_rejected_on_the_cnn(self):
        assert INVERSION in grid.CONFIGS["tri_all"]["signals"]
        with pytest.raises(ValueError):
            make("tri_all")


class TestJobs:
    def test_attack_free_cells_and_threads(self, tmp_path):
        lines = grid.jobs(["bloodmnist"], ["cos_dist_all", "fltrust"], [1], 10, str(tmp_path), "cnn", False,
                          grid.ATTACKS + ["none"])
        assert len(lines) == 2 * 22
        assert sum("--attack none" in line for line in lines) == 6
        assert all("TF_NUM_INTRAOP_THREADS=1" in line and "TF_ENABLE_ONEDNN_OPTS=1" in line and "--model cnn" in line for line in lines)

    def test_logistic_command_is_unchanged(self, tmp_path):
        line = grid.jobs(["mnist"], ["cos_bin"], [1], 10, str(tmp_path), "logistic", False)[0]
        assert "OMP_NUM_THREADS=2 venv/bin/python" in line and "TF_NUM" not in line

    @pytest.mark.parametrize("rule", ["fedavg", "fltrust", "median"])
    def test_reference_rules_run_without_attack_on_the_cnn(self, rule):
        learner = grid.build_rule_learner()(attack_type="none", byzantine_ids=[0, 1], rule=rule, n_rounds=2,
                                            n_classes=2, model_type="cnn", input_shape=SHAPE, local_epochs=1, seed=3)
        assert len(learner.train(participants(), verbose=False)) == 2

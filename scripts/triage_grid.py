"""
Grid runner for TRIAGE and its references: one job = one system on one cell (dataset, α, attack)
and seed. Writes the global accuracy of every round to
<out>/raw/<dataset>/<system>/a<alpha>_<attack>_seed<seed>.csv and, with --log, the per-client
log (signals, decision, is_byz) next to it as .log.csv.gz. With --instrument (TRIAGE systems), the
per-client log without observed extra signals, plus the update norm and the raw weight of every
client, and the per-round group measures (weight mass and effective contribution of the Byzantine
and honest clients, `src.triage.learner.group_measures`) as .rounds.csv.gz; the trajectory does not
change. Existing outputs are skipped.

Systems:
  rules       fedavg, fltrust, trimmed_mean, clustering, median, krum (server update always
              computed, as in fl-gradf's C0b); fedavg_clip (the `norm_clip` rule: updates clipped
              to the median norm of the round, then averaged); flame and flame_nonoise (FLAME with
              and without its noise step, the noise seeded with the job seed)
  ceilings    ceiling_fedavg10 (no attack), oracle_fedavg8 (FedAvg over the honest clients only,
              evaluated on all 10), both once per α with attack "none"; oracle_uniform (attacked
              run in which exactly the honest clients are averaged, with uniform weights)
  TRIAGE      every entry of CONFIGS (a TriageRule configuration, plus an optional
              `second_stage` rule that aggregates the included clients, or an optional `norm_cap`
              factor k that scales included updates down to k times their median norm; `tri_all_sc`
              is `tri_all` with k = 3, block D2)

Cells: α ∈ {0.5, 0.1, 0.05} × 7 attacks, without fltrust_aligned at α ∈ {0.1, 0.05} (19 cells);
clients 0 and 1 Byzantine; root of 100 samples drawn with the seed from the server validation set.
The trigger backdoor (`backdoor_trigger`, target class 0, half of the attackers' samples poisoned)
is outside the default cells and is requested with `--attacks backdoor_trigger`; its outputs have
an extra `asr` column with the attack success rate of every round.

The attack "none" (`--attacks none`) runs a system without attack.

Root variants (`--root_size`, `--root_client`, `--root_noise`): the root can be smaller, drawn from
the training data of one honest client (an anchor client, which keeps its data) instead of the
server validation set, or have a fraction of its labels replaced by a different random class. A
non-default root appends a tag to the system name, e.g. `cos_bin@r20` or `cos_bin@c2-r100-n0.2`.

Usage (CPU):
  venv/bin/python -m scripts.triage_grid cell --dataset mnist --system sr_bin --alpha 0.1 \\
      --attack sign_flipping --seed 42 --rounds 150 --out results/<experiment>
  venv/bin/python -m scripts.triage_grid jobs --dataset mnist --systems fltrust sr_bin \\
      --seeds 42 43 --rounds 150 --out results/<experiment> > jobs.txt
  bash scripts/launch_grid.sh <experiment> jobs.txt -P 12
"""

import argparse
import os
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.triage.signals import (
    INVERSION, MEDIAN_COSINE, NEG_MEDIAN_DISTANCE, NEG_NORM, SERVER_COSINE, TEMPORAL_COSINE,
)

DATASETS = {
    "mnist": dict(n_classes=10, input_shape=(28, 28, 1)),
    "bloodmnist": dict(n_classes=8, input_shape=(28, 28, 3)),
    "cifar10": dict(n_classes=10, input_shape=(32, 32, 3)),
    # E1 option 1: frozen ImageNet ResNet-18 features (scripts/extract_backbone_features.py);
    # logistic model only, the federated model is the linear head.
    "bloodmnist_r18": dict(n_classes=8, input_shape=(512,)),
    "cifar10_r18": dict(n_classes=10, input_shape=(512,)),
}
ALPHAS = [0.5, 0.1, 0.05]
ATTACKS = ["fltrust_aligned", "trim_attack", "krum_collusion", "low_mag_backdoor",
           "sign_flipping", "gaussian_noise", "label_flipping"]
EXTRA_ATTACKS = ["backdoor_trigger"]
from src.triage.adaptive import ADAPTIVE_ATTACKS  # noqa: E402  (block C; TRIAGE systems and rules)
EXCLUDED = {(0.1, "fltrust_aligned"), (0.05, "fltrust_aligned")}
BYZ = [0, 1]
ROOT_SIZE = 100

RULES = ["fedavg", "fltrust", "trimmed_mean", "clustering", "median", "krum", "fedavg_clip", "flame",
         "flame_nonoise"]
RULE_STRATEGY = {"fedavg_clip": "norm_clip"}
SEEDED_RULES = {"flame", "flame_nonoise"}
CEILINGS = ["ceiling_fedavg10", "oracle_fedavg8", "oracle_uniform"]
NO_ATTACK = ("ceiling_fedavg10", "oracle_fedavg8")
CHEAP = [MEDIAN_COSINE, NEG_NORM, NEG_MEDIAN_DISTANCE, TEMPORAL_COSINE]
ALL_SIGNALS = [INVERSION, SERVER_COSINE] + CHEAP

CONFIGS: Dict[str, dict] = {
    "sr_only": dict(signals=[INVERSION], b=0.5, weighting="soft", lam=2.0),
    "sr_bin": dict(signals=[INVERSION], b=0.5, weighting="uniform", lam=2.0),
    "sr_b025": dict(signals=[INVERSION], b=0.25, weighting="soft", lam=2.0),
    "cosserver_only": dict(signals=[SERVER_COSINE], b=0.5, weighting="soft", lam=2.0),
    "cos_bin": dict(signals=[SERVER_COSINE], b=0.5, weighting="uniform", lam=2.0),
    "tri_any": dict(signals=[INVERSION, SERVER_COSINE], combine="any", b=0.5, weighting="uniform", lam=2.0),
    "tri_all": dict(signals=[INVERSION, SERVER_COSINE], combine="all", b=0.5, weighting="uniform", lam=2.0),
    "tri_conf": dict(signals=[INVERSION, SERVER_COSINE], combine="confidence", b=0.5, weighting="uniform",
                     lam=2.0),
    "tri_rank": dict(signals=[INVERSION, SERVER_COSINE], combine="min_rank", b=0.5, weighting="uniform",
                     lam=2.0),
    "cos_temp_any": dict(signals=[SERVER_COSINE, TEMPORAL_COSINE], combine="any", b=0.5, weighting="uniform",
                         lam=2.0),
    # Server cosine with a second signal that does not depend on the model: rule x memory.
    "cos_dist_all": dict(signals=[SERVER_COSINE, NEG_MEDIAN_DISTANCE], combine="all", b=0.5,
                        weighting="uniform", lam=2.0),
    "cos_dist_all_lam1": dict(signals=[SERVER_COSINE, NEG_MEDIAN_DISTANCE], combine="all", b=0.5,
                             weighting="uniform", lam=1.0),
    "cos_dist_any": dict(signals=[SERVER_COSINE, NEG_MEDIAN_DISTANCE], combine="any", b=0.5,
                        weighting="uniform", lam=2.0),
    "cos_dist_any_lam1": dict(signals=[SERVER_COSINE, NEG_MEDIAN_DISTANCE], combine="any", b=0.5,
                             weighting="uniform", lam=1.0),
    "cos_temp_all": dict(signals=[SERVER_COSINE, TEMPORAL_COSINE], combine="all", b=0.5,
                        weighting="uniform", lam=2.0),
    "cos_temp_all_lam1": dict(signals=[SERVER_COSINE, TEMPORAL_COSINE], combine="all", b=0.5,
                             weighting="uniform", lam=1.0),
    "cos_temp_any_lam1": dict(signals=[SERVER_COSINE, TEMPORAL_COSINE], combine="any", b=0.5,
                             weighting="uniform", lam=1.0),
    "cheap_any": dict(signals=[NEG_MEDIAN_DISTANCE, TEMPORAL_COSINE], combine="any", b=0.5, weighting="uniform",
                      lam=2.0),
    "cos_mad2": dict(signals=[SERVER_COSINE], threshold="mad", k=2.0, weighting="uniform", lam=2.0),
    "cos_mad3": dict(signals=[SERVER_COSINE], threshold="mad", k=3.0, weighting="uniform", lam=2.0),
    "tri_all_mad2": dict(signals=[INVERSION, SERVER_COSINE], combine="all", threshold="mad", k=2.0,
                         weighting="uniform", lam=2.0),
    "tri_conf_mad2": dict(signals=[INVERSION, SERVER_COSINE], combine="confidence", threshold="mad", k=2.0,
                          weighting="uniform", lam=2.0),
    "tri_all_tm": dict(signals=[INVERSION, SERVER_COSINE], combine="all", b=0.5, weighting="uniform", lam=2.0,
                       second_stage="trimmed_mean"),
    "tri_all_cl": dict(signals=[INVERSION, SERVER_COSINE], combine="all", b=0.5, weighting="uniform", lam=2.0,
                       second_stage="clustering"),
    "tri_all_clip": dict(signals=[INVERSION, SERVER_COSINE], combine="all", b=0.5, weighting="uniform", lam=2.0,
                         second_stage="norm_clip"),
    "tri_all_samples": dict(signals=[INVERSION, SERVER_COSINE], combine="all", b=0.5, weighting="samples",
                            lam=2.0),
    # Memory ablation on the F3 grid (results/f3_lam1/ADDENDUM.md): tri_all with lam = 1 (no memory).
    "tri_all_lam1": dict(signals=[INVERSION, SERVER_COSINE], combine="all", b=0.5, weighting="uniform", lam=1.0),
    # Interaction with the memory on the F3 grid (results/f3_cos_lam1/ADDENDUM.md): cos_bin with lam = 1.
    "cos_bin_lam1": dict(signals=[SERVER_COSINE], b=0.5, weighting="uniform", lam=1.0),
    # Signal combination x memory on the F3 grid (results/p3_mechanisms/ADDENDUM.md): the single SR
    # signal and the rule that excludes on either flag, without memory.
    "sr_bin_lam1": dict(signals=[INVERSION], b=0.5, weighting="uniform", lam=1.0),
    "tri_any_lam1": dict(signals=[INVERSION, SERVER_COSINE], combine="any", b=0.5, weighting="uniform", lam=1.0),
    "tri_all_soft": dict(signals=[INVERSION, SERVER_COSINE], combine="all", b=0.5, weighting="soft", lam=2.0),
    "tri_all_sc": dict(signals=[INVERSION, SERVER_COSINE], combine="all", b=0.5, weighting="uniform", lam=2.0,
                       norm_cap=3.0),
    "cos_bin_clip": dict(signals=[SERVER_COSINE], b=0.5, weighting="uniform", lam=2.0, second_stage="norm_clip"),
    "sr_bin_clip": dict(signals=[INVERSION], b=0.5, weighting="uniform", lam=2.0, second_stage="norm_clip"),
}
# Learned defenses of F4 (results/f4_learned/PREREGISTRATION.md), built as in
# scripts/determinism_check.py. `random` picks one of the 7 rules uniformly per round, through
# the same hardening layers as `gradf` (as in P1).
LEARNED = ["gradf", "fedstrategist", "adaaggrl", "tars", "adabfl", "random"]
NEEDS_PRETRAIN = {"gradf", "fedstrategist"}
# GRADF's hardening layers (gradf, random). MNIST: as published in P1. BloodMNIST: P1's rule for
# CIFAR-10 — the DP epsilon scaled by the square root of the parameter count (18,824 logistic
# parameters against MNIST's 7,850) and the input-validation bound tau set to the largest honest
# update norm observed in development (B1 logs, seeds 72–76: 15.38). Pending the author's
# confirmation before the F4 freeze.
GRADF_LAYERS = {
    "mnist": dict(magnitude_threshold=5.0, dp_epsilon=50.0),
    "bloodmnist": dict(magnitude_threshold=15.38, dp_epsilon=round(50.0 * (18824 / 7850) ** 0.5, 2)),
}
# A1: schedules counted in rounds scale with the horizon above P1's reference of 15 rounds. Only
# GRADF's epsilon-greedy decay (20 rounds) is such a schedule; TARS already decays over n_rounds.
REF_HORIZON = 15
GRADF_EPS_DECAY = 20
SYSTEMS = RULES + CEILINGS + list(CONFIGS) + LEARNED


def scaled_eps_decay(rounds: int) -> int:
    return round(GRADF_EPS_DECAY * max(rounds, REF_HORIZON) / REF_HORIZON)


def build_learned(system: str, participants, attack: str, seed: int, rounds: int, dataset: str, common: dict):
    """Returns (learner, pretraining seconds) for a learned defense of F4."""
    from src.defense.rl_selector import RLDefenseSelector
    from src.experiments.exp1_baseline import GroundTruthClassifierStub, RandomSelector, train_gradf_models
    from src.experiments.exp4_adaptive import AdaBFLLearner, TARSLearner
    from src.experiments.exp10_selector_comparison import AdaAggRLGridLearner, FedStrategistGridLearner
    from src.fl.gradf_learner import GRADFFederatedLearner

    labels = ["none", attack]
    common = dict(common, attack_type=attack, byzantine_ids=BYZ)
    classifier = selector = None
    pretrain = 0.0
    if system in NEEDS_PRETRAIN:
        t0 = time.time()
        classifier, selector, _labels, _oracle = train_gradf_models(
            participants, attack, len(BYZ) / len(participants), common["n_classes"], n_rounds=8, seed=seed)
        pretrain = time.time() - t0
        selector.epsilon_decay_rounds = scaled_eps_decay(rounds)
    if system == "gradf":
        learner = GRADFFederatedLearner(aggregation="fedavg", classifier=classifier, selector=selector,
                                        attack_labels=labels, **GRADF_LAYERS[dataset], **common)
    elif system == "random":
        learner = GRADFFederatedLearner(aggregation="fedavg", classifier=GroundTruthClassifierStub(),
                                        selector=RandomSelector(RLDefenseSelector().actions, seed=seed),
                                        attack_labels=labels, **GRADF_LAYERS[dataset], **common)
    elif system == "fedstrategist":
        learner = FedStrategistGridLearner(variant="b", shared_classifier=classifier, n_labels=len(labels), **common)
    elif system == "adaaggrl":
        learner = AdaAggRLGridLearner(feature_extractor="random", dataset=dataset, **common)
    elif system == "tars":
        learner = TARSLearner(attack_sequence=[attack], **common)
    elif system == "adabfl":
        learner = AdaBFLLearner(attack_sequence=[attack], **common)
    else:
        raise ValueError(f"unknown learned defense {system!r}")
    return learner, pretrain


def instrument_server_time(learner) -> List[float]:
    """Records, per round, the server time: the wall time of the round minus the time spent
    computing the clients' updates (local training and the attack simulation). It wraps the
    instance's `_run_round` and `_compute_param_updates` and the module-level
    `compute_param_updates_auto` (informed attacks); it uses no randomness, so trajectories do not
    change. The per-round test evaluation stays inside the server time, the same for every system."""
    import src.fl.attacked_learner as al

    learner._client_seconds = 0.0
    learner._in_client = False
    out: List[float] = []

    def guard(fn):
        def wrapped(*a, **k):
            if learner._in_client:
                return fn(*a, **k)
            learner._in_client = True
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                learner._client_seconds += time.perf_counter() - t0
                learner._in_client = False
        return wrapped

    learner._client_guard = guard
    learner._compute_param_updates = guard(learner._compute_param_updates)
    _patch_auto_updates(al)
    run = learner._run_round

    def timed(round_num, participants, root_data):
        learner._client_seconds = 0.0
        t0 = time.perf_counter()
        res = run(round_num, participants, root_data)
        out.append(time.perf_counter() - t0 - learner._client_seconds)
        return res

    learner._run_round = timed
    return out


CKPT_EVERY_SEC = float(os.environ.get("TRIAGE_CKPT_EVERY_SEC", "120"))


def add_checkpointing(learner, ckpt: str, server_sec: List[float]) -> dict:
    """Saves the learner's state to `ckpt` at the start of a round, at most every CKPT_EVERY_SEC
    seconds, and resumes from it: the rounds already done are replayed from the saved results (no
    computation, no `_after_round`), then the saved state (instance attributes, the numpy and
    Python RNG states, the server times) is restored before the next round runs, so a resumed run
    gives the same trajectory as an uninterrupted one. Wraps instance attributes only; uses no
    randomness. Returns a dict with the round resumed from (`resumed_from`, 0 if none)."""
    import pickle
    import random
    import types

    info = {"resumed_from": 0}
    saved = None
    if os.path.exists(ckpt):
        with open(ckpt, "rb") as fh:
            saved = pickle.load(fh)
        info["resumed_from"] = saved["round"]
    run, after = learner._run_round, learner._after_round
    last = {"t": time.time()}

    def state():
        return {k: v for k, v in learner.__dict__.items()
                if not isinstance(v, (types.FunctionType, types.MethodType))}

    def wrapped(round_num, participants, root_data):
        if saved is not None and round_num <= saved["round"]:
            return saved["state"]["history"][round_num - 1]
        if saved is not None and round_num == saved["round"] + 1 and not info.get("restored"):
            learner.__dict__.update(saved["state"])
            np.random.set_state(saved["np"])
            random.setstate(saved["py"])
            server_sec[:] = saved["server_sec"]
            info["restored"] = True
        if round_num > 1 and time.time() - last["t"] >= CKPT_EVERY_SEC:
            blob = {"round": round_num - 1, "state": state(), "np": np.random.get_state(),
                    "py": random.getstate(), "server_sec": list(server_sec)}
            os.makedirs(os.path.dirname(ckpt), exist_ok=True)
            with open(ckpt + ".tmp", "wb") as fh:
                pickle.dump(blob, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(ckpt + ".tmp", ckpt)
            last["t"] = time.time()
            stop = os.environ.get("TRIAGE_CKPT_STOP_AFTER")  # test hook: exit right after saving
            if stop and round_num - 1 >= int(stop):
                raise SystemExit(75)
        return run(round_num, participants, root_data)

    def after_wrapped(result, participants):
        if saved is not None and result.round_num <= saved["round"]:
            return None
        return after(result, participants)

    learner._run_round = wrapped
    learner._after_round = after_wrapped
    return info


def _patch_auto_updates(al):
    import importlib

    orig = al.compute_param_updates_auto
    if getattr(orig, "_timed", False):
        return

    def auto(learner, *a, **k):
        g = getattr(learner, "_client_guard", None)
        return g(orig)(learner, *a, **k) if g else orig(learner, *a, **k)

    auto._timed = True
    for name in ("src.fl.attacked_learner", "src.fl.gradf_learner", "src.triage.learner",
                 "src.experiments.exp10_selector_comparison"):
        mod = importlib.import_module(name)
        if getattr(mod, "compute_param_updates_auto", None) is orig:
            mod.compute_param_updates_auto = auto


def cells(attacks: Optional[List[str]] = None):
    return [(a, t) for a in ALPHAS for t in (attacks or ATTACKS) if (a, t) not in EXCLUDED]


def split_name(alpha: float) -> str:
    return "non_iid" if alpha == 0.5 else f"non_iid_a{alpha}"


def root_tag(size: int = ROOT_SIZE, client: Optional[int] = None, noise: float = 0.0) -> str:
    if size == ROOT_SIZE and client is None and noise == 0.0:
        return ""
    parts = ([f"c{client}"] if client is not None else []) + [f"r{size}"] + ([f"n{noise}"] if noise else [])
    return "@" + "-".join(parts)


def make_root(participants, server_root: Dict, size: int, client: Optional[int], noise: float, n_classes: int,
              seed: int) -> Dict:
    """Root dataset: `size` samples from the server validation set or, with `client`, from that
    client's training data; then a fraction `noise` of the labels replaced by another class."""
    rng = np.random.default_rng(seed)
    if client is None:
        X, y = server_root["X"], server_root["y"]
    else:
        if client in BYZ:
            raise ValueError(f"the anchor client must be honest, got {client}")
        X, y = participants[client].X_train, participants[client].y_train
    idx = rng.choice(len(y), size=min(size, len(y)), replace=False)
    X, y = X[idx], y[idx].copy()
    if noise:
        flip = rng.random(len(y)) < noise
        y[flip] = (y[flip] + rng.integers(1, n_classes, flip.sum())) % n_classes
    return {"X": X, "y": y}


def output_path(out: str, dataset: str, system: str, alpha: float, attack: str, seed: int) -> str:
    return f"{out}/raw/{dataset}/{system}/a{alpha}_{attack}_seed{seed}.csv"


def build_rule_learner():
    from src.experiments.exp10_selector_comparison import _make_arsenal_strategy
    from src.fl.attacked_learner import AttackedFederatedLearner, compute_param_updates_auto
    from src.fl.federated_learner import RoundResult, _STRATEGIES

    class RuleLearner(AttackedFederatedLearner):
        def __init__(self, *args, rule: str, **kwargs):
            kwargs.setdefault("aggregation", "fedavg")
            super().__init__(*args, **kwargs)
            self.rule = rule
            self._seeded = _STRATEGIES[rule](seed=self.seed) if rule in SEEDED_RULES else None

        def _run_round(self, round_num, participants, root_data):
            active = self._is_active(round_num)
            updates, is_byz = compute_param_updates_auto(self, participants, active, root_data)
            root = root_data or self._carve_root(participants[0])
            server_update = self._fit_server(self._make_model(participants[0].n_features), root, participants)
            strategy = self._seeded or _make_arsenal_strategy(self.rule, sum(is_byz))
            delta, _ = strategy.aggregate(
                updates, sample_sizes=[p.n_train for p in participants], server_update=server_update)
            self._global_params = self._global_params + delta
            per_acc = {p.id: self._make_model(p.n_features).accuracy(p.X_test, p.y_test) for p in participants}
            return RoundResult(round_num, float(np.mean(list(per_acc.values()))), per_acc)

    return RuleLearner


def build_oracle_learner():
    from src.fl.attacked_learner import AttackedFederatedLearner, compute_param_updates_auto
    from src.fl.federated_learner import RoundResult

    class OracleUniformLearner(AttackedFederatedLearner):
        """Attacked run in which exactly the honest clients are averaged, with uniform weights."""

        def __init__(self, *args, **kwargs):
            kwargs.setdefault("aggregation", "fedavg")
            super().__init__(*args, **kwargs)

        def _run_round(self, round_num, participants, root_data):
            active = self._is_active(round_num)
            updates, _ = compute_param_updates_auto(self, participants, active, root_data)
            honest = [u for i, u in enumerate(updates) if i not in self.byzantine_ids]
            self._global_params = self._global_params + np.mean(honest, axis=0)
            per_acc = {p.id: self._make_model(p.n_features).accuracy(p.X_test, p.y_test) for p in participants}
            return RoundResult(round_num, float(np.mean(list(per_acc.values()))), per_acc)

    class OracleFedAvg8Learner(AttackedFederatedLearner):
        """FedAvg over the honest clients only, without attack; accuracy measured on `eval_on`."""

        def __init__(self, *args, eval_on, **kwargs):
            super().__init__(*args, **kwargs)
            self.eval_on = eval_on

        def _run_round(self, round_num, participants, root_data):
            rr = super()._run_round(round_num, participants, root_data)
            m = self._make_model(participants[0].n_features)
            rr.global_accuracy = float(np.mean([m.accuracy(p.X_test, p.y_test) for p in self.eval_on]))
            return rr

    return OracleUniformLearner, OracleFedAvg8Learner


def steps_tag(server_steps: str = "native") -> str:
    return "" if server_steps == "native" else f"@st{server_steps}"


def run_job(dataset: str, system: str, alpha: float, attack: str, seed: int, rounds: int, out: str,
            model: str = "logistic", log: bool = False, root_size: int = ROOT_SIZE,
            root_client: Optional[int] = None, root_noise: float = 0.0,
            server_steps: str = "native", instrument: bool = False) -> Optional[str]:
    from src.fl.attacked_learner import AttackedFederatedLearner
    from src.triage import TriageLearner, TriageRule
    from src.utils.data_loader import load_dataset_participants

    name = system + root_tag(root_size, root_client, root_noise) + steps_tag(server_steps)
    path = output_path(out, dataset, name, alpha, attack, seed)
    if os.path.exists(path):
        print(f"{path} already exists, skipping")
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    participants, server_root = load_dataset_participants(dataset, split_name(alpha), 10)
    n_classes = DATASETS[dataset]["n_classes"]
    root = make_root(participants, server_root, root_size, root_client, root_noise, n_classes, seed)
    common = dict(n_rounds=rounds, n_classes=n_classes, n_classes_data=n_classes, seed=seed,
                  model_type=model, input_shape=DATASETS[dataset]["input_shape"], server_steps=server_steps)
    if model == "cnn":
        import tensorflow as tf
        tf.config.experimental.enable_op_determinism()
    t0 = time.time()
    learner = None
    pretrain = 0.0
    if system in LEARNED:
        learner, pretrain = build_learned(system, participants, attack, seed, rounds, dataset, common)
    elif attack in ADAPTIVE_ATTACKS and system not in CONFIGS and system not in RULES:
        raise ValueError(f"adaptive attacks are implemented for the TRIAGE systems and the rules, not {system!r}")
    elif system in RULES and attack in ADAPTIVE_ATTACKS:
        from src.triage.adaptive import make_adaptive_rule_learner
        learner = make_adaptive_rule_learner(build_rule_learner())(
            adaptive=attack, byzantine_ids=BYZ, rule=RULE_STRATEGY.get(system, system), **common)
    elif system in RULES:
        learner = build_rule_learner()(attack_type=attack, byzantine_ids=BYZ, rule=RULE_STRATEGY.get(system, system),
                                       **common)
    elif system == "ceiling_fedavg10":
        learner = AttackedFederatedLearner(attack_type="none", byzantine_ids=BYZ, aggregation="fedavg", **common)
    elif system == "oracle_fedavg8":
        learner = build_oracle_learner()[1](attack_type="none", byzantine_ids=[], aggregation="fedavg",
                                            eval_on=participants, **common)
    elif system == "oracle_uniform":
        learner = build_oracle_learner()[0](attack_type=attack, byzantine_ids=BYZ, **common)
    elif system in CONFIGS:
        observe = [s for s in ALL_SIGNALS if s != INVERSION or model == "logistic"] if log and not instrument else []
        mech = dict(mechanism=True) if instrument else {}
        log = log or instrument
        cfg = dict(CONFIGS[system])
        second_stage = cfg.pop("second_stage", None)
        norm_cap = cfg.pop("norm_cap", None)
        if attack in ADAPTIVE_ATTACKS:
            from src.triage.adaptive import AdaptiveTriageLearner
            learner = AdaptiveTriageLearner(adaptive=attack, byzantine_ids=BYZ, rule=TriageRule(**cfg), record=log,
                                            observe=observe, second_stage=second_stage, norm_cap=norm_cap,
                                            **mech, **common)
        else:
            learner = TriageLearner(attack_type=attack, byzantine_ids=BYZ, rule=TriageRule(**cfg), record=log,
                                    observe=observe, second_stage=second_stage, norm_cap=norm_cap, **mech,
                                    **common)
    else:
        raise ValueError(f"unknown system {system!r}")
    if instrument and system not in CONFIGS:
        raise ValueError("--instrument applies to the TRIAGE systems only")
    server_sec = instrument_server_time(learner)
    ckpt = os.path.join(out, "ckpt", os.path.relpath(path, out) + ".pkl")
    ck = add_checkpointing(learner, ckpt, server_sec)
    trained_on = [p for i, p in enumerate(participants) if i not in BYZ] if system == "oracle_fedavg8" else participants
    history = learner.train(trained_on, root_data=root, verbose=False)
    accs = [h.global_accuracy for h in history]
    sec = time.time() - t0
    df = pd.DataFrame({"dataset": dataset, "model": model, "system": name, "alpha": alpha,
                       "attack_type": attack, "seed": seed, "round": np.arange(1, len(accs) + 1),
                       "accuracy": accs, "sec": sec, "server_steps": server_steps,
                       "server_sec": server_sec, "pretrain_sec": pretrain})
    if ck["resumed_from"]:
        df["resumed_from"] = ck["resumed_from"]  # `sec` then counts only the time after the resume
    if getattr(learner, "crafted", None):
        df["adaptive_lam"] = [c["lam"] for c in learner.crafted] if len(learner.crafted) == len(df) else np.nan
        df["adaptive_kappa"] = [c["kappa"] for c in learner.crafted] if len(learner.crafted) == len(df) else np.nan
    if attack in EXTRA_ATTACKS:
        df["asr"] = [h.attack_success_rate for h in history]
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    if log and getattr(learner, "log", None):
        pd.DataFrame(learner.log).to_csv(path.replace(".csv", ".log.csv.gz"), index=False)
    if instrument:
        pd.DataFrame(learner.round_log).to_csv(path.replace(".csv", ".rounds.csv.gz"), index=False)
    os.replace(tmp, path)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    print(f"{dataset} {system} α={alpha} {attack} seed={seed}: acc={accs[-1]:.4f}"
          + (f" asr={df.asr.iloc[-1]:.4f}" if "asr" in df else "") + f" ({sec:.0f}s)", flush=True)
    return path


def jobs(datasets: List[str], systems: List[str], seeds: List[int], rounds: int, out: str,
         model: str, log: bool, attacks: Optional[List[str]] = None, root_size: int = ROOT_SIZE,
         root_client: Optional[int] = None, root_noise: float = 0.0, server_steps: str = "native",
         instrument: bool = False) -> List[str]:
    lines = []
    base = 'CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 venv/bin/python -m scripts.triage_grid cell'
    if model == "cnn":
        # oneDNN is off by default on CPUs without AVX-512 and changes both the speed and the rounding.
        base = base.replace("OMP_NUM_THREADS=2", "OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 "
                                                 "TF_NUM_INTEROP_THREADS=1 TF_ENABLE_ONEDNN_OPTS=1")
    tag = root_tag(root_size, root_client, root_noise) + steps_tag(server_steps)
    root_args = (f" --root_size {root_size}" + (f" --root_client {root_client}" if root_client is not None else "")
                 + (f" --root_noise {root_noise}" if root_noise else "")
                 + (f" --server_steps {server_steps}" if server_steps != "native" else "")) if tag else ""
    for dataset in datasets:
        for system in systems:
            for seed in seeds:
                todo = [(a, "none") for a in ALPHAS] if system in NO_ATTACK else cells(attacks)
                for alpha, attack in todo:
                    if os.path.exists(output_path(out, dataset, system + tag, alpha, attack, seed)):
                        continue
                    lines.append(f"{base} --dataset {dataset} --system {system} --alpha {alpha} --attack {attack} "
                                 f"--seed {seed} --rounds {rounds} --out {out} --model {model}"
                                 + root_args + (" --log" if log else "") + (" --instrument" if instrument else ""))
    return lines


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cell")
    c.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    c.add_argument("--system", required=True, choices=SYSTEMS)
    c.add_argument("--alpha", type=float, required=True)
    c.add_argument("--attack", required=True, choices=ATTACKS + EXTRA_ATTACKS + ADAPTIVE_ATTACKS + ["none"])
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--rounds", type=int, default=150)
    c.add_argument("--model", default="logistic", choices=["logistic", "cnn"])
    c.add_argument("--log", action="store_true")
    c.add_argument("--instrument", action="store_true")
    c.add_argument("--out", required=True)
    j = sub.add_parser("jobs")
    j.add_argument("--datasets", nargs="+", default=["mnist"], choices=sorted(DATASETS))
    j.add_argument("--systems", nargs="+", required=True, choices=SYSTEMS)
    j.add_argument("--seeds", type=int, nargs="+", required=True)
    j.add_argument("--attacks", nargs="+", default=None, choices=ATTACKS + EXTRA_ATTACKS + ADAPTIVE_ATTACKS + ["none"])
    j.add_argument("--rounds", type=int, default=150)
    j.add_argument("--model", default="logistic", choices=["logistic", "cnn"])
    j.add_argument("--log", action="store_true")
    j.add_argument("--instrument", action="store_true")
    j.add_argument("--out", required=True)
    for q in (c, j):
        q.add_argument("--root_size", type=int, default=ROOT_SIZE)
        q.add_argument("--root_client", type=int, default=None)
        q.add_argument("--root_noise", type=float, default=0.0)
        q.add_argument("--server_steps", default="native")
    a = p.parse_args()
    root = dict(root_size=a.root_size, root_client=a.root_client, root_noise=a.root_noise,
                server_steps=a.server_steps)
    if a.cmd == "cell":
        run_job(a.dataset, a.system, a.alpha, a.attack, a.seed, a.rounds, a.out, a.model, a.log, **root,
                instrument=a.instrument)
    else:
        print("\n".join(jobs(a.datasets, a.systems, a.seeds, a.rounds, a.out, a.model, a.log, a.attacks, **root,
                              instrument=a.instrument)))


if __name__ == "__main__":
    main()

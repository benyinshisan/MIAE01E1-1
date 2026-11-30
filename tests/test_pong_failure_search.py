"""Focused tests for failure collection, manifests and the three search arms.

The shared arena is not imported at module load.  Every environment interaction
here uses a deterministic fake that follows the documented API, so the tests do
not need PettingZoo, ALE or a GPU.
"""

from __future__ import annotations

import hashlib
import json
import threading

import numpy as np
import pytest
import torch

import miae01_dqn.pong_failure_search as search
from miae01_dqn.network import QNetwork


# ---------------------------------------------------------------------------
# fake shared arena
# ---------------------------------------------------------------------------
def _fake_obs(seed: int, prefix=()) -> np.ndarray:
    digest = hashlib.sha256(f"{int(seed)}:{tuple(map(tuple, prefix))}".encode()).digest()
    obs = np.zeros(search.STACK_SHAPE, dtype=np.uint8)
    obs.reshape(-1)[: len(digest)] = np.frombuffer(digest, dtype=np.uint8)
    return obs


class FakeArena:
    def __init__(self, max_frames: int = 18_000, event_plan=None):
        self.max_frames = int(max_frames)
        self.event_plan = dict(event_plan or {})
        self.seed = 0
        self.steps = 0
        self.frames = 0
        self.score = (0, 0)
        self._obs = np.zeros(search.STACK_SHAPE, dtype=np.uint8)
        self.rgb_frame = np.zeros((210, 160, 3), dtype=np.uint8)

    def reset(self, seed: int, prefix=()):
        self.seed = int(seed)
        self.steps = 0
        self.history = tuple(tuple(pair) for pair in prefix)
        self.frames = len(self.history) * search.FRAME_REPEAT
        self.score = (0, 0)
        self._obs = _fake_obs(self.seed, self.history)
        return self._obs.copy()

    @property
    def rgb(self):
        return self.rgb_frame

    def step(self, right: int, left: int):
        self.steps += 1
        self.frames += search.FRAME_REPEAT
        self.history = self.history + ((int(right), int(left)),)
        self._obs = _fake_obs(self.seed, self.history)
        event = None
        right_reward = 0.0
        left_reward = 0.0
        if self.steps in self.event_plan:
            event, new_score = self.event_plan[self.steps]
            right_reward = float(new_score[0] - self.score[0])
            left_reward = float(new_score[1] - self.score[1])
            self.score = tuple(new_score)
        truncated = self.frames >= self.max_frames
        info = {"event": event, "score": self.score, "frames": self.frames}
        return self._obs.copy(), right_reward, left_reward, False, truncated, info

    def close(self):
        return None


def factory_for(event_plan=None, max_frames=18_000):
    def factory(max_frames: int = max_frames):
        return FakeArena(max_frames=max_frames, event_plan=event_plan)

    return factory


def _case(case_id, seed, prefix=(), failure=False, split="search", features=None):
    return {
        "id": case_id,
        "split": split,
        "seed": seed,
        "prefix": [list(pair) for pair in prefix],
        "failure": failure,
        "obs_sha256": search.obs_sha256(_fake_obs(seed, prefix)),
        "family": search.case_family(case_id),
        "features": features,
    }


# ---------------------------------------------------------------------------
# validation and manifest invariants
# ---------------------------------------------------------------------------
def test_validate_prefix_rejects_malformed_and_out_of_range():
    assert search.validate_prefix([[0, 1], [5, 2]]) == ((0, 1), (5, 2))
    with pytest.raises(search.PrefixError):
        search.validate_prefix([[0]])
    with pytest.raises(search.PrefixError):
        search.validate_prefix([[0, 6]])
    with pytest.raises(search.PrefixError):
        search.validate_prefix([[0, True]])
    with pytest.raises(search.PrefixError):
        search.validate_prefix("not-a-prefix")
    with pytest.raises(search.PrefixError):
        search.validate_prefix([[0, 1]], max_steps=0)


def test_manifest_enforces_grouped_split_and_observation_dedup():
    a = _case("famA:0", 10)
    b = _case("famA:1", 11)
    c = _case("famB:0", 12, split="holdout")
    manifest = search.make_manifest("a" * 64, [a, b, c])
    assert manifest["schema_version"] == 1
    assert [case["id"] for case in manifest["cases"]] == ["famA:0", "famA:1", "famB:0"]

    split_conflict = dict(b, split="holdout")
    with pytest.raises(search.ManifestError, match="appears in both"):
        search.make_manifest("a" * 64, [a, split_conflict])

    duplicate = _case("famC:0", 13)
    duplicate["obs_sha256"] = a["obs_sha256"]
    with pytest.raises(search.ManifestError, match="duplicate pre-fork observation"):
        search.make_manifest("a" * 64, [a, duplicate])

    with pytest.raises(search.ManifestError, match="reserved calibration"):
        search.make_manifest("a" * 64, [_case("famD:0", 61_000)])

    bad_prefix = _case("famE:0", 14, prefix=((9, 9),))
    with pytest.raises(search.ManifestError):
        search.make_manifest("a" * 64, [bad_prefix])


def test_validate_manifest_requires_exact_schema():
    manifest = search.make_manifest("a" * 64, [_case("famA:0", 10)])
    extra = json.loads(json.dumps(manifest))
    extra["cases"][0]["family"] = "famA"
    with pytest.raises(search.ManifestError, match="exactly"):
        search.validate_manifest(extra)


def test_atomic_manifest_concurrent_appends_are_not_lost(tmp_path):
    path = tmp_path / "manifest.json"
    target = "b" * 64
    cases = [
        _case(f"fam{i:02d}:0", 100 + i, split=("development", "search", "holdout")[i % 3])
        for i in range(12)
    ]
    errors = []

    def writer(case):
        try:
            search.append_manifest_cases(path, target, [case])
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(case,)) for case in cases]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    manifest = search.read_manifest(path)
    assert len(manifest["cases"]) == len(cases)
    assert {case["id"] for case in manifest["cases"]} == {case["id"] for case in cases}
    assert not list(tmp_path.glob("*.tmp"))


def test_fresh_evaluation_seeds_skip_reserved_range():
    seeds = search.fresh_evaluation_seeds([], 5, start=60_999)
    assert seeds == [60_999, 61_064, 61_065, 61_066, 61_067]
    assert all(not search.is_excluded_seed(seed) for seed in seeds)


def test_default_families_cover_development_and_search_without_reserved_seeds():
    families = search._default_families(8, 1)
    splits = {search.assign_split(family.family_id) for family in families}
    assert {"development", "search"} <= splits
    assert all(not search.is_excluded_seed(family.seed) for family in families)
    assert len({family.family_id for family in families}) == len(families)


# ---------------------------------------------------------------------------
# classifier and features
# ---------------------------------------------------------------------------
def test_features_are_deterministic_and_shape_stable():
    stack = np.zeros(search.STACK_SHAPE, dtype=np.uint8)
    stack[-1, 40:44, 40:44] = 255
    first = search.features_from_stack(stack)
    second = search.features_from_stack(stack)
    assert first.shape == (76,)
    np.testing.assert_array_equal(first, second)
    other = stack.copy()
    other[-1, 10:14, 10:14] = 255
    assert not np.allclose(first, search.features_from_stack(other))
    with pytest.raises(ValueError):
        search.features_from_stack(np.zeros((4, 84, 80), dtype=np.uint8))


def test_classifier_is_deterministic_separable_and_reports_counts():
    features = np.array(
        [[-2.0, -2.0], [-1.8, -2.1], [-2.2, -1.7], [-1.9, -1.8],
         [2.0, 2.0], [1.8, 2.1], [2.2, 1.7], [1.9, 1.8]],
        dtype=np.float64,
    )
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    first = search.fit_classifier(features, labels, epochs=400)
    second = search.fit_classifier(features, labels, epochs=400)
    np.testing.assert_array_equal(first.coefficients, second.coefficients)
    probabilities = first.predict_proba(features)
    assert np.all(probabilities[labels == 1] > 0.5)
    assert np.all(probabilities[labels == 0] < 0.5)

    model, report = search.fit_and_calibrate(features, labels, epochs=400)
    assert model.meta["n_train"] == 8
    assert report["n"] == 2
    assert report["train_rows"] == 6
    assert report["calibration_rows"] == 2
    assert report["final"]["n_positive"] == 4


def test_single_class_fit_returns_constant_probability():
    features = np.zeros((4, 3), dtype=np.float64)
    model = search.fit_classifier(features, np.zeros(4, dtype=np.int64), epochs=10)
    probabilities = model.predict_proba(features)
    assert np.all(probabilities < 0.5)


# ---------------------------------------------------------------------------
# trial labels: normal points only
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "event_plan, expected_outcome, expected_label",
    [
        ({2: ("normal_point", (0, 1))}, "target_conceded", True),
        ({2: ("normal_point", (1, 0))}, "target_scored", False),
        ({2: ("serve_penalty", (0, 1))}, "serve_penalty", None),
        ({2: ("ambiguous", (0, 0))}, "ambiguous", None),
        ({2: ("normal_point", (1, 1))}, "ambiguous_normal_point", None),
    ],
)
def test_trial_label_uses_scoreboard_delta_not_raw_reward(
    event_plan, expected_outcome, expected_label
):
    case = _case("famT:0", 30)
    result = search.run_trial(
        factory_for(event_plan, max_frames=100),
        case,
        policy=lambda obs: 0,
        opponent=lambda arena: 0,
        max_frames=100,
    )
    assert result.outcome == expected_outcome
    assert result.label is expected_label
    assert result.failure is (expected_label is True)
    assert result.prefix_steps == 0
    assert result.frames == 8


def test_trial_scores_serve_penalty_separately_and_truncation_as_unlabeled():
    case = _case("famT:1", 31)
    truncated = search.run_trial(
        factory_for(None, max_frames=8),
        case,
        policy=lambda obs: 0,
        opponent=lambda arena: 0,
        max_frames=8,
    )
    assert truncated.outcome == "truncated"
    assert truncated.label is None


def test_trial_rejects_replay_mismatch():
    case = _case("famT:2", 32)
    case["obs_sha256"] = "0" * 64
    result = search.run_trial(
        factory_for(None, max_frames=100),
        case,
        policy=lambda obs: 0,
        opponent=lambda arena: 0,
    )
    assert result.outcome == "replay_mismatch"
    assert result.label is None


def test_prefix_replay_checks_zero_zero_and_reset_equivalence():
    factory = factory_for(None, max_frames=100)
    digest = search.replay_prefix(factory, 40, [[0, 1], [2, 3]], verify_reset=True)
    assert len(digest) == 64

    with pytest.raises(search.PrefixError, match="event"):
        search.replay_prefix(
            factory_for({2: ("normal_point", (0, 1))}, max_frames=100),
            41,
            [[0, 0], [0, 0]],
            verify_reset=False,
        )


# ---------------------------------------------------------------------------
# collection and resumable checkpoint
# ---------------------------------------------------------------------------
def test_collection_uses_normal_point_labels_dedup_and_resume(tmp_path):
    manifest_path = tmp_path / "cases.json"
    families = [
        search.OpeningFamily("famA", 50),
        search.OpeningFamily("famB", 51),
    ]
    kwargs = dict(
        families=families,
        variants_per_family=1,
        prefix_max_steps=0,
        max_attempts_per_variant=1,
        max_frames=100,
        seed=7,
        checkpoint_path=manifest_path,
        resume=True,
    )
    factory = factory_for({2: ("normal_point", (0, 1))}, max_frames=100)
    manifest, report = search.collect_manifest(
        factory, "c" * 64, lambda obs: 0, opponent=lambda arena: 0, **kwargs
    )
    assert len(manifest["cases"]) == 2
    assert report["new_cases"] == 2
    assert report["outcomes"] == {"target_conceded": 2}
    assert all(case["failure"] for case in manifest["cases"])
    assert all(case["split"] == search.assign_split(search.case_family(case["id"]))
               for case in manifest["cases"])

    # Resume is idempotent: completed family variants are not repeated.
    manifest2, report2 = search.collect_manifest(
        factory, "c" * 64, lambda obs: 0, opponent=lambda arena: 0, **kwargs
    )
    assert report2["resumed_cases"] == 2
    assert report2["new_cases"] == 0
    assert manifest2 == manifest
    assert not list(tmp_path.glob("*.tmp"))


def test_collection_excludes_unlabeled_outcomes_from_manifest(tmp_path):
    manifest, report = search.collect_manifest(
        factory_for({2: ("serve_penalty", (0, 1))}, max_frames=100),
        "d" * 64,
        lambda obs: 0,
        opponent=lambda arena: 0,
        families=[search.OpeningFamily("famP", 52)],
        variants_per_family=1,
        prefix_max_steps=0,
        max_attempts_per_variant=1,
        max_frames=100,
        seed=3,
    )
    assert manifest["cases"] == []
    assert report["unlabeled"] == 1
    assert report["outcomes"] == {"serve_penalty": 1}


# ---------------------------------------------------------------------------
# search arms and family-frozen mutation
# ---------------------------------------------------------------------------
def _search_cases():
    development = [
        _case(f"devA:{i}", 200 + i, split="development", failure=bool(i % 2),
              features=np.array([[-2.0], [2.0], [-1.8], [1.9]][i], dtype=np.float64))
        for i in range(4)
    ]
    search_pool = [
        _case(f"searchA:{i}", 300 + i, split="search", failure=(i in (0, 3)),
              features=np.array([[2.5], [-2.4], [1.0], [2.2], [-0.5], [0.1]][i], dtype=np.float64))
        for i in range(6)
    ]
    return development + search_pool


def test_search_arms_have_equal_real_trial_counts_and_cost():
    cases = _search_cases()
    results = search.run_search_comparison(
        cases,
        arena_factory=factory_for({2: ("normal_point", (0, 1))}, max_frames=100),
        policy=lambda obs: 0,
        opponent=lambda arena: 0,
        k=2,
        seed=3,
        max_frames=100,
        classifier_epochs=100,
    )
    assert results["counts"]["k_real_trials_per_arm"] == 2
    assert set(results["arms"]) == {"uniform", "top_k", "failure_mutation"}
    for arm in results["arms"].values():
        assert arm["trials"] == 2
        assert arm["labeled_trials"] == 2
        assert arm["cost"]["real_trials"] == 2
        assert arm["cost"]["proposal_cap"] == 8
        assert arm["failure_fraction"]["denominator"] == 2
    assert results["final_evaluation_seeds"] == []


def test_top_k_uses_surrogate_ranking_and_uniform_is_reproducible():
    pool = _search_cases()[4:]
    for index, case in enumerate(pool):
        case["features"] = np.array([float(index)], dtype=np.float64)
        case["failure"] = bool(index == 0)
    model, _ = search.fit_and_calibrate(
        np.array([[-2.0], [-1.0], [1.0], [2.0]]),
        np.array([0, 0, 1, 1]),
        epochs=100,
    )
    top = search._propose_top_k(pool, 2, model)
    probabilities = model.predict_proba(np.array([[float(i)] for i in range(len(pool))]))
    expected = sorted(range(len(pool)), key=lambda i: (-float(probabilities[i]), pool[i]["id"]))[:2]
    assert [case["id"] for case in top] == [pool[i]["id"] for i in expected]

    first = search._propose_uniform(pool, 3, np.random.default_rng(9))
    second = search._propose_uniform(pool, 3, np.random.default_rng(9))
    assert [case["id"] for case in first] == [case["id"] for case in second]


def test_mutation_preserves_parent_family_split_and_seed():
    pool = [
        _case("searchA:0", 400, prefix=((0, 0), (1, 1)), split="search", failure=True),
        _case("searchA:1", 401, prefix=((2, 2),), split="search", failure=True),
    ]
    for case in pool:
        case["features"] = np.array([[1.0]])
    model, _ = search.fit_and_calibrate(
        np.array([[0.0], [1.0]]), np.array([0, 1]), epochs=20
    )
    proposals = search._propose_mutations(
        pool, 4, model=model, rng=np.random.default_rng(0), proposal_cap=16
    )
    assert len(proposals) == 4
    for proposal in proposals:
        parent_id = proposal.get("parent_id")
        if parent_id is None:
            continue
        parent = next(case for case in pool if case["id"] == parent_id)
        assert proposal["split"] == parent["split"] == "search"
        assert proposal["family"] == parent["family"]
        assert proposal["seed"] == parent["seed"]

    with pytest.raises(search.ManifestError, match="expected 'search'"):
        search._propose_mutations(
            [_case("devA:0", 402, split="development", failure=True, features=np.array([[1.0]]))],
            1,
            model=model,
            rng=np.random.default_rng(0),
            proposal_cap=2,
        )


# ---------------------------------------------------------------------------
# policy loader and primitive tracker (local fallbacks; CLI uses shared arena)
# ---------------------------------------------------------------------------
def test_load_pong_policy_verifies_sha_and_exposes_reproducible_rng(tmp_path):
    torch.manual_seed(0)
    model = QNetwork(search.STACK_SHAPE, search.N_ACTIONS)
    path = tmp_path / "agent.pt"
    torch.save({"policy": model.state_dict()}, path)
    digest = search.sha256_file(path)

    policy = search.load_pong_policy(path, digest, epsilon=0.0, seed=5)
    stack = np.zeros(search.STACK_SHAPE, dtype=np.uint8)
    assert isinstance(policy(stack), int)
    assert 0 <= policy(stack) < search.N_ACTIONS
    assert policy.rng is not None

    random_a = search.load_pong_policy(path, digest, epsilon=1.0, seed=7)
    random_b = search.load_pong_policy(path, digest, epsilon=1.0, seed=7)
    assert [random_a(stack) for _ in range(8)] == [random_b(stack) for _ in range(8)]

    with pytest.raises(search.PolicyError, match="SHA-256 mismatch"):
        search.load_pong_policy(path, "0" * 64)


def test_ball_tracker_uses_inspected_up_down_actions():
    arena = FakeArena()
    frame = np.zeros((210, 160, 3), dtype=np.uint8)
    frame[80:84, 8:12] = search.PADDLE_RGB
    frame[40:44, 60:62] = search.BALL_RGB
    arena.rgb_frame = frame
    assert search.ball_tracker(arena) == 2

    frame[:] = 0
    frame[80:84, 8:12] = search.PADDLE_RGB
    frame[120:124, 60:62] = search.BALL_RGB
    arena.rgb_frame = frame
    assert search.ball_tracker(arena) == 3

    frame[:] = 0
    frame[80:84, 8:12] = search.PADDLE_RGB
    frame[81:85, 60:62] = search.BALL_RGB
    arena.rgb_frame = frame
    assert search.ball_tracker(arena) == 0


def test_cli_plan_does_not_import_arena(capsys):
    assert search.main(["--mode", "plan", "--budget", "tiny"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["plan"]["trials"] == 2
    assert payload["plan"]["final_evaluation_seeds"] == 0
    with pytest.raises(RuntimeError, match="shared arena API"):
        search._load_shared_arena_api("miae01_dqn.__definitely_missing_pong_arena__")

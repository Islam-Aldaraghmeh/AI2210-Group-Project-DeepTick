import numpy as np
import pandas as pd
from src.Generation.generate import get_real_continuations
from src.Generation.experiments import (
    GreedyModel, MarginalModel, collect_train_ngrams, compare_score_and_realism, compute_dominant_events, compute_dominant_shares,
    compute_novel_share, collect_train_windows, compute_distances, compute_nearest_similarity, compute_run_length_shares,
    compute_novelty_by_length, compute_run_lengths, compute_seed_spread, count_takeover, describe_closeness, describe_nearest,
    describe_sparsity, describe_streaks)
from src.Unit_Tests.test_generation import FixedModel, make_sequences

EVENTS = ["A", "B", "C"]


def test_run_lengths_do_not_cross_rollouts():
    # row one ends in B and row two starts with B, but they must stay separate runs
    codes = np.array([[0, 0, 1, 1, 1], [1, 0, 1, 0, 1]])
    assert compute_run_lengths(codes).tolist() == [2, 3, 1, 1, 1, 1, 1]


def test_run_length_shares_put_long_runs_in_the_last_bucket():
    codes = np.array([[0, 0, 1, 1, 1], [0, 1, 0, 1, 0]])
    shares = compute_run_length_shares(codes, 2)
    # with the cap at 2, five runs have length 1 and two have 2 or more
    assert np.allclose(shares, [5 / 7, 2 / 7]) and np.isclose(shares.sum(), 1)


def test_dominant_share_is_the_most_common_events_share():
    codes = np.array([[0, 0, 1, 1, 1], [0, 1, 2, 0, 1]])
    assert np.allclose(compute_dominant_shares(codes, 3), [3 / 5, 2 / 5])


def test_dominant_event_is_the_most_common_event_and_ties_go_to_the_lower_code():
    codes = np.array([[0, 0, 1, 1, 1], [0, 1, 2, 0, 1]])
    # the second rollout has two 0s and two 1s
    assert compute_dominant_events(codes, 3).tolist() == [1, 0]


def test_novel_share_counts_ngrams_missing_from_training():
    rows = [("m", i, float(i), e) for i, e in enumerate(["A", "B", "C", "A", "B"])]
    train = pd.DataFrame(rows, columns=["sequence_id", "event_index", "timestamp", "event_type"])
    known = collect_train_ngrams(train, EVENTS, 2)
    # training pairs AB, BC, CA are known; the last pair AB of the machine is dropped but AB occurs earlier
    rollouts = np.array([[0, 1, 2, 0], [2, 2, 2, 2]])
    # first rollout has AB, BC, CA, all known; the second has CC three times, never seen
    assert np.isclose(compute_novel_share(rollouts, known, 2, 3), 3 / 6)


def test_greedy_model_puts_everything_on_the_most_likely_event():
    class Fixed:
        def predict(self, events):
            return np.tile([0.2, 0.5, 0.3], (len(events), 1))
    probs = GreedyModel(Fixed()).predict(np.zeros((4, 2), dtype=int))
    assert probs.shape == (4, 3) and (probs == [0, 1, 0]).all()


def test_marginal_model_ignores_the_history():
    probs = MarginalModel(np.array([0.2, 0.3, 0.5])).predict(np.zeros((3, 7), dtype=int))
    assert probs.shape == (3, 3) and np.allclose(probs, [0.2, 0.3, 0.5])


def test_sparsity_counts_unseen_contexts_and_zero_probabilities():
    train = (np.array([0, 0, 1, 1]), np.array([1, 1, 2, 0]))
    val = (np.array([0, 1, 2, 1]), np.array([1, 0, 2, 1]))
    row = describe_sparsity(train, val, 1, 1.0, 3, 1e-15)
    assert row["possible contexts"] == 3 and row["seen in train"] == 2 and row["seen at most twice"] == 1.0
    # context 2 is unseen in the third example, and context 1 was never followed by event 1 in the fourth
    assert row["val unseen context"] == 0.25 and row["val true event never seen in its context"] == 0.25
    # raw costs: 0, ln 2, ln 3, floor; smoothed: ln 1.2, ln 2.4, ln 4, ln 6
    assert np.isclose(row["raw counts log loss"], 9.0826, atol=1e-3) and np.isclose(row["smoothed log loss"], 1.0590, atol=1e-3)


def make_machines():
    rows = [(m, i, float(i), e) for m, events in {"m": "ABCAB", "short": "AB"}.items() for i, e in enumerate(events)]
    return pd.DataFrame(rows, columns=["sequence_id", "event_index", "timestamp", "event_type"])


def test_train_windows_stay_inside_machines():
    windows = collect_train_windows(make_machines().sample(frac=1, random_state=0), EVENTS, 3)
    # ABCAB has the stretches ABC, BCA and CAB; the machine with two events has none
    assert windows.tolist() == [[0, 1, 2], [1, 2, 0], [2, 0, 1]]


def test_nearest_similarity_is_the_best_share_of_equal_positions():
    windows = collect_train_windows(make_machines(), EVENTS, 3)
    rollouts = np.array([[0, 1, 2], [0, 0, 0], [0, 1, 0]])
    similarity = compute_nearest_similarity(rollouts, windows, 10, np.random.default_rng(0))
    # identical to ABC; one position equal at best; two positions equal to ABC
    assert np.allclose(sorted(similarity), sorted([1, 1 / 3, 2 / 3]))


def test_distances_are_named_by_diagnostic_and_zero_for_identical_rollouts():
    from src.Generation.generate import build_rollout_table
    rollouts = build_rollout_table(np.array(["a", "b"]), np.zeros(2, dtype=int), np.array([[0, 1, 2, 0], [2, 1, 1, 0]]), EVENTS)
    distances = compute_distances(rollouts, rollouts, {"events": EVENTS, "n_steps": 4})
    assert distances.index.tolist()[0] == "Jensen-Shannon divergence" and len(distances) == 5 and (distances == 0).all()


def test_seed_spread_is_zero_when_nothing_is_random():
    config = {"seed": 1, "events": EVENTS, "prefix_length": 4, "n_steps": 3, "n_samples": 2}
    held_out = make_sequences({"s1": "ABCABCABC", "s2": "CBACBACBA"})
    # a model with probability 1 on one event leaves no randomness for the seed to change
    spread = compute_seed_spread(FixedModel([0.0, 1.0, 0.0]), held_out, get_real_continuations(held_out, config), config, [1, 2, 3])
    assert spread.shape == (5, 2) and (spread["std"] == 0).all()


def test_streaks_describe_runs_and_dominance():
    codes = np.array([[0, 0, 1, 1, 1, 2], [0, 1, 0, 1, 0, 1]])
    streaks = describe_streaks(codes, 3, 3)
    # nine runs in twelve events, seven of length 1, one of 2 and one of 3
    assert np.allclose(streaks.iloc[:3], [7 / 9, 1 / 9, 1 / 9]) and np.isclose(streaks["mean run length"], 12 / 9)
    assert streaks["dominant event share, mean"] == 0.5 and streaks["dominant event share, spread"] == 0


def test_takeover_counts_the_dominant_event_of_concentrated_rollouts_only():
    codes = np.array([[0, 0, 0, 1, 2, 0], [1, 1, 1, 1, 0, 2], [0, 0, 1, 1, 2, 2], [0, 0, 0, 0, 0, 1]])
    shares = count_takeover(codes, np.array([True, True, False, True]), EVENTS)
    assert shares.index.tolist() == EVENTS and np.allclose(shares, [2 / 3, 1 / 3, 0])


def test_closeness_describes_each_group_against_the_training_windows():
    windows = np.array([[0, 0, 0, 0]], dtype=np.int8)
    groups = {"copies": np.array([[0, 0, 0, 0]]), "others": np.array([[1, 1, 1, 1]])}
    table = describe_closeness(groups, windows, {"copy_threshold": 0.9, "nearest_sample": 10}, np.random.default_rng(0))
    assert table.loc["rollouts"].tolist() == [1, 1] and table.loc["mean best match"].tolist() == [1.0, 0.0]
    assert table.iloc[2].tolist() == [1.0, 0.0]


def test_novelty_by_length_counts_ngrams_missing_from_training():
    train = make_sequences({"s": "ABCABC"})
    # training pairs are AB, BC, CA and trigrams ABC, BCA, CAB; the rollout has CB and BCB as new ones
    novelty = compute_novelty_by_length({"x": np.array([[0, 1, 2, 1]])}, train, EVENTS, [2, 3])
    assert novelty.index.name == "n-gram length" and np.allclose(novelty["x"], [1 / 3, 1 / 2])


def test_nearest_summarizes_the_best_matches_of_a_sample():
    windows = np.array([[0, 0, 0, 0]], dtype=np.int8)
    settings = {"copy_threshold": 0.9, "nearest_sample": 10, "nearest_percentile": 50}
    summary = describe_nearest(np.array([[0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1]]), windows, settings, np.random.default_rng(0))
    # best matches are 1, 0.5 and 0
    assert np.allclose(summary.to_numpy(), [0.5, 0.5, 1 / 3, 1 / 3]) and summary.index[1] == "50th percentile"


def test_score_and_realism_has_one_row_per_generator():
    from src.Generation.generate import generate
    config = {"seed": 1, "events": EVENTS, "prefix_length": 4, "n_steps": 3, "n_samples": 2}
    held_out = make_sequences({"s1": "ABCABCABC", "s2": "CBACBACBA"})
    tables = {name: generate(FixedModel(probabilities), held_out, config) for name, probabilities in
              {"a": [1.0, 0.0, 0.0], "b": [0.2, 0.3, 0.5]}.items()}
    table = compare_score_and_realism(tables, pd.Series({"a": 1.5, "b": 2.0}), get_real_continuations(held_out, config), config)
    assert table.index.tolist() == ["a", "b"] and table.columns[0] == "val log loss" and table["val log loss"].tolist() == [1.5, 2.0]
    assert table.shape == (2, 6) and table.loc["a", "duplicate rollout share"] == 1.0

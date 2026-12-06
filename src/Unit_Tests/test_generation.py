import numpy as np
import pandas as pd
from src.Generation.diagnostics import (
    compare_sequences, compute_duplicate_share, compute_js_divergence, compute_ngram_frequencies,
    compute_total_variation, compute_unique_ngram_ratio)
from src.Generation.event_model import EventModel, build_tables, make_context_pairs
from src.Generation.generate import generate, get_real_continuations, sample_next_events, split_prefixes

EVENTS = ["A", "B", "C"]
CONFIG = {
    "seed": 1, "events": EVENTS, "smallest_prob": 1e-15, "prefix_length": 4, "n_steps": 3, "n_samples": 5,
    "model": {"orders": [1, 2], "smoothings": [0.5, 1.0]},
    }


def make_sequences(sequences: dict) -> pd.DataFrame:
    rows = [(name, i, i * 1.0, event) for name, events in sequences.items() for i, event in enumerate(events)]
    return pd.DataFrame(rows, columns=["sequence_id", "event_index", "timestamp", "event_type"])


class FixedModel:
    """stands in for EventModel with the same probabilities after every history"""

    def __init__(self, probs):
        self.probs = np.asarray(probs)

    def predict(self, events):
        return np.tile(self.probs, (len(events), 1))


class NextInCycle:
    """moves to the next event code after the last one, with probability 1"""

    def predict(self, events):
        return np.eye(3)[(events[:, -1] + 1) % 3]


def make_rollouts(codes, ids=None, config=CONFIG):
    from src.Generation.generate import build_rollout_table
    codes = np.asarray(codes)
    ids = np.array(["s"] * len(codes)) if ids is None else np.asarray(ids)
    return build_rollout_table(ids, np.arange(len(codes)), codes, config["events"])


def test_context_pairs_stay_inside_sequences():
    data = make_sequences({"s1": ["A", "B", "C", "A"], "s2": ["B", "B"]}).sample(frac=1, random_state=0)
    context, next_code = make_context_pairs(data, EVENTS, 2)
    # (A,B) -> C and (B,C) -> A, written as most recent + 3 * older; s2 is too short
    assert context.tolist() == [1, 5] and next_code.tolist() == [2, 0]


def test_tables_back_off_to_shorter_context():
    context, next_code = np.array([0, 0, 1]), np.array([1, 1, 2])
    tables = build_tables(context, next_code, 3, 1, 1.0)
    shares = np.array([0, 2 / 3, 1 / 3])
    expected = [[0, 8 / 9, 1 / 9], [0, 1 / 3, 2 / 3], shares]
    assert np.allclose(tables[0], [shares]) and np.allclose(tables[1], expected)
    assert np.allclose(tables[1].sum(axis=1), 1)


def test_model_learns_a_cycle():
    cycle = make_sequences({f"s{i}": ["A", "B", "C"] * 8 for i in range(4)})
    config = {**CONFIG, "model": {"orders": [1], "smoothings": [0.01]}}
    model = EventModel(config).fit(cycle, cycle)
    probs = model.predict(np.array([[0], [1], [2]]))
    assert probs.argmax(axis=1).tolist() == [1, 2, 0] and probs.max(axis=1).min() > 0.95


def fit_order_two_model():
    pattern = make_sequences({f"s{i}": ["A", "A", "B", "C", "B"] * 8 for i in range(4)})
    config = {**CONFIG, "model": {"orders": [2], "smoothings": [1.0]}}
    return EventModel(config).fit(pattern, pattern)


def test_predict_takes_one_history_or_a_batch():
    model = fit_order_two_model()
    batch = model.predict(np.array([[0, 1], [1, 2]]))
    assert batch.shape == (2, 3) and np.allclose(batch.sum(axis=1), 1)
    # one history gives the 3 probabilities of its own row, as an array or a list
    assert np.allclose(model.predict(np.array([0, 1])), batch[0])
    assert model.predict([1, 2]).shape == (3,) and np.allclose(model.predict([1, 2]), batch[1])


def test_predict_uses_only_the_most_recent_events():
    model = fit_order_two_model()
    assert np.allclose(model.predict([2, 0, 1]), model.predict([0, 1]))
    assert np.allclose(model.predict([2, 0, 1]), model.predict([1, 0, 1]))


def test_predict_backs_off_for_short_histories():
    model = fit_order_two_model()
    # the order is 2, so one event uses the one-event table and none uses the class shares
    assert np.allclose(model.predict([1]), model.tables[1][1])
    assert np.allclose(model.predict([]), model.tables[0][0])
    assert model.predict(np.zeros((4, 0), dtype=int)).shape == (4, 3)
    # the pair B,B never occurs in training, so it falls back to the one-event answer, A,B does not
    assert np.allclose(model.predict([1, 1]), model.predict([1]))
    assert not np.allclose(model.predict([0, 1]), model.predict([1]))


def test_fit_picks_longer_context_when_needed():
    # after A comes A or B, only the event before A tells which
    pattern = make_sequences({f"s{i}": ["A", "A", "B"] * 10 for i in range(4)})
    model = EventModel(CONFIG).fit(pattern, pattern)
    assert model.order == 2
    assert model.val_log_loss == model.search["val_log_loss"].min()


def test_counts_come_from_train_only():
    forward = make_sequences({f"s{i}": ["A", "B", "C"] * 8 for i in range(4)})
    backward = make_sequences({f"s{i}": ["C", "B", "A"] * 8 for i in range(4)})
    config = {**CONFIG, "model": {"orders": [1], "smoothings": [0.01]}}
    model = EventModel(config).fit(forward, backward)
    # val runs the other way round, yet the model must still follow train: A, B, C
    assert model.predict(np.array([[0], [1], [2]])).argmax(axis=1).tolist() == [1, 2, 0]


def test_split_prefixes_drops_short_sequences():
    data = make_sequences({"long": list("ABCABCABC"), "short": list("ABCAB"), "exact": list("CBACBAC")})
    ids, prefixes, real = split_prefixes(data, CONFIG)
    assert ids.tolist() == ["exact", "long"]
    assert prefixes.tolist() == [[2, 1, 0, 2], [0, 1, 2, 0]]
    assert real.tolist() == [[1, 0, 2], [1, 2, 0]]


def test_sampling_follows_the_probabilities():
    rng = np.random.default_rng(0)
    draws = sample_next_events(np.tile([0.2, 0.3, 0.5], (20000, 1)), rng)
    assert np.allclose(np.bincount(draws) / 20000, [0.2, 0.3, 0.5], atol=0.02)
    assert sample_next_events(np.array([[0.0, 1.0, 0.0]]), rng).tolist() == [1]


def test_sampling_stays_in_range_when_probabilities_sum_below_one():
    class AlmostOne:
        def random(self, shape):
            return np.full(shape, 0.9999999999)
    assert sample_next_events(np.array([[0.5, 0.4999999]]), AlmostOne()).tolist() == [1]


def test_generate_continues_each_prefix():
    data = make_sequences({"p": list("ABCABCABC"), "q": list("BCABCABCA")})
    generated = generate(NextInCycle(), data, CONFIG)
    assert len(generated) == 2 * CONFIG["n_samples"] * CONFIG["n_steps"]
    first_steps = generated[generated["step"] == 0].set_index("sequence_id")["event_type"]
    # p's prefix ends with A and q's with B, so the cycle continues with B and C
    assert set(first_steps["p"]) == {"B"} and set(first_steps["q"]) == {"C"}
    assert set(generated["sample_id"]) == set(range(CONFIG["n_samples"]))


def test_generate_is_seeded_and_samples():
    data = make_sequences({"p": list("ABCABCABC")})
    model = FixedModel([0.5, 0.3, 0.2])
    again = generate(model, data, CONFIG)
    assert generate(model, data, CONFIG).equals(again)
    assert not generate(model, data, {**CONFIG, "seed": 2}).equals(again)
    # greedy decoding would give only A
    assert 0.3 < (again["event_type"] == "A").mean() < 0.8


def test_real_continuations_match_the_data():
    data = make_sequences({"long": list("ABCABCABC")})
    real = get_real_continuations(data, CONFIG)
    assert real["event_type"].tolist() == ["B", "C", "A"] and set(real["sample_id"]) == {0}


def test_distance_measures_on_known_inputs():
    p, q = np.array([0.5, 0.5, 0]), np.array([0, 0, 1.0])
    assert compute_js_divergence(p, p) == 0 and np.isclose(compute_js_divergence(p, q), 1)
    assert np.isclose(compute_total_variation(p, q), 1) and compute_total_variation(p, p) == 0
    freq = compute_ngram_frequencies(np.array([[0, 1, 0, 1]]), 2, 3)
    # bigrams AB twice and BA once
    assert np.allclose(freq[[1, 3]], [2 / 3, 1 / 3]) and np.isclose(freq.sum(), 1)


def test_diversity_measures_on_known_inputs():
    assert np.isclose(compute_unique_ngram_ratio(np.array([[0, 0, 0, 0, 0], [0, 1, 2, 0, 1]]), 3, 3), (1 / 3 + 1) / 2)
    codes = np.array([[0, 1], [0, 1], [1, 0], [0, 1]])
    # rows 0 and 1 are twins, row 3 has the same events but another prefix
    assert compute_duplicate_share(codes, np.array(["a", "a", "a", "b"])) == 0.5


def test_identical_sequences_have_distance_zero():
    real = make_rollouts([[0, 1, 2], [1, 2, 0], [2, 0, 1]], ids=["x", "y", "z"])
    table = compare_sequences(real, real, CONFIG)
    assert table["distance"].tolist() == [0, 0, 0, 0, 0]
    assert table["diagnostic"].nunique() == 5


def test_ordering_diagnostic_catches_what_marginals_miss():
    alternating = [[0, 1, 0], [1, 0, 1]] * 20
    repeated = [[0, 0, 1], [1, 1, 0]] * 20
    real, generated = make_rollouts(alternating), make_rollouts(repeated)
    table = compare_sequences(real, generated, CONFIG).set_index("diagnostic")["distance"]
    # same overall counts, different order
    assert table["Jensen-Shannon divergence"] < 0.01 and table["bigram total variation"] > 0.3


def make_markov_data(rng, n_sequences, length, transitions):
    sequences = {}
    for i in range(n_sequences):
        codes = [rng.integers(3)]
        for _ in range(length - 1):
            codes.append(rng.choice(3, p=transitions[codes[-1]]))
        sequences[f"s{i}"] = [EVENTS[c] for c in codes]
    return make_sequences(sequences)


def test_model_beats_a_history_blind_generator():
    rng = np.random.default_rng(0)
    transitions = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    config = {**CONFIG, "prefix_length": 10, "n_steps": 20, "n_samples": 10}
    train, val = (make_markov_data(rng, n, 60, transitions) for n in (300, 100))
    model = EventModel(config).fit(train, val)
    real = get_real_continuations(val, config)
    ours = compare_sequences(real, generate(model, val, config), config).set_index("diagnostic")["distance"]
    blind = FixedModel(np.ones(3) / 3)
    blind_table = compare_sequences(real, generate(blind, val, config), config).set_index("diagnostic")["distance"]
    assert ours["Jensen-Shannon divergence"] < 0.02 and ours["bigram total variation"] < 0.15
    assert blind_table["bigram total variation"] > 2 * ours["bigram total variation"]

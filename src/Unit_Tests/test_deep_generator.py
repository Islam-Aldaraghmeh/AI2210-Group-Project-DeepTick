import numpy as np
import pandas as pd
import torch
from src.Generation.deep_generator import DeepGenerator
from src.Models.gru import GRU
from src.Models.transformer import Transformer

N_CLASSES = 3
COLUMNS = pd.DataFrame({"column": ["event_type_id"], "group": ["categorical"], "kind": ["id"], "embedding_size": [N_CLASSES + 1]})
GRU_SETTINGS = {"embedding_dim": 4, "hidden_size": 8, "num_layers": 2, "dropout": 0.0, "predict_batch_size": 3, "last_n": None}
TRANSFORMER_SETTINGS = {"embedding_dim": 4, "model_size": 8, "num_heads": 2, "feedforward_size": 16, "num_layers": 1, "dropout": 0.0,
                        "max_length": 20, "use_position": True, "predict_batch_size": 3, "last_n": None}


def make_models(last_n=None):
    torch.manual_seed(0)
    gru = GRU({**GRU_SETTINGS, "last_n": last_n}, COLUMNS, N_CLASSES)
    transformer = Transformer({**TRANSFORMER_SETTINGS, "last_n": last_n}, COLUMNS, N_CLASSES)
    return {"gru": gru, "transformer": transformer}


def make_histories(n=7, length=6):
    return np.random.default_rng(0).integers(0, N_CLASSES, size=(n, length))


def team_predictions(model, histories):
    """the team's own predict on featurized rows, at the last row of every history"""
    n, length = histories.shape
    frame = pd.DataFrame({"sequence_id": np.repeat(np.arange(n), length), "event_type_id": (histories + 1).ravel()})
    return model.predict(frame)[np.arange(n) * length + length - 1]


def test_generator_gives_what_the_teams_predict_gives():
    histories = make_histories()
    for name, model in make_models().items():
        # 7 histories with batches of 3, so the chunking is covered too
        assert np.allclose(DeepGenerator(model).predict(histories), team_predictions(model, histories), atol=1e-5), name


def test_gru_memory_gives_the_same_answers_step_by_step():
    histories = make_histories(n=5, length=10)
    model = make_models()["gru"]
    continuing = DeepGenerator(model)
    for length in range(4, 10):
        fresh = DeepGenerator(model).predict(histories[:, :length])
        # the generator keeps its memory between calls and must still match a fresh full read
        assert np.allclose(continuing.predict(histories[:, :length]), fresh, atol=1e-5), length


def test_a_window_limits_what_the_model_sees():
    histories = make_histories()
    for name, model in make_models(last_n=3).items():
        generator = DeepGenerator(model)
        assert np.allclose(generator.predict(histories), team_predictions(model, histories), atol=1e-5), name
        changed = histories.copy()
        changed[:, :3] = (changed[:, :3] + 1) % N_CLASSES
        # only the last 3 events count, so changing the earlier ones changes nothing
        assert np.allclose(DeepGenerator(model).predict(changed), generator.predict(histories), atol=1e-5), name


def test_generator_takes_one_history_or_a_batch():
    histories = make_histories()
    generator = DeepGenerator(make_models()["gru"])
    batch = generator.predict(histories)
    assert batch.shape == (7, N_CLASSES) and np.allclose(batch.sum(axis=1), 1)
    assert generator.predict(histories[0]).shape == (N_CLASSES,) and np.allclose(generator.predict(histories[0]), batch[0], atol=1e-5)


def test_a_model_that_reads_more_than_the_event_type_is_refused():
    columns = pd.DataFrame({"column": ["event_type_id", "severity_id"], "group": ["categorical"] * 2, "kind": ["id"] * 2, "embedding_size": [4, 5]})
    try:
        DeepGenerator(GRU(GRU_SETTINGS, columns, N_CLASSES))
    except ValueError:
        return
    raise AssertionError("a model with other inputs cannot be rolled forward from events alone")

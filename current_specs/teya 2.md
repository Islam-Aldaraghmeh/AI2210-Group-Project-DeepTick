# Teya: generate event sequences

**Goal:** a small model that continues a machine's event history, and numbers showing how realistic the continuations are. This is section 4.4 of the brief.

The model is separate from our prediction models. It sees only event names and, if you want, the time gaps. No sensors.

## You already have

| File | What it gives you |
|---|---|
| `{prefix}_cleaned_{train,val,test}.csv` | cleaned sequences; you need `sequence_id`, `event_index`, `timestamp`, `event_type` |
| `src/utils.py` | `encode_events`, `split_siblings`, `timed` |

## Create

| File | Contents |
|---|---|
| `src/Generation/event_model.py` | model class: `fit(train, val)`, `predict(events)` → 14 probabilities for the next event |
| `src/Generation/generate.py` | `generate(model, data, config)` → one row per generated event |
| `src/Generation/diagnostics.py` | `compare_sequences(real, generated, config)` → one row per diagnostic |
| `configs/generate.json` | `seed`, `prefix_length`, `n_steps`, `n_samples`, model settings |
| `notebooks/generation.ipynb` | runs the three files, shows the table and example rollouts |

`generate` does this for every held-out sequence:

1. Keep the first `prefix_length` events.
2. Sample the next event from `predict`, append it, repeat `n_steps` times.
3. Do that `n_samples` times per sequence.

## Diagnostics (all required)

| Aspect | Measure |
|---|---|
| Event frequencies | Jensen–Shannon divergence, real vs generated |
| Ordering | bigram and trigram frequency difference |
| Diversity | unique trigram ratio, share of duplicate rollouts |
| Timing (only if you generate gaps) | gap distribution difference |

## Rules

- Sample, never take the most likely event.
- Fit on train only. Generate from val while developing, test for the final numbers.
- Seed 1.
- Style: `CONTRACT.md`.

## Done when

- The notebook runs top to bottom.
- It shows the diagnostics table and 3 generated rollouts next to the real continuations.
- You can say what the model gets right, where it fails, and whether it repeats itself.

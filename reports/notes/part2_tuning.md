# Part 2: tuning

20 random-search trials per model on val (`tune_DL`), about 1 h each, run as `tune_gru` and `tune_transformer`.

- Trials and best settings: `reports/tune_gru/`, `reports/tune_transformer/`.
- Copied into `configs/trainDL_gru_config.json` and `configs/trainDL_transformer_config.json`.
- Tuned GRU: 2 layers, hidden 256, embedding 16, dropout 0, lr 0.001, 20 epochs, batch 128.
- Tuned Transformer: 3 layers, size 64, 4 heads, feedforward 256, embedding 16, dropout 0, lr 0.002, 10 epochs, batch 32.

Val log loss (`reports/results.csv`):

| model | val log loss |
|---|---|
| gru (tuned) | 1.4454 |
| tree (`train_ML.json`, run `tree`) | 1.4659 |
| transformer (tuned) | 1.4860 |
| logistic regression | 1.5368 |

Both deep models beat logistic regression. The GRU beats the tree by 0.02, the Transformer is 0.02 behind it. The top GRU trials are within 0.004 of each other, so the exact pick matters little.

# Part 9: team

I can't message anyone, so these are drafts for you to send.

## Why the four columns are dropped (for Mohamed)

Where: `drop_columns_names` in `configs/data_cleaning_config.json`. Checks: `check_structure` in `src/Data_Quality_EDA/data_quality.py`. Numbers below are from the full training CSV.

| column | levels | per sequence | next-event log loss, event_type alone → event_type + column |
|---|---|---|---|
| device_family | 4 | never changes | 1.8359 → 1.8351 |
| firmware_channel | 4 | never changes | 1.8359 → 1.8356 |
| shift_code | 3 | changes | 1.8359 → 1.8351 |
| operator_group | 5 | changes | 1.8359 → 1.8356 |

None of them improves next-event log loss by more than 0.001, even when fitted and scored on the same rows. device_family and firmware_channel are fixed per sequence, so they only label the machine. Each column adds an input and a way to overfit, and gives nothing back.

Draft: "Hi Mohamed, we drop shift_code, operator_group, device_family and firmware_channel in cleaning. None of them tells us anything about the next event: adding any one to the current event type changes next-event log loss by less than 0.001 on the training set. device_family and firmware_channel are also constant within a sequence. Numbers are in reports/notes/part9_team.md."

## README and requirements.txt owner

Draft: "Who takes the README (with the commands to reproduce the final result) and requirements.txt? pyproject.toml and uv.lock already list the dependencies, so requirements.txt can be generated with `uv export --no-hashes > requirements.txt`. I can do it if nobody else wants it."

Note: matplotlib was used in `src/Data_Quality_EDA/plots_quality.py` but was missing from `pyproject.toml`. It's added now (part 4).

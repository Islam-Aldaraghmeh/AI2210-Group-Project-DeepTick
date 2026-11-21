# Features that did not work

This file lists the feature ideas that we tested and did not keep. The final feature set does not use them.

The code of each feature is in the "Tried features" part of featurize_ML.py. To use a feature again, set "use" to true for it in configs/featurize_ML.json.

## How we tested

- We added or removed one feature idea at a time.
- We used the same validation rows for each test: 20% of the machines (split seed 2210), at every history length from 90 to 220. This gives 118,157 rows.
- We used the gradient boosted tree model with 300 rounds and a learning rate of 0.05.
- We trained each test with 3 seeds and used the mean.
- The noise limit is 2 times the spread that the seeds alone give.
- A feature passed when it lowered the validation log loss by more than the noise limit.
- The cell numbers are cells in notebooks/feature_analysis.ipynb.

## Results

| Feature | What it is | Why we tried it | Result |
|---|---|---|---|
| Events since replacement and trouble | The number of events since the last replacement, and since the last trouble event. | Vibration warnings increase after a replacement (from 2% to 20%). Recoveries increase when the machine stays quiet (from 3% to 71%) (cell 15). | Alone it lowered the loss by 0.0104. In the final set it did not help, because "events since each event type" gives the same counts. |
| Clock time since | The clock time since the last replacement, and since the last trouble event. | Calm machines and machines with trouble have different time gaps (cells 11, 13). | Alone it lowered the loss by 0.0005. In the final set it did not help. |
| Deviation from the machine mean | Each core sensor minus the mean of that sensor for this machine so far. | Each machine has its own sensor level (cell 12). | Alone it lowered the loss by 0.0007. In the final set it did not help. |
| N-gram chances | The chance of each next event after the same last 4 events in other training machines. If the 4 events are not found, it uses the last 2 events. | The event history gives 3 times more signal than the sensors (cells 16, 18). | The loss increased by 0.0013. Worse. |
| Normalise per machine | Replace each core sensor with its deviation from the machine mean. | This was a check. The machine level holds 53% to 64% of the signal, so we expected a worse result (cell 12). | The loss increased by 0.0045. Worse, as we expected. |
| Twin probe averages | The mean of the two temperature probes, and the mean of the two vibration probes. | The mean had more signal than each probe alone (cell 6). | Change of +0.0003. No change. |
| Probe difference | The absolute difference between the two probes of each pair. | A large difference can show a bad reading before a sensor reset (cell 6). | Change of 0.0000. No change. |
| Low cooling flag | The value is 1 when the coolant flow is less than 0.25. | One third of the rows are in this low mode. Cooling faults are 22% there and 4% in other rows (cell 10). | Change of 0.0000. No change. The trees find this cut in the raw coolant flow column. |
| Rolling sensor means | The mean of each core sensor over the last 5 events. | The probe noise is almost as large as the signal. A mean over time can decrease the noise (cells 6, 14). | Change of -0.0006. This is less than the noise limit, so the result is not clear. |
| Past severities | The severity of the 2nd and the 3rd last events. | After a warning with severity 3, an emergency stop is 2 times more likely (cells 3, 8). | Change of -0.0002. Not clear. |
| Position | The length of the history so far. | The mix of events changes in the first part of a history (cell 20). | Change of +0.0004. No change. |
| Missing sensor count | The number of missing sensors in the row. | This was a check. The missing values look random, so we expected no change (cell 2). | Change of -0.0001. No change, as we expected. |
| Smoothed event shares | For each event type, a smoothed share per machine: new = alpha x now + (1 - alpha) x old. | The next event is the same as the current event 38% of the time, and events come in bursts (cells 15, 16). | With these columns the tree model gave 1.4650. Without them it gave 1.4653 (mean of 3 seeds). No change. We keep these columns because the exponential smoothing baseline uses them. |
| Placebo | A column of random numbers. We added it at the start and at the end of the tests. | This was a check of the test method. A random column must not pass. | Change of +0.0001 at the start and -0.0001 at the end. Both did not pass, as we expected. |

## Notes

- "Alone" means that we added the feature to the base set. "In the final set" means that we removed it from the final set and the loss did not increase.
- A negative change means a lower log loss, which is better.
- These results come from our stand-in cleaned data. We must run the tests again with the cleaned files from the data quality task.

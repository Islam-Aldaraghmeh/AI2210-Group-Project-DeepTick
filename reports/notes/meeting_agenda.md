# Meeting: finish everything by Sunday

1. **Final model and numbers**
   - Val log loss: GRU 1.4454, tree 1.4659, Transformer 1.4849, logistic regression 1.5368.
   - The GRU is the final model, but the error analysis (6.3, Table 7) is on the tree. Decide: GRU, or both?
   - The report's tuned tree (1.4643) isn't in the repo. `configs/train_ML.json` still has the old settings (1.4659). Mohamed pushes the tuned config, then we rerun the tree.
   - Table 5's Train column: add `"train"` to `evaluate_splits` in the final run.
   - Final test: once, on Saturday, after the tree fix.

2. **Deep-model ablations and noise**
   - GRU seed spread is 0.0067, the tree's 0.0003. The 0.001 threshold doesn't apply to the deep models.
   - GRU ablations so far: −0.0019 to +0.0056, all inside the noise.
   - Transformer: +0.026 without event types, about +0.008 without either event-history group. No seed spread for it yet.
   - Decide: a threshold per model, Transformer seeds (about 10 min), and maybe 3 seeds for the key ablations.
   - Caveats to state:
     - Row 2 still keeps the event-derived counts.
     - Row 10 still sees up to 100 events through the features.
     - Rows 6 and 9 overlap through the mean time gap.

3. **Generation (Teya, required in the report and slides)**
   - The branch `teya/event-generation` isn't merged.
   - The generator is a count table of the last events, but the brief says "one of your temporal models". Decide: justify the table, or train an event-only GRU.
   - It reads a cache file the pipeline never creates, so it breaks on a fresh clone.
   - Table 8 lists "nearest training sequence" and "shares only", which the code doesn't compute. Nothing measures longer-range structure yet.
   - Agree: the generator, the diagnostics, example rollouts, and a deadline.

4. **Report**
   - Empty, Teya: introduction, generation (7), conclusion (8).
   - Empty, Islam: 4.3, 4.4, 5.3 (Table 4), 6.1, and the deep-model half of 6.2 and Tables 5 and 6.
   - Limit is 5–8 pages, so cut: shrink Figure 4, fold Table 3 into the text, trim Table 6's "add" rows.
   - 4 decimals, val log loss for every decision, the same name for the final model everywhere, and an AI-use disclosure.
   - Draft Saturday midday, cross-review Saturday evening, final PDF Sunday.

5. **Repo, presentation, oral exam**
   - Merge and push everything to `main`: Islam's commits, Teya's branch, Mohamed's tuned tree and the code behind his tree ablations and Table 7.
   - Owner for the README (with the reproduce commands) and `requirements.txt` (`uv export`).
   - Clean up: the old plan PDFs, `current_specs/`, the old command-line scripts.
   - Slides: an owner, one part per member, at least one rollout plus the generation diagnostics, a rehearsal.
   - Oral prep: each person explains someone else's part.

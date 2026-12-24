# Earlier tests

The paper also reports two earlier tests. Their code is kept here as it was run (with its own folder layout),
together with the main result tables and the decision files. No request text is included.

- `task1/`: CSIC 2010 dataset, qwen2.5:7b, methods M1-M5, placements P1-P2. Decision: `results/decision.json` (NO-GO).
- `task2/`: SR-BH 2020 dataset, qwen2.5:7b, methods M1-M7, placements P1-P2. Decision: `results/decision.json` (GO by the
  fixed rules). `data/split_ids.csv` lists the Task 2 sets (id, split, dataset row, label, attack type); the final
  experiment excludes all of these requests and their near duplicates.

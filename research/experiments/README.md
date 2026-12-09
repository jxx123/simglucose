# MP001 baseline reproduction — experiment plan
Research-only synthetic scenarios. From repository root after installing upstream dependencies:
```sh
python -m research.experiments.run_demo --case all --model original
python -m research.experiments.run_demo --case EXP-001 --model modular
```
The second command is optional after core verification. Each run creates a unique output folder, with per-case interval CSV, upstream history CSV, trace PNG, metadata JSON and summary CSV. Stop at environment done and report actual duration.
| ID | Patient | CHO at 08:00, 13:00, 19:00 |
|---|---|---|
| EXP-001 | adult#001 | 45, 70, 60 g |
| EXP-002 | adult#001 | 45, 100, 60 g |
| EXP-003-child | child#001 | 45, 70, 60 g |
| EXP-003-adolescent | adolescent#001 | 45, 70, 60 g |
The adult baseline doubles as adult comparison in EXP-003. Same Dexcom (3 min), Insulet, seed 42, original BB controller and default initial states. These are hypothetical virtual-patient inputs, not clinical instructions.
The interval CSV aligns averaged BG, CGM and announced meal/insulin rates to explicit interval start/end and records endpoint physiological states separately. Announced CHO is not necessarily consumed or absorbed in that interval. TIR/TBR/TAR are interval-duration-weighted CGM summaries, CV uses population SD, insulin total integrates delivered rate. Early terminations are not comparable to full-day runs without caveats. Inspect output before drawing conclusions; no population inference from one patient per group. No experiment results claimed. Runtime testing pending.

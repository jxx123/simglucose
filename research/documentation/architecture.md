# Layered research architecture
```mermaid
flowchart TD
  A[MP000 scientific specification] --> B[MP001 baseline reproduction]
  A --> C[MP002 physiological core]
  B --> C
  C --> D[Future physiological extensions]
  D --> E[Patient and device environment]
  B --> E
  E --> F[Control and decision policies]
  E --> G[Experiment orchestration and logging]
  F --> G
  G --> H[Evaluation and validation]
```
| Layer | Responsibility | Interface / output |
|---|---|---|
| L1 physiology | GI, insulin, glucose, renal and interstitial dynamics | RHS(t,x,u,d,theta,meal context) -> dx/dt |
| L2 environment | Virtual patient, pump, CGM, scenario, clock | Step(action) -> observation, reward, done, info |
| L3 control | BB/PID; later offline and risk-aware RL | policy(observation, permitted history) -> action |
| L4 experiments | fixed configurations, seeds, logs | config -> traces, metadata |
| L5 evaluation | reproducibility, safety metrics, reference comparisons | traces -> metrics and evidence |
## Milestones
000: specification and source map reviewed. 001: baseline run with saved configuration and commit. 002: component-level equations plus derivative and trajectory equivalence. Later: one physiological change per branch, regression tests, then controller comparisons. Future scope subject to supervisor approval: S2013 hypoglycemia/ glucagon, S2017 daily variation, exercise, offline RL and risk evaluation.
## Versioning
Use a feature branch for each change; never mix physiology corrections with behavior-preserving refactoring. Log hypothesis, commit, test evidence, known limitations and next decision. Keep private thesis notes, credentials and patient data out of public fork.

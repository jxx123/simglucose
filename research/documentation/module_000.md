# MP000 — Scientific specification and system characterization
## Purpose
Establish a transparent dynamical model and a reproducible simulation baseline for studying insulin delivery in virtual type 1 diabetes. The model is a research approximation, not a clinical digital twin. Original UVA/Padova acceptance does not transfer to this open-source implementation.
## Mathematical boundary
Continuous patient: dx/dt = F(t,x,u,d,theta,h); x in R^13, u delivered insulin U/min, d actually consumed carbohydrate g/min, theta patient parameters, h meal history (last stomach mass in mg and ingested mass in g). The full hybrid patient state includes planned meal, previous action and eating flag. The integrator uses one-minute input intervals; sensor sample interval comes from its own configuration. Initial values come from x0_ 1 through x0_13 in vpatient_params.csv.
Outputs: plasma glucose Gp/Vg (derivable but not the default BG); noise-free interstitial glucose Gsc/Vg; CGM = clipped noise-added interstitial value sampled and held. Controller receives CGM and optional info; privileged patient states must be excluded from a CGM-only policy. Distinguish inputs, disturbances, states, algebraic fluxes, fixed parameters and numerical settings.
## Modeling course connection
System boundary: separate physiology from devices, decision policy and experiment orchestration. Compartment modeling: conservation balances and intercompartment fluxes. Nonlinear dynamics: gastric emptying, saturating utilization and threshold renal loss. Identification: estimating parameters is a separate task, not accomplished by reading the CSV. Observability: hidden states are not directly measured; analyze local observability only for specified operating conditions and observation model. Sensitivity: vary one parameter at a time initially, then consider interactions. Longitudinal comparison: repeated scenarios within patient; cross-sectional comparison: same scenario across virtual patients. Verification tests code against equations; validation compares model behavior to independent physiological evidence.
## Source map (pinned baseline)
| Component | Source |
|---|---|
| Patient equations and hybrid meal handling | simglucose/patient/t1dpatient.py |
| Population and initial conditions | simglucose/params/vpatient_params.csv |
| Sensor and noise | simglucose/sensor/cgm.py; noise_gen.py |
| Pump and constraints | simglucose/actuator/pump.py |
| Meal scenarios | simglucose/simulation/scenario.py; scenario_gen.py |
| Environment | simglucose/simulation/env.py |
| BB policy | simglucose/controller/basal_bolus_ctrller.py |
| Experiment runner | simglucose/simulation/sim_engine.py |
| Risk metrics | simglucose/analysis/risk.py |
Verified CSV: 30 rows, 10 per age group, 62 fields. Not all columns enter RHS. See dictionaries.
## Scientific references
1. Dalla Man, Rizza, Cobelli (2007), Meal simulation model of the glucose-insulin system, DOI 10.1109/TBME.2007.893506. Physiological origin; not an exact T1D implementation.
2. Dalla Man et al. (2014), The UVA/PADOVA Type 1 Diabetes Simulator: New Features, DOI 10.1177/1932296813514502. S2013: nonlinear hypoglycemia utilization and glucagon mechanisms.
3. Dalla Man et al. (2018), The UVA/Padova Type 1 Diabetes Simulator Goes From Single Meal to Single Day, DOI 10.1177/1932296818757747. S2017 daily variations and device/insulin models.
4. Cobelli et al. (2023), Developing the UVA/Padova Type 1 Diabetes Simulator: Modeling, Validation, Refinements, and Utility, DOI 10.1177/19322968231195081. Review, not evidence of a separate S2023 release.
5. Xie, simglucose, https://github.com/jxx123/simglucose ; exact fork commit a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc.
6. Ljung, System Identification: Theory for the User; Ljung & Glad, Modeling of Dynamic Systems; Rideout, Mathematical and Computer Modeling of Physiological Systems (methodological background; edition/page citation to be checked).
## Gaps and acceptance
Baseline lacks explicit glucagon state, exercise input and S2013 risk amplification of insulin-dependent utilization; no explicit diurnal parameter variation in the RHS. Verify future additions against exact published equations and data, not merely version labels. S2008 original simulator population was 300; this implementation has 30. MP000 deliverables: architecture, state dictionary, parameter dictionary, source map, evidence/assumption distinction. Supervisor review pending.

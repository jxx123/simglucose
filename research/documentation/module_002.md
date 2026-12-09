# MP002 — Core physiological model
Behavior-preserving extraction of the pinned MIT-licensed T1DPatient.model into pure component functions. Original patient wrapper, solver and code are unchanged. This is not a physiological upgrade. Indices below are zero-based, matching source.
```mermaid
flowchart LR
  M[Consumed CHO] --> S[Solid stomach x0]
  S --> L[Liquid stomach x1]
  L --> J[Gut x2]
  J -->|Ra| GP[Plasma glucose x3]
  GP <-->|k1 k2| GT[Tissue glucose x4]
  GP -->|E| R[Renal loss]
  GP -->|ksc| GS[Interstitial glucose x12]
  GS --> CGM[Sensor]
  U[Delivered insulin] --> SC1[SC insulin x10]
  SC1 --> SC2[SC insulin x11]
  SC1 --> IP[Plasma insulin x5]
  SC2 --> IP
  IP <--> IL[Liver insulin x9]
  IP --> X[Remote action x6]
  X -->|Uid| GT
  IP --> I1[Delay x7]
  I1 --> ID[Delay x8]
  ID -->|inhibits EGP| GP
```
## Equations as implemented
Let D=last_Qsto+1000*last_foodtaken, Q=x0+x1. Gastric emptying k = kmax if D<=0; otherwise kmin+(kmax-kmin)/2*(tanh(a*(Q-bD))-tanh(c*(Q-dD))+2), a=5/[2D(1-b)], c=5/(2Dd).
- x0' = -kmax*x0 + 1000*CHO
- x1' = kmax*x0-k*x1
- x2' = k*x1-kabs*x2
- Ra=f*kabs*x2/BW; EGP=max(kp1-kp2*x3-kp3*x8,0); E=ke1*max(x3-ke2,0); Uii=Fsnc
- x3' = EGP+Ra-Uii-E-k1*x3+k2*x4
- Uid=(Vm0+Vmx*x6)*x4/(Km0+x4)
- x4' = -Uid+k1*x3-k2*x4
- x5' = -(m2+m4)*x5+m1*x9+ka1*x10+ka2*x11
- I=x5/Vi; x6' = p2u*(I-Ib-x6)
- x7' = ki*(I-x7); x8' = ki*(x7-x8)
- x9' = -(m1+m30)*x9+m2*x5
- x10' = 6000*u/BW-(ka1+kd)*x10
- x11' = kd*x10-ka2*x11
- x12' = ksc*(x3-x12)
- For x3,x4,x5,x9,x10,x11,x12 the baseline multiplies derivative by (state>=0). This is a legacy guard, not a guarantee of positivity; preserve for equivalence before investigating corrections.
## Contracts and test gates
GI returns 3 derivatives and Ra; glucose subsystem returns 2 derivatives and fluxes; insulin kinetics returns derivatives of x5,x9,x10,x11 and concentration I; remote action returns x6,x7,x8 derivatives; interstitial returns x12 derivative. No solver, sensor, scenario or controller inside these functions. Full RHS accepts upstream action and parameters for drop-in verification. A subclass swaps only the RHS and retains original discrete meal logic.
Tests: derivative parity on all 30 patients under varied state/input/meal-history fixtures; 6-hour trajectory parity on each age cohort; GI conservation; glucose intercompartment cancellation; renal threshold; output semantics. Proposed numerical thresholds are engineering checks, not clinical acceptance criteria. Run tests before claiming verified equivalence.
## Known limitations
Patient meal handling is history dependent; x alone is not the full Markov state. Negative-state guard can freeze a negative state. EGP is clipped; Uid denominator can be problematic outside physiological state space. SimObj baseline loop does not stop at done; new experiment harness should explicitly record/handle termination. History stores interval CHO/insulin at beginning of interval and glucose at endpoints; do not casually align as simultaneous measurements. BB policy sees delayed meal information; no direct real-world dosing use. Parameter units inferred from equations where possible; original dictionary contains uncertain entries. Confirm literature units before changing physiology.

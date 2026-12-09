"""Run synthetic, research-only baseline scenarios. Execute from repo root.
Use the native environment, not the Gym scalar-action wrapper.
"""
import argparse
from datetime import datetime, timedelta, timezone
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import platform
import subprocess
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.actuator.pump import InsulinPump
from simglucose.controller.basal_bolus_ctrller import BBController
from simglucose.simulation.env import T1DSimEnv
from simglucose.simulation.scenario import CustomScenario
from research.physiology.patient import ModularPatient

REFERENCE = [(8, 45), (13, 70), (19, 60)]
CASES = {
    "EXP-001": ("adult#001", REFERENCE),
    "EXP-002": ("adult#001", [(8, 45), (13, 100), (19, 60)]),
    "EXP-003-child": ("child#001", REFERENCE),
    "EXP-003-adolescent": ("adolescent#001", REFERENCE),
}
ROOT = Path(__file__).resolve().parents[2]


def git(*args):
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def dependencies():
    result = {}
    for package in ("simglucose", "numpy", "scipy", "pandas", "matplotlib", "gym", "gymnasium"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_case(case, output, model, seed):
    patient_name, meals = CASES[case]
    cls = T1DPatient if model == "original" else ModularPatient
    patient = cls.withName(patient_name, seed=seed)
    sensor = CGMSensor.withName("Dexcom", seed=seed)
    pump = InsulinPump.withName("Insulet")
    start = datetime(2026, 1, 1)
    env = T1DSimEnv(patient, sensor, pump, CustomScenario(start, meals))
    controller = BBController()
    controller.reset()
    obs, reward, done, info = env.reset()
    rows = []
    end = start + timedelta(days=1)
    termination = "duration"
    while env.time < end:
        t0 = env.time
        action = controller.policy(obs, reward, done, **info)
        obs, reward, done, info = env.step(action)
        minutes = (env.time - t0).total_seconds() / 60
        row = dict(start=t0, end=env.time, minutes=minutes,
                   BG_mg_dL=float(info["bg"]), CGM_mg_dL=float(obs.CGM),
                   plasma_endpoint_mg_dL=float(patient.state[3]/patient._params.Vg),
                   interstitial_endpoint_mg_dL=float(patient.observation.Gsub),
                   announced_CHO_g_per_min=float(info["meal"]),
                   delivered_insulin_U_per_min=float(env.insulin_hist[-1]),
                   commanded_basal_U_per_min=float(action.basal),
                   commanded_bolus_U_per_min=float(action.bolus),
                   LBGI=float(info["lbgi"]), HBGI=float(info["hbgi"]),
                   risk=float(info["risk"]), reward=float(reward), done=bool(done))
        row.update({f"x{i}": float(v) for i,v in enumerate(patient.state)})
        rows.append(row)
        if done:
            termination = "environment_done"
            break
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No simulation intervals returned")
    if not np.isfinite(df.select_dtypes(include="number").to_numpy()).all():
        raise RuntimeError("Nonfinite simulation output")
    w = df.minutes.to_numpy()
    g = df.CGM_mg_dL.to_numpy()
    mean = float(np.average(g, weights=w))
    sd = float(np.sqrt(np.average((g-mean)**2, weights=w)))
    metrics = dict(case=case, patient=patient_name, duration_min=float(w.sum()),
                   termination=termination, TIR_pct=float(100*np.average((g>=70)&(g<=180),weights=w)),
                   TBR_pct=float(100*np.average(g<70,weights=w)),
                   TAR_pct=float(100*np.average(g>180,weights=w)),
                   CGM_mean_mg_dL=mean, CGM_CV_pct=100*sd/mean if mean>0 else None,
                   delivered_insulin_U=float(np.sum(df.delivered_insulin_U_per_min*w)),
                   announced_CHO_g=float(np.sum(df.announced_CHO_g_per_min*w)))
    folder = output / case
    folder.mkdir()
    df.to_csv(folder/"intervals.csv", index=False)
    env.show_history().to_csv(folder/"upstream_history.csv")
    hours = (pd.to_datetime(df.end)-start).dt.total_seconds()/3600
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    ax[0].axhspan(70, 180, alpha=.12, label="Target range")
    ax[0].plot(hours, df.BG_mg_dL, label="Noise-free interstitial (BG)")
    ax[0].plot(hours, df.CGM_mg_dL, label="CGM")
    ax[0].set_ylabel("Glucose (mg/dL)")
    ax[0].legend(loc="best", fontsize=8)
    ax[1].plot(hours, df.delivered_insulin_U_per_min)
    ax[1].set_ylabel("Insulin (U/min)")
    ax[2].bar([m[0] for m in meals], [m[1] for m in meals], width=.25)
    ax[2].set_ylabel("Scheduled CHO (g)")
    ax[2].set_xlabel("Hours since start")
    ax[2].set_xlim(0, 24)
    fig.suptitle(f"{case} | {patient_name} | {model} | {termination}")
    fig.tight_layout()
    fig.savefig(folder/"trace.png", dpi=180)
    plt.close(fig)
    metadata = dict(metrics=metrics, model=model, patient=patient_name, meals=meals,
                    sensor="Dexcom", pump="Insulet", seed=seed,
                    controller="upstream BBController (default target)",
                    planned_duration_min=1440, sample_time_min=float(env.sample_time),
                    start_time=start.isoformat(), commit=git("rev-parse","HEAD"),
                    git_status=git("status","--porcelain"), python=platform.python_version(),
                    dependencies=dependencies(),
                    files={p.name:sha256(p) for p in folder.iterdir() if p.is_file()})
    (folder/"metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False),encoding="utf-8")
    print(case, metrics, flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all",*CASES], default="all")
    parser.add_argument("--model", choices=["original","modular"], default="original")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT/"research"/"results")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output / f"{stamp}_{args.model}"
    output.mkdir(parents=True, exist_ok=False)
    results = [run_case(c, output, args.model, args.seed)
               for c in (CASES if args.case=="all" else [args.case])]
    pd.DataFrame(results).to_csv(output/"summary.csv", index=False)
    print("Saved:", output)


if __name__ == "__main__":
    main()

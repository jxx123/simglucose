"""Behavior-preserving decomposition of simglucose T1DPatient.model.
Derived from Jinyu Xie's simglucose, MIT license (see repository LICENSE).
Baseline a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc. Research only; no clinical dosing.
"""
import numpy as np


def gastric_emptying(qsto, p, last_qsto, last_foodtaken):
    dose = last_qsto + last_foodtaken * 1000
    if dose <= 0:
        return p.kmax
    a = 5 / (2 * dose * (1 - p.b))
    c = 5 / (2 * dose * p.d)
    return p.kmin + (p.kmax - p.kmin) / 2 * (
        np.tanh(a * (qsto - p.b * dose))
        - np.tanh(c * (qsto - p.d * dose)) + 2
    )


def gastrointestinal(x, cho, p, last_qsto, last_foodtaken):
    k = gastric_emptying(x[0] + x[1], p, last_qsto, last_foodtaken)
    return (
        (-p.kmax * x[0] + cho * 1000,
         p.kmax * x[0] - x[1] * k,
         k * x[1] - p.kabs * x[2]),
        p.f * p.kabs * x[2] / p.BW,
    )


def renal_excretion(gp, p):
    return p.ke1 * (gp - p.ke2) if gp > p.ke2 else 0


def glucose_kinetics(x, ra, p):
    egp = max(p.kp1 - p.kp2 * x[3] - p.kp3 * x[8], 0)
    uid = (p.Vm0 + p.Vmx * x[6]) * x[4] / (p.Km0 + x[4])
    e = renal_excretion(x[3], p)
    gp = egp + ra - p.Fsnc - e - p.k1 * x[3] + p.k2 * x[4]
    gt = -uid + p.k1 * x[3] - p.k2 * x[4]
    return (gp, gt), {"Ra": ra, "EGP": egp, "Uii": p.Fsnc, "Uid": uid, "E": e}


def insulin_kinetics(x, rate, p):
    u = rate * 6000 / p.BW
    ip = -(p.m2 + p.m4) * x[5] + p.m1 * x[9] + p.ka1 * x[10] + p.ka2 * x[11]
    il = -(p.m1 + p.m30) * x[9] + p.m2 * x[5]
    sc1 = u - (p.ka1 + p.kd) * x[10]
    sc2 = p.kd * x[10] - p.ka2 * x[11]
    return (ip, il, sc1, sc2), x[5] / p.Vi


def remote_insulin_action(x, concentration, p):
    return (-p.p2u * x[6] + p.p2u * (concentration - p.Ib),
            -p.ki * (x[7] - concentration),
            -p.ki * (x[8] - x[7]))


def interstitial_glucose(x, p):
    return -p.ksc * x[12] + p.ksc * x[3]


def rhs(t, x, action, params, last_Qsto, last_foodtaken):
    """Match upstream ODE callback signature; meal history fixed over step."""
    p = params
    dx = np.zeros(13)
    dx[:3], ra = gastrointestinal(x, action.CHO, p, last_Qsto, last_foodtaken)
    dx[3:5], _ = glucose_kinetics(x, ra, p)
    insulin, concentration = insulin_kinetics(x, action.insulin, p)
    dx[[5, 9, 10, 11]] = insulin
    dx[6:9] = remote_insulin_action(x, concentration, p)
    dx[12] = interstitial_glucose(x, p)
    for i in (3, 4, 5, 9, 10, 11, 12):
        dx[i] = (x[i] >= 0) * dx[i]
    return dx


def observe(x, p):
    return {"plasma_glucose": x[3] / p.Vg, "interstitial_glucose": x[12] / p.Vg}

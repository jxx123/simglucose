"""Opt-in adapter: reuse original solver and meal bookkeeping."""
from simglucose.patient.t1dpatient import T1DPatient
from .core import rhs


class ModularPatient(T1DPatient):
    model = staticmethod(rhs)

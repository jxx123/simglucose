import unittest
import numpy as np
from simglucose.patient.t1dpatient import T1DPatient, Action
from research.physiology.core import rhs, gastrointestinal, renal_excretion, glucose_kinetics, observe
from research.physiology.patient import ModularPatient


class TestPhysiology(unittest.TestCase):
    def test_derivative_parity(self):
        rng = np.random.default_rng(42)
        for group in ("adult", "adolescent", "child"):
            for i in range(1, 11):
                patient = T1DPatient.withName(f"{group}#{i:03d}")
                p = patient._params
                for meal, history in ((0, 0), (5, 40), (2, 75)):
                    x = np.asarray(patient.state, dtype=float).copy()
                    x *= rng.uniform(0.7, 1.3, 13)
                    x[:3] = [1000, 3000, 500] if history else 0
                    a = Action(CHO=meal, insulin=float(p.u2ss * p.BW / 6000))
                    old = T1DPatient.model(0, x, a, p, 0, history)
                    new = rhs(0, x, a, p, 0, history)
                    np.testing.assert_allclose(new, old, rtol=1e-12, atol=1e-12)

    def test_flux_balances(self):
        patient = T1DPatient.withName("adult#001")
        p = patient._params
        x = np.asarray(patient.state, dtype=float).copy()
        x[:3] = [1000, 2000, 3000]
        d, ra = gastrointestinal(x, 5, p, 0, 40)
        self.assertAlmostEqual(sum(d), 5000 - p.kabs*x[2])
        self.assertEqual(renal_excretion(p.ke2, p), 0)
        self.assertAlmostEqual(renal_excretion(p.ke2 + 10, p), 10*p.ke1)
        d, f = glucose_kinetics(x, ra, p)
        self.assertAlmostEqual(sum(d), f["EGP"]+f["Ra"]-f["Uii"]-f["Uid"]-f["E"])
        self.assertAlmostEqual(observe(x, p)["interstitial_glucose"], x[12]/p.Vg)

    def test_trajectory_parity(self):
        for group in ("adult", "adolescent", "child"):
            name = f"{group}#001"
            original = T1DPatient.withName(name)
            modular = ModularPatient.withName(name)
            p = original._params
            for minute in range(360):
                action = Action(CHO=45 if minute == 60 else 0,
                                insulin=float(p.u2ss*p.BW/6000))
                original.step(action)
                modular.step(action)
                np.testing.assert_allclose(modular.state, original.state, rtol=1e-8, atol=1e-7)
                self.assertAlmostEqual(modular.observation.Gsub, original.observation.Gsub, places=6)


if __name__ == "__main__":
    unittest.main()

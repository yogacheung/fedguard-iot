import unittest

from fedguard.detection.drift import AdaptiveThresholdCalibrator, PageHinkleyDriftDetector
from fedguard.federation.robust_agg import (
    DPPrivacyAccountant,
    clip_l2,
    coordinate_median,
    dp_robust_aggregate,
    krum,
    trimmed_mean,
)
from fedguard.neutralization.policy_engine import NeutralizationPolicyEngine


class TestFedGuardEnhanced(unittest.TestCase):
    def test_krum_and_trimmed_mean_reject_outlier(self):
        honest = [[1.0, 1.0], [1.1, 0.9], [0.9, 1.1], [1.05, 0.95]]
        outlier = [[50.0, -50.0]]
        updates = honest + outlier

        idx, chosen = krum(updates, num_byzantine=1)
        self.assertLess(idx, 4)
        self.assertLess(abs(chosen[0] - 1.0), 0.2)

        tm = trimmed_mean(updates, trim_ratio=0.2)
        self.assertLess(abs(tm[0] - 1.0), 0.2)

        med = coordinate_median(updates)
        self.assertAlmostEqual(med[0], 1.05, places=2)

    def test_l2_clip_and_dp_accountant(self):
        clipped = clip_l2([3.0, 4.0], max_norm=1.0)
        self.assertAlmostEqual(clipped[0], 0.6, places=5)
        self.assertAlmostEqual(clipped[1], 0.8, places=5)

        acc = DPPrivacyAccountant(noise_multiplier=1.2, delta=1e-5)
        eps1 = acc.step()
        eps2 = acc.step()
        self.assertGreater(eps2, eps1)

        agg = dp_robust_aggregate([[0.5, 0.5], [0.4, 0.6], [0.6, 0.4]], method="median", seed=42)
        self.assertEqual(len(agg), 2)

    def test_drift_detector_and_adaptive_threshold(self):
        detector = PageHinkleyDriftDetector(delta=0.01, threshold=0.3, min_samples=10)
        for _ in range(15):
            st = detector.update(0.1)
        self.assertFalse(st.drift_detected)

        triggered = False
        for _ in range(10):
            if detector.update(0.8).drift_detected:
                triggered = True
        self.assertTrue(triggered)

        cal = AdaptiveThresholdCalibrator(window_size=50, percentile=0.95, floor=0.05)
        for v in [0.10, 0.11, 0.12, 0.09, 0.10, 0.13, 0.11, 0.10, 0.12, 0.11]:
            cal.observe(v)
        self.assertFalse(cal.is_anomaly(0.11))
        self.assertTrue(cal.is_anomaly(0.45))

    def test_neutralization_policy_allowlist_and_ttl(self):
        engine = NeutralizationPolicyEngine(critical_allowlist={"10.0.0.1"}, default_ttl_seconds=60.0)
        # Critical PLC gateway must never be blocked
        plc_rec = engine.apply("10.0.0.1", anomaly_score=5.0, threshold=0.5, now=1000.0)
        self.assertEqual(plc_rec.action, "ALERT")
        self.assertNotIn("10.0.0.1", engine.active_mitigations)

        # Non-allowlisted device gets blocked and expires after TTL
        rogue_rec = engine.apply("10.0.0.99", anomaly_score=2.0, threshold=0.5, now=1000.0)
        self.assertEqual(rogue_rec.action, "BLOCK_IP")
        self.assertIn("10.0.0.99", engine.active_mitigations)
        expired = engine.expire_stale(now=1065.0)
        self.assertEqual(expired, ["10.0.0.99"])
        self.assertNotIn("10.0.0.99", engine.active_mitigations)


if __name__ == "__main__":
    unittest.main()

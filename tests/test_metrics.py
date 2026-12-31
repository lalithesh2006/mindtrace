import unittest
import numpy as np

from mindtrace.metrics import (
    clean_token,
    compute_attention_entropy,
    compute_jensen_shannon_divergence,
    compute_representation_drift,
)
from mindtrace.visuals import (
    build_attention_figure,
    build_drift_figure,
    build_entropy_figure,
    build_probability_figure,
    build_prompt_sensitivity_figure,
    build_representation_figure,
)


class TestMindTrace(unittest.TestCase):
    def test_clean_token_formats_whitespace(self):
        self.assertEqual(clean_token("\u0120robot\n"), "\u2420robot\u21b5")
        self.assertEqual(clean_token("\u2581route"), "\u2420route")

    def test_jensen_shannon_divergence_bounds_and_symmetry(self):
        p = np.array([0.7, 0.2, 0.1])
        q = np.array([0.1, 0.2, 0.7])
        self.assertLess(abs(compute_jensen_shannon_divergence(p, p)), 1e-9)
        d_pq = compute_jensen_shannon_divergence(p, q)
        d_qp = compute_jensen_shannon_divergence(q, p)
        self.assertLess(abs(d_pq - d_qp), 1e-9)
        self.assertGreater(d_pq, 0.0)
        self.assertLessEqual(d_pq, 1.0)

    def test_entropy_drift_and_figures(self):
        seq = 4
        heads = 2
        dim = 6
        uniform = np.full((heads, seq, seq), 1.0 / seq, dtype=np.float32)
        ent = compute_attention_entropy([uniform, uniform])
        self.assertEqual(len(ent), 2)
        self.assertTrue(all(v > 0.0 for v in ent))

        h0 = np.eye(seq, dim, dtype=np.float32)
        h1 = h0 * 2.0
        drift = compute_representation_drift([h0, h1])
        self.assertEqual(len(drift), 2)
        self.assertLess(abs(drift[-1] - 1.0), 1e-5)

        bundle = {
            "labels": ["0: A", "1: robot", "2: moved", "3: fast"],
            "raw_tokens": ["A", "\u0120robot", "\u0120moved", "\u0120fast"],
            "probabilities": np.array([0.4, 0.3, 0.2, 0.1]),
            "attention": [uniform],
            "hidden": [h0, h1],
        }
        self.assertTrue(build_attention_figure(bundle, 0, 0).data)
        self.assertTrue(build_entropy_figure(bundle).data)
        self.assertTrue(build_drift_figure(bundle).data)
        self.assertTrue(build_representation_figure(bundle).data)
        self.assertTrue(build_probability_figure(bundle["probabilities"], lambda i: f"t{i}", "Test").data)
        self.assertTrue(
            build_prompt_sensitivity_figure(
                bundle["probabilities"], np.array([0.1, 0.2, 0.3, 0.4]), lambda i: f"t{i}"
            ).data
        )


if __name__ == "__main__":
    unittest.main()

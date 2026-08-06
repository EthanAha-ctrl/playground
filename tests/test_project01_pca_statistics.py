from __future__ import annotations

import unittest

import torch

from llama_cpp_gemma4_teacher import (
    CudaHiddenPCAAccumulator,
    LayerPCA,
    convergence_metrics,
    eigendecompose_accumulator,
    project_hidden_direct,
)


class ConvergenceMathTests(unittest.TestCase):
    def test_direct_projection_does_not_subtract_saved_mean(self) -> None:
        hidden = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
        basis = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float64
        )
        mean = torch.tensor([100.0, 100.0, 100.0], dtype=torch.float64)
        projected = project_hidden_direct(hidden, basis, saved_mean=mean)
        torch.testing.assert_close(projected, torch.tensor([[1.0, 2.0]], dtype=torch.float64))

    def test_identical_and_rotated_bases_have_literal_metrics(self) -> None:
        mean = torch.zeros(3, dtype=torch.float64)
        eigenvalues = torch.tensor([4.0, 2.0, 1.0], dtype=torch.float64)
        basis = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float64
        )
        rotated = basis @ torch.tensor(
            [[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64
        )
        previous = {2: LayerPCA(mean, eigenvalues, basis)}
        final = {2: LayerPCA(mean, eigenvalues, rotated)}
        metrics = convergence_metrics(previous, final, {2: 5.0}, {2: 5.0})[2]
        self.assertAlmostEqual(metrics["projector_overlap"], 1.0, places=12)
        self.assertAlmostEqual(metrics["explained_variance_drift"], 0.0, places=12)
        self.assertAlmostEqual(metrics["normalized_eigenvalue_l2_drift"], 0.0, places=12)
        self.assertAlmostEqual(metrics["heldout_energy_drift"], 0.0, places=12)
        self.assertTrue(metrics["passed"])

    def test_threshold_failure_is_explicit(self) -> None:
        mean = torch.zeros(3, dtype=torch.float64)
        previous = {
            2: LayerPCA(
                mean,
                torch.tensor([4.0, 2.0, 1.0], dtype=torch.float64),
                torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.float64),
            )
        }
        final = {
            2: LayerPCA(
                mean,
                torch.tensor([3.0, 2.0, 2.0], dtype=torch.float64),
                torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.float64),
            )
        }
        metrics = convergence_metrics(previous, final, {2: 1.0}, {2: 2.0})[2]
        self.assertEqual(metrics["projector_overlap"], 0.0)
        self.assertEqual(metrics["heldout_energy_drift"], 1.0)
        self.assertFalse(metrics["passed"])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class CudaPCAArtifactTests(unittest.TestCase):
    def test_state_round_trip_and_chan_merge_match_one_shot(self) -> None:
        first_hidden = torch.tensor(
            [[[1.0, 2.0, 3.0], [4.0, 8.0, 2.0]]],
            dtype=torch.float32,
            device="cuda:0",
        )
        second_hidden = torch.tensor(
            [[[7.0, 1.0, 9.0], [2.0, 6.0, 3.0]]],
            dtype=torch.float32,
            device="cuda:0",
        )
        first = CudaHiddenPCAAccumulator([2], hidden_size=3)
        second = CudaHiddenPCAAccumulator([2], hidden_size=3)
        direct = CudaHiddenPCAAccumulator([2], hidden_size=3)
        first.update({2: first_hidden})
        second.update({2: second_hidden})
        direct.update({2: torch.cat((first_hidden, second_hidden), dim=1)})

        restored = CudaHiddenPCAAccumulator([2], hidden_size=3)
        restored.load_state_dict(first.state_dict())
        restored.merge(second)

        self.assertEqual(restored.counts, direct.counts)
        torch.testing.assert_close(restored.means[2], direct.means[2])
        torch.testing.assert_close(restored.m2[2], direct.m2[2])

    def test_fp64_eigendecomposition_is_descending_orthonormal_and_sign_canonical(self) -> None:
        hidden = torch.tensor(
            [[[1.0, 0.0, 2.0], [2.0, 1.0, 0.0], [4.0, 1.0, 3.0], [0.0, 2.0, 1.0]]],
            dtype=torch.float32,
            device="cuda:0",
        )
        accumulator = CudaHiddenPCAAccumulator([2], hidden_size=3)
        accumulator.update({2: hidden})
        layer = eigendecompose_accumulator(accumulator, output_dim=2)[2]

        self.assertEqual(layer.mean.dtype, torch.float64)
        self.assertEqual(layer.eigenvalues.dtype, torch.float64)
        self.assertEqual(layer.basis.dtype, torch.float64)
        self.assertTrue(bool(torch.all(layer.eigenvalues[:-1] >= layer.eigenvalues[1:])))
        torch.testing.assert_close(
            layer.basis.T @ layer.basis,
            torch.eye(2, dtype=torch.float64, device="cuda:0"),
        )
        pivot_rows = torch.argmax(torch.abs(layer.basis), dim=0)
        pivots = layer.basis[pivot_rows, torch.arange(2, device="cuda:0")]
        self.assertTrue(bool(torch.all(pivots >= 0)))


if __name__ == "__main__":
    unittest.main()

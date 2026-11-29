"""Small tests of the search design, the selection rule and the clipping operators.

    python -m unittest -v matched_comparison/test_science.py

The design and selection tests need only the standard library. The operator tests need PyTorch
and run on the CPU. They are skipped when PyTorch is not installed.
"""

import copy
import hashlib
import math
import random
import re
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

EXP_DIR = Path(__file__).resolve().parent
for _path in (str(EXP_DIR), str(EXP_DIR / "tuning")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import make_plan  # noqa: E402
import select_best  # noqa: E402

try:
    import torch
except ImportError:
    torch = None


def read_method_config(method):
    """The numbers of configs/<method>.yaml, read without a YAML parser."""
    text = (EXP_DIR / "configs" / f"{method}.yaml").read_text()
    values = {}
    for key, value in re.findall(r"^\s*(\w+):\s*([-+0-9.eE]+)\s*$", text, flags=re.M):
        values[key] = float(value)
    return values


class DesignTests(unittest.TestCase):
    def test_200_iid_paired_draws(self):
        candidates = make_plan.make_candidates()
        rng = random.Random(20261110)
        quantiles = set()
        for cid in range(200):
            u = [rng.random() for _ in range(6)]
            quantiles.add(u[5])
            norm = candidates["global_norm"][cid]
            for method in make_plan.METHODS:
                c = candidates[method][cid]
                self.assertEqual(c["candidate_id"], cid)
                self.assertEqual(c["optimizer"], norm["optimizer"])
                self.assertEqual(c["threshold_quantile"], u[5])
                lo, hi = (.001, 5) if method in ("spectral", "spectra") else (.01, 20)
                self.assertAlmostEqual(math.log(c["threshold"]), math.log(lo) + u[5] * math.log(hi / lo))
                for key, low, high in [("filter_lr", 5e-4, .3), ("head_lr", .05, 1.5), ("bias_lr", .005, .2),
                                       ("filter_momentum", .5, .98), ("sgd_head_momentum", .5, .98)]:
                    self.assertTrue(low < c["optimizer"][key] < high)
            self.assertEqual(candidates["layerwise_norm"][cid]["threshold"], norm["threshold"])
            self.assertEqual(candidates["spectra"][cid]["threshold"], candidates["spectral"][cid]["threshold"])
        self.assertEqual(len(quantiles), 200)

    def test_seeds_and_budget(self):
        plan = make_plan.make_plan()
        self.assertEqual(plan["tune_seeds"], [1101, 1102, 1103])
        self.assertEqual(plan["final_seeds"], [1201, 1202, 1203])
        self.assertEqual(plan["final_labels"], ["aggre", "rand1", "worst"])
        self.assertEqual(plan["tune_labels"], "aggre")
        self.assertTrue(all(len(plan["candidates"][m]) == 200 for m in make_plan.METHODS))

    def test_recorded_configs_are_search_candidates(self):
        # exp and log may differ in the last bit between platforms, hence the relative tolerance.
        candidates = make_plan.make_candidates()
        selected = {"global_norm": 120, "layerwise_norm": 25, "spectral": 149, "spectra": 156}
        for method, cid in selected.items():
            config = read_method_config(method)
            candidate = candidates[method][cid]
            self.assertEqual(config["candidate_id"], cid)
            for key, value in dict(candidate["optimizer"], threshold=candidate["threshold"]).items():
                self.assertTrue(math.isclose(config[key], value, rel_tol=1e-14, abs_tol=0), (method, key))


class SelectionTests(unittest.TestCase):
    def records(self, plan, accuracy):
        return {(cid, seed): dict(seed=seed, status="ok", metrics={"tta_val_acc": accuracy(cid)})
                for cid in range(plan["num_configs"]) for seed in plan["tune_seeds"]}

    def test_failed_seed_disqualifies_the_configuration(self):
        plan = make_plan.make_plan()
        records = self.records(plan, lambda cid: .9 if cid == 0 else .8)
        records[0, 1102].update(status="failed_numerical", metrics=None)
        scores, winner = select_best.rank(plan, "spectral", records)
        self.assertIsNone(scores[0]["mean"])
        self.assertEqual(scores[0]["failed_seeds"], [1102])
        self.assertEqual(winner["candidate_id"], 1)

    def test_best_mean_wins_and_ties_go_to_lowest_index(self):
        plan = make_plan.make_plan()
        records = self.records(plan, lambda cid: .9 if cid in (7, 150) else .8)
        _, winner = select_best.rank(plan, "global_norm", records)
        self.assertEqual(winner["candidate_id"], 7)
        records[150, 1101]["metrics"]["tta_val_acc"] = .91
        _, winner = select_best.rank(plan, "global_norm", records)
        self.assertEqual(winner["candidate_id"], 150)

    def test_missing_result_blocks_selection(self):
        plan = make_plan.make_plan()
        records = self.records(plan, lambda cid: .8)
        del records[199, 1103]
        with self.assertRaises(KeyError):
            select_best.rank(plan, "spectral", records)


class VendoredSpectraTests(unittest.TestCase):
    def test_vendored_files_match_the_pinned_upstream_bytes(self):
        import official_spectra
        self.assertEqual(official_spectra.verify_upstream_bytes(), official_spectra.SOURCE_HASHES)
        tampered = copy.deepcopy(official_spectra.SOURCE_HASHES)
        tampered["spectra.py"] = hashlib.sha256(b"changed").hexdigest()
        with patch.object(official_spectra, "SOURCE_HASHES", tampered):
            with self.assertRaises(RuntimeError):
                official_spectra.verify_upstream_bytes()


@unittest.skipUnless(torch is not None, "PyTorch required")
class OperatorTests(unittest.TestCase):
    def params(self):
        params = [torch.nn.Parameter(torch.zeros(4, dtype=torch.float16)) for _ in range(6)]
        for param in params:
            param.grad = torch.full_like(param, 60000)
        return params

    def test_fp32_norm_survives_fp16_norm_overflow_and_caps(self):
        from clippers import FP32NormClipper
        for method in ("global_norm", "layerwise_norm"):
            params = self.params()
            clip = FP32NormClipper(params, [str(i) for i in range(6)], 1., method)
            clip.clip(None)
            norms = torch.stack([x.grad.float().norm() for x in params])
            self.assertTrue(torch.isfinite(norms).all())
            cap = norms.norm() if method == "global_norm" else norms.max()
            self.assertLessEqual(float(cap), 1.001)
            self.assertEqual(clip.steps, 1)

    def test_missing_gradient_is_an_error_and_nonfinite_is_numerical(self):
        from clippers import FP32NormClipper, IsolatedSpectralClipper
        params = self.params()
        params[-1].grad = None
        clip = FP32NormClipper(params, [str(i) for i in range(6)], 1., "global_norm")
        with self.assertRaisesRegex(RuntimeError, "Missing gradient"):
            clip.clip(None)
        spec = IsolatedSpectralClipper(params, [str(i) for i in range(6)], 1., 1001)
        with self.assertRaisesRegex(RuntimeError, "Missing gradient"):
            spec.clip(None)
        params[-1].grad = torch.zeros_like(params[-1])
        params[0].grad[0] = float("inf")
        with self.assertRaises(FloatingPointError):
            clip.clip(None)
        with self.assertRaises(FloatingPointError):
            spec.clip(None)

    def test_spectral_rng_wrapper_restores_cpu_rng(self):
        from clippers import IsolatedSpectralClipper
        obj = IsolatedSpectralClipper(self.params(), [str(i) for i in range(6)], 1., 1001)
        obj._clip_all = types.MethodType(lambda self: torch.rand(17), obj)
        original = torch.random.fork_rng
        before = torch.get_rng_state().clone()
        with patch.object(torch.cuda, "current_device", return_value=0), \
                patch.object(torch.random, "fork_rng", side_effect=lambda **kw: original(devices=[])):
            obj.clip(None)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(obj.steps, 1)

    def test_spectra_default_skips_convolutions_and_all_processes_them(self):
        from spectra_vendor.spectra import SPECTRA
        from official_spectra import wrap_official_spectra
        probe = torch.nn.Parameter(torch.zeros(2, 3, 3, 3))
        def base():
            return torch.optim.SGD([probe], lr=.1, momentum=.74, nesterov=True, weight_decay=0, fused=False)
        self.assertFalse(SPECTRA(base())._should_process(probe))
        wrapped = wrap_official_spectra(base(), 1.)
        self.assertIs(type(wrapped), SPECTRA)
        self.assertTrue(wrapped._should_process(probe))
        self.assertEqual((wrapped.clip_c, wrapped.apply_to, wrapped.ns_steps), (1., "all", 10))


if __name__ == "__main__":
    unittest.main()

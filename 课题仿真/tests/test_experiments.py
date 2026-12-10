import json
from pathlib import Path
import unittest

import numpy as np

from towed_array.experiments import conditions_for, paired_interval, run_experiments


PLAN = Path(__file__).resolve().parents[1] / "configs" / "plan.json"


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(PLAN.read_text(encoding="utf-8"))

    def test_shared_baseline_is_counted_once(self):
        conditions, sweeps = conditions_for(self.config)
        self.assertEqual(len(conditions), 12)
        self.assertEqual(set(sweeps), {"E2", "E4", "E5", "E6"})
        self.assertEqual(
            set.intersection(*(set(group) for group in sweeps.values())), {"baseline"}
        )

    def test_bootstrap_resamples_paired_scene_differences(self):
        reference = np.array([20.0, -30.0, 50.0])
        improved = reference - 2.5
        self.assertEqual(paired_interval(reference - improved, 100, 101), (2.5, 2.5, 2.5))

    def test_small_run_isolates_seeds_and_emits_the_prespecified_comparisons(self):
        self.config["sampling"].update(calibration_trials=8, test_trials=5, bootstrap_draws=64)
        result = run_experiments(self.config)
        self.assertTrue(result.verification["E1"]["passed"])
        self.assertEqual(len(result.trials), 12 * 6 * 5 + 4 * 5)
        self.assertEqual(len(result.verification["E3"]["grid_check"]), 2)
        scene_seeds = {}
        for row in result.trials:
            label = row["condition"], row["trial"]
            seeds = row["estimation_seed"], row["evaluation_seed"]
            self.assertEqual(scene_seeds.setdefault(label, seeds), seeds)
        distinct = {seed for pair in scene_seeds.values() for seed in pair}
        self.assertEqual(len(distinct), 12 * 5 * 2)
        self.assertTrue(distinct.isdisjoint(result.calibration["seeds"]))
        primary = {
            (r["method"], r["reference"], r["metric"])
            for r in result.comparisons if r["prespecified"]
        }
        self.assertEqual(primary, {
            ("f_reg", "nominal", "output_sinr_db"),
            ("f_reg", "f_wls", "delay_rmse_us"),
        })
        self.assertEqual(len(result.decisions), 12)

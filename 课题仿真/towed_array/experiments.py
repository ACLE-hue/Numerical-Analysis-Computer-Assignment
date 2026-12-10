"""按计划书组织 E1–E6，并保留逐场景记录和成对统计。"""

from dataclasses import asdict, dataclass, replace

import numpy as np

from .calibration import select_parameters
from .evaluation import evaluate
from .observations import observe
from .scene import geometry, geometry_from_positions, simulate
from .solvers import DelaySolver


METRICS = ("delay_rmse_us", "coherent_loss_db", "output_sinr_db")


@dataclass(frozen=True)
class Condition:
    bend_angle_deg: float
    snr_db: float
    snapshots: int
    secondary_amplitude: float = 0.0


@dataclass
class ExperimentResult:
    sweeps: dict
    calibration: dict
    verification: dict
    trials: list
    summary: list
    comparisons: list
    decisions: list


def conditions_for(config):
    baseline = config["baseline"]
    reference = Condition(baseline["bend_angle_deg"], baseline["snr_db"], baseline["snapshots"])
    conditions = {"baseline": reference}
    sweeps = {}
    axes = (
        ("E2", "snr_db", "snr"),
        ("E4", "bend_angle_deg", "bend"),
        ("E5", "snapshots", "snapshots"),
        ("E6", "secondary_amplitude", "multipath"),
    )
    for experiment, field, prefix in axes:
        values = config["sweeps"][field]
        if len(set(values)) != len(values) or getattr(reference, field) not in values:
            raise ValueError(f"{field} sweep needs distinct values including the baseline")
        sweeps[experiment] = []
        for value in values:
            current = replace(reference, **{field: value})
            label = "baseline" if current == reference else f"{prefix}_{value:g}"
            conditions[label] = current
            sweeps[experiment].append(label)
    return conditions, sweeps


def paired_interval(differences, draws, seed):
    """以独立场景为重采样单位，区间为点态百分位区间。"""
    differences = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(differences), size=(draws, len(differences)))
    low, high = np.quantile(np.mean(differences[indices], axis=1), [0.025, 0.975])
    return float(np.mean(differences)), float(low), float(high)


def trial_seed(master, stream, condition, trial):
    sequence = np.random.SeedSequence([master, stream, condition, trial])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def _reference_checks():
    frequencies = np.array([220.0])
    spacing, direction, speed, f_ref = 1.6, 60.0, 1500.0, 200.0
    straight = geometry(3, spacing, speed, direction, 0.0)
    folded = geometry_from_positions(
        [[0, 0], [np.sqrt(3) * spacing / 2, spacing / 2], [np.sqrt(3) * spacing, 0]],
        spacing, speed, direction,
    )
    exact_delay = np.array([0, -spacing * (np.sqrt(3) - 1) / (2 * speed),
                            spacing * (1 - np.sqrt(3) / 2) / speed])
    solver = DelaySolver(3, frequencies, f_ref)
    checks = {}
    for label, scene, exact in (
        ("straight", straight, np.zeros(3)), ("three_sensors", folded, exact_delay),
    ):
        snapshots = simulate(scene, frequencies, 4, 0.0, np.random.default_rng(0), noiseless=True)
        phase = observe(snapshots.z, frequencies, scene.tau_nominal_s, f_ref)
        estimate = solver.estimate(phase.differences)
        checks[label] = {
            "expected_delay_us": (exact * 1e6).tolist(),
            "estimated_delay_us": (estimate * 1e6).tolist(),
            "phase_rad": phase.phase_rad[:, 0].tolist(),
            "max_dimensionless_error": float(np.max(np.abs(estimate - exact)) * 2 * np.pi * f_ref),
        }
    return checks


def _estimate_methods(solver, differences, eta_s, calibration, grid_checks):
    estimates = {"nominal": np.zeros_like(eta_s), "truth": eta_s}
    for name, weighted, lam in (
        ("ls", False, 0.0), ("reg", False, calibration["reg"]["fine_loss_lambda"]),
        ("f_wls", True, 0.0), ("f_reg", True, calibration["f_reg"]["fine_loss_lambda"]),
    ):
        estimates[name] = solver.estimate(differences, lam, weighted=weighted)
    if grid_checks:
        for name, weighted in (("reg", False), ("f_reg", True)):
            for label, setting in (("coarse", "coarse_loss_lambda"), ("rmse", "fine_rmse_lambda")):
                estimates[f"{name}_{label}"] = solver.estimate(
                    differences, calibration[name][setting], weighted=weighted
                )
    return estimates


def _compare(condition, values, method, reference, metric, draws, seed, *, prespecified=False):
    differences = values[method][metric] - values[reference][metric]
    if metric != "output_sinr_db":
        differences = -differences
    mean, low, high = paired_interval(differences, draws, seed)
    return {
        "condition": condition, "method": method, "reference": reference,
        "metric": metric, "n": len(differences),
        "mean_difference": mean, "ci_low": low, "ci_high": high,
        "bootstrap_seed": seed, "prespecified": prespecified,
    }


def _condition_statistics(label, condition, records, draws, seed):
    values = {
        method: {metric: np.array([row[metric] for row in rows]) for metric in METRICS}
        for method, rows in records.items()
    }
    summary = [
        {
            "condition": label, **asdict(condition), "method": method, "n": len(rows),
            **{f"mean_{metric}": float(np.mean(values[method][metric])) for metric in METRICS},
        }
        for method, rows in records.items()
    ]
    comparisons = [
        _compare(label, values, "f_reg", "nominal", metric, draws, seed,
                 prespecified=label == "baseline" and metric == "output_sinr_db")
        for metric in ("coherent_loss_db", "output_sinr_db")
    ]
    comparisons.append(_compare(
        label, values, "f_reg", "f_wls", "delay_rmse_us", draws, seed,
        prespecified=label == "baseline",
    ))
    loss, sinr = comparisons[:2]
    if loss["ci_low"] > 0 and sinr["ci_low"] > 0:
        decision = "correct"
    elif sinr["ci_high"] < 0:
        decision = "keep_nominal"
    elif loss["ci_high"] < 0 and sinr["ci_low"] > 0:
        decision = "mixed"
    else:
        decision = "inconclusive"
    return summary, comparisons, {
        "condition": label, **asdict(condition), "decision": decision,
        "loss_gain_db": loss["mean_difference"], "loss_ci_low": loss["ci_low"], "loss_ci_high": loss["ci_high"],
        "sinr_gain_db": sinr["mean_difference"], "sinr_ci_low": sinr["ci_low"], "sinr_ci_high": sinr["ci_high"],
    }


def run_experiments(config):
    """校准先冻结，然后在独立测试和评价快拍上运行各条件。"""
    baseline, sampling = config["baseline"], config["sampling"]
    master = sampling["master_seed"]
    if min(sampling["calibration_trials"], sampling["test_trials"], sampling["bootstrap_draws"]) < 2:
        raise ValueError("Calibration, test and bootstrap counts must each be at least two")
    frequencies = np.asarray(baseline["frequencies_hz"], dtype=float)
    f_ref = baseline["reference_frequency_hz"]
    solver = DelaySolver(baseline["sensor_count"], frequencies, f_ref)
    conditions, sweeps = conditions_for(config)
    scenes = {
        label: geometry(baseline["sensor_count"], baseline["spacing_m"], baseline["sound_speed_m_s"],
                        baseline["direction_deg"], condition.bend_angle_deg)
        for label, condition in conditions.items()
    }
    theoretical_phase = {
        label: -2 * np.pi * np.diff(scene.eta_s)[:, None] * frequencies
        for label, scene in scenes.items()
    }
    phase_limits = {label: float(np.max(np.abs(phase))) for label, phase in theoretical_phase.items()}
    if max(phase_limits.values()) >= np.pi:
        raise ValueError(f"Noiseless residual phase exceeds the principal branch: {phase_limits}")

    reference = scenes["baseline"]
    checks = _reference_checks()
    if any(row["max_dimensionless_error"] > 1e-8 for row in checks.values()):
        raise RuntimeError("E1 noiseless delay recovery exceeds the plan tolerance")
    calibration_seeds = [trial_seed(master, 1, 0, i) for i in range(sampling["calibration_trials"])]
    calibration_data = []
    for seed in calibration_seeds:
        snapshots = simulate(reference, frequencies, baseline["snapshots"], baseline["snr_db"],
                             np.random.default_rng(seed))
        calibration_data.append(observe(snapshots.z, frequencies, reference.tau_nominal_s, f_ref).differences)
    calibration = select_parameters(
        solver, np.stack(calibration_data), reference.eta_s, frequencies, config["calibration"]
    )
    calibration["seeds"] = calibration_seeds
    calibration["objective"] = "mean_coherent_loss_db"
    methods = calibration["methods"]

    trials, summaries, comparisons, decisions = [], [], [], []
    phase_diagnostics = {}
    numerical = {}
    analytic_errors = {}
    for index, (label, condition) in enumerate(conditions.items()):
        scene = scenes[label]
        records = {}
        branch_crossings = []
        signal = {
            "secondary_amplitude": condition.secondary_amplitude,
            "secondary_direction_deg": config["secondary_path"]["direction_deg"],
            "secondary_delay_s": config["secondary_path"]["delay_s"],
        }
        for trial in range(sampling["test_trials"]):
            estimate_seed = trial_seed(master, 2, index, trial)
            evaluate_seed = trial_seed(master, 3, index, trial)
            estimate_data = simulate(scene, frequencies, condition.snapshots, condition.snr_db,
                                     np.random.default_rng(estimate_seed), **signal)
            evaluate_data = simulate(scene, frequencies, baseline["evaluation_snapshots"], condition.snr_db,
                                     np.random.default_rng(evaluate_seed), **signal)
            phase = observe(estimate_data.z, frequencies, scene.tau_nominal_s, f_ref)
            differences = phase.differences
            branch_rate = float(np.mean(np.abs(phase.phase_rad - theoretical_phase[label]) > np.pi))
            branch_crossings.append(branch_rate)
            estimates = _estimate_methods(solver, differences, scene.eta_s, methods, label == "baseline")
            if label == "baseline" and trial == 0:
                for name, weighted in (("ls", False), ("f_wls", True)):
                    exact = solver.estimate(differences, weighted=weighted, method="analytic")
                    analytic_errors[name] = float(np.max(np.abs(estimates[name] - exact)) * 2 * np.pi * f_ref)
                for name, weighted in (("reg", False), ("f_reg", True)):
                    numerical[name] = solver.diagnostics(
                        differences, methods[name]["fine_loss_lambda"], weighted=weighted,
                        seed=trial_seed(master, 5, index, 0),
                    )
            for method, estimate in estimates.items():
                row = {
                    "condition": label, **asdict(condition), "trial": trial, "method": method,
                    "estimation_seed": estimate_seed, "evaluation_seed": evaluate_seed,
                    "phase_principal_branch_crossing_fraction": branch_rate,
                    **evaluate(evaluate_data, scene, frequencies, estimate),
                }
                records.setdefault(method, []).append(row)
                trials.append(row)
        phase_diagnostics[label] = float(np.mean(branch_crossings))
        summary, effects, decision = _condition_statistics(
            label, condition, records, sampling["bootstrap_draws"], trial_seed(master, 4, index, 0)
        )
        summaries.extend(summary)
        comparisons.extend(effects)
        decisions.append(decision)

    if max(analytic_errors.values()) > 1e-8:
        raise RuntimeError("E1 noisy LS differs from the independent cumulative solution")
    baseline_summary = {r["method"]: r for r in summaries if r["condition"] == "baseline"}
    grid_check = {}
    for name in ("reg", "f_reg"):
        fine = baseline_summary[name]["mean_coherent_loss_db"]
        coarse = baseline_summary[f"{name}_coarse"]["mean_coherent_loss_db"]
        difference = abs(fine - coarse)
        grid_check[name] = {
            "coarse_loss_db": coarse, "fine_loss_db": fine,
            "absolute_difference_db": difference, "tolerance_db": 0.1, "passed": difference <= 0.1,
        }
    verification = {
        "E1": {
            "passed": True, "dimensionless_tolerance": 1e-8, **checks,
            "noisy_analytic_max_dimensionless_difference": analytic_errors,
            "max_noiseless_phase_rad": phase_limits,
        },
        "E3": {
            "qr_svd_tolerance": 1e-10,
            "qr_svd_passed": all(d["qr_svd_relative_difference"] <= 1e-10 for d in numerical.values()),
            "perturbation_passed": all(
                d["random_bound_ratio"] <= 1 + 1e-7 and abs(d["leading_bound_ratio"] - 1) <= 1e-7
                for d in numerical.values()
            ),
            "solver_diagnostics": numerical, "grid_check": grid_check,
        },
        "mean_observed_principal_branch_crossing_fraction": phase_diagnostics,
        "baseline_bow_m": float(np.max(reference.positions_m[:, 1])),
    }
    return ExperimentResult(sweeps, calibration, verification, trials, summaries, comparisons, decisions)

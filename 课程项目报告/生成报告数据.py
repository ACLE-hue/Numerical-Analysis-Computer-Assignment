"""从正式 E1–E6 运行更新报告数值和配图。"""

import csv
import hashlib
import json
from pathlib import Path
import shutil


REPORT = Path(__file__).resolve().parent
RESULTS = REPORT.parent / "课题仿真" / "results"
RUN = RESULTS / "20261209-143244-372834"
TEX = REPORT / "LaTeX源码"
NAMES = {
    "nominal": "名义补偿", "truth": "真值补偿",
    "ls": "LS", "reg": "REG", "f_wls": "F-WLS", "f_reg": "F-REG",
}
FIGURES = {
    "geometry": "array_geometry",
    "e2": "e2_snr", "e3": "e3_calibration", "e4": "e4_bend",
    "e5": "e5_snapshots", "e6": "e6_multipath",
}


def read_json(name):
    return json.loads((RUN / name).read_text(encoding="utf-8"))


def read_rows(name):
    with (RUN / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def row(*values):
    return " & ".join(str(value) for value in values) + r" \\"


def interval(record, low, high):
    return f'[{float(record[low]):.3f}, {float(record[high]):.3f}]'


def quantity(value):
    coefficient, exponent = f"{value:.2e}".split("e")
    return rf"{coefficient}\times10^{{{int(exponent)}}}"


def math_quantity(value):
    return "$" + quantity(value) + "$"


def main():
    manifest = read_json("manifest.json")
    for name, expected in manifest["artifact_sha256"].items():
        actual = hashlib.sha256((RUN / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"运行文件与清单不一致: {name}")

    calibration = read_json("calibration.json")
    verification = read_json("verification.json")
    e1, e3 = verification["E1"], verification["E3"]
    summary = {r["method"]: r for r in read_rows("summary.csv") if r["condition"] == "baseline"}
    effects = {r["metric"]: r for r in read_rows("comparisons.csv")
               if r["condition"] == "baseline"}
    decisions = {r["condition"]: r for r in read_rows("decisions.csv")}
    y = effects["output_sinr_db"]
    r = effects["delay_rmse_us"]

    macros = {
        "BaseBow": f'{verification["baseline_bow_m"]:.3f}',
        "MainSINR": f'{float(y["mean_difference"]):.3f}',
        "MainSINRCI": interval(y, "ci_low", "ci_high"),
        "MainRMSE": f'{float(r["mean_difference"]):.2f}',
        "MainRMSECI": f'[{float(r["ci_low"]):.2f}, {float(r["ci_high"]):.2f}]',
        "BaseFREG": f'{float(summary["f_reg"]["mean_delay_rmse_us"]):.3f}',
        "BaseNominalLoss": f'{float(summary["nominal"]["mean_coherent_loss_db"]):.4f}',
        "BaseFREGLoss": f'{float(summary["f_reg"]["mean_coherent_loss_db"]):.4f}',
        "EOneError": quantity(e1["three_sensors"]["max_dimensionless_error"]),
        "EOneStraight": quantity(e1["straight"]["max_dimensionless_error"]),
        "EOneLS": quantity(e1["noisy_analytic_max_dimensionless_difference"]["ls"]),
        "EOneFW": quantity(e1["noisy_analytic_max_dimensionless_difference"]["f_wls"]),
        "MaxPhase": f'{max(e1["max_noiseless_phase_rad"].values()):.6f}',
        "MaxQRSVD": quantity(max(d["qr_svd_relative_difference"]
                                 for d in e3["solver_diagnostics"].values())),
        "LowSNRPhaseRate": f'{100 * verification["mean_observed_principal_branch_crossing_fraction"]["snr_-10"]:.3f}',
        "LowSNRGain": f'{float(decisions["snr_-10"]["sinr_gain_db"]):.3f}',
        "StraightGain": f'{float(decisions["bend_0"]["sinr_gain_db"]):.3f}',
        "MultipathGain": f'{float(decisions["multipath_0.5"]["sinr_gain_db"]):.3f}',
        "CorrectCount": sum(d["decision"] == "correct" for d in decisions.values()),
        "ConditionCount": len(decisions),
        "RunSeconds": f'{manifest["computation_seconds"]:.2f}',
        "RunPython": manifest["versions"]["python"],
        "RunNumpy": manifest["versions"]["numpy"],
        "RunMatplotlib": manifest["versions"]["matplotlib"],
        "MasterSeed": manifest["config"]["sampling"]["master_seed"],
    }
    rows = {}
    rows["BaselineRows"] = [
        row(NAMES[method], f'{float(d["mean_delay_rmse_us"]):.3f}',
            f'{float(d["mean_coherent_loss_db"]):.4f}',
            f'{float(d["mean_output_sinr_db"]):.4f}')
        for method in NAMES for d in [summary[method]]
    ]
    rows["CalibrationRows"] = [
        row(NAMES[method], f'{d["coarse_loss_lambda"]:.6f}',
            f'{d["fine_loss_lambda"]:.6f}', f'{d["fine_rmse_lambda"]:.6f}',
            f'{e3["grid_check"][method]["absolute_difference_db"]:.3f}')
        for method, d in calibration["methods"].items()
    ]
    rows["SolverRows"] = [
        row(NAMES[method], d["effective_rank"], f'{d["augmented_condition_number"]:.2f}',
            f'{d["normal_condition_number"]:.2f}',
            math_quantity(d["qr_svd_relative_difference"]),
            math_quantity(d["normal_svd_relative_difference"]))
        for method, d in e3["solver_diagnostics"].items()
    ]
    rows["PerturbationRows"] = [
        row(NAMES[method], f'{d["perturbation_operator_norm"]:.3f}',
            math_quantity(d["perturbation_norm"]), f'{d["random_bound_ratio"]:.5f}',
            f'{d["leading_bound_ratio"]:.8f}')
        for method, d in e3["solver_diagnostics"].items()
    ]
    decision_names = {"correct": "校正", "keep_nominal": "保留名义",
                      "mixed": "指标分歧", "inconclusive": "证据不足"}
    labels = {
        "baseline": "共用基准", "snr_-10": "E2  $-10$ dB", "snr_-5": "E2  $-5$ dB",
        "snr_5": "E2  5 dB", "snr_10": "E2  10 dB", "bend_0": r"E4  $0^\circ$",
        "bend_6": r"E4  $6^\circ$", "bend_20": r"E4  $20^\circ$",
        "snapshots_10": "E5  10 快拍", "snapshots_200": "E5  200 快拍",
        "multipath_0.2": "E6  幅度比 0.2", "multipath_0.5": "E6  幅度比 0.5",
    }
    rows["DecisionRows"] = [
        row(labels[label], f'{float(d["loss_gain_db"]):.3f}',
            interval(d, "loss_ci_low", "loss_ci_high"), f'{float(d["sinr_gain_db"]):.3f}',
            interval(d, "sinr_ci_low", "sinr_ci_high"), decision_names[d["decision"]])
        for label, d in decisions.items()
    ]
    generated = ["% Generated by 生成报告数据.py", *[
        rf"\newcommand{{\{name}}}{{{value}}}" for name, value in macros.items()
    ], *[
        rf"\newcommand{{\{name}}}{{%" + "\n" + "\n".join(value) + "\n}"
        for name, value in rows.items()
    ]]
    (TEX / "results.tex").write_text("\n".join(generated) + "\n", encoding="utf-8")
    figures = TEX / "figures"
    figures.mkdir(exist_ok=True)
    for name, original in FIGURES.items():
        shutil.copyfile(RUN / "figures" / f"{original}.pdf", figures / f"{name}.pdf")


if __name__ == "__main__":
    main()

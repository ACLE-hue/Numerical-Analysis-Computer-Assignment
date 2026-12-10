"""从已保存的仿真结果绘制中文报告正文图。"""

import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .scene import geometry


REPORT_WIDTH_MM = 154
SWEEPS = {
    "E2": ("e2_snr", "噪声对校正收益的影响", "snr_db", "输入信噪比（单阵元、单线谱，dB）"),
    "E4": ("e4_bend", "阵形畸变与校正收益", "bend_angle_deg", "阵段切线角幅度（°）"),
    "E5": ("e5_snapshots", "估计快拍数与校正收益", "snapshots", "估计快拍数"),
    "E6": ("e6_multipath", "相干多途下的校正收益", "secondary_amplitude", "第二路径与主路径的幅度比"),
}

METHOD_STYLES = {
    "nominal": ("名义补偿", "#5F626C", "o", ":"),
    "ls": ("LS", "#8E98A4", "v", "--"),
    "reg": ("REG", "#A07157", "s", "-."),
    "f_wls": ("F-WLS", "#63798B", "^", "--"),
    "f_reg": ("F-REG", "#126786", "o", "-"),
    "truth": ("真值补偿", "#282D33", "x", ":"),
}

SWEEP_PANELS = (
    ("输出 SINR", "output_sinr_db", "输出 SINR 增益（dB）"),
    ("相干损失", "coherent_loss_db", "相干损失改善量（dB）"),
    ("时延估计", "delay_rmse_us", "平均时延 RMSE（μs）"),
)

REPORT_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                        "PingFang SC", "SimHei", "Arial", "DejaVu Sans"],
    "font.size": 7.4, "axes.labelsize": 7.3, "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.1, "legend.fontsize": 7.1, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.64,
    "axes.edgecolor": "#565B66", "text.color": "#23272F", "axes.labelcolor": "#23272F",
    "xtick.color": "#434852", "ytick.color": "#434852", "legend.frameon": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
}


def _read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _new_figure(columns, height_mm):
    figure = Figure(figsize=(REPORT_WIDTH_MM / 25.4, height_mm / 25.4))
    FigureCanvasAgg(figure)
    figure.subplots_adjust(left=0.093, right=0.986, bottom=0.233, top=0.747,
                           wspace=0.46 if columns == 3 else 0.36)
    return figure, figure.subplots(1, columns)


def _panel(axis, letter, title, ylabel):
    axis.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(0, 4.6),
                  textcoords="offset points", va="bottom", fontsize=8.8, weight="bold")
    axis.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(11.3, 4.6),
                  textcoords="offset points", va="bottom", fontsize=7.7)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#E5E8EC", linewidth=0.43)
    axis.tick_params(axis="both", length=2.0, width=0.60, pad=2.4)
    axis.set_ylabel(ylabel, labelpad=3)


def _draw_method(axis, x, y, method, dense=False):
    label, color, marker, linestyle = METHOD_STYLES[method]
    focus = method == "f_reg"
    line, = axis.plot(
        x, y, label=label, color=color, marker=marker, linestyle=linestyle,
        linewidth=1.53 if focus else 0.93,
        markersize=2.35 if dense else (3.4 if focus else 3.0),
        markerfacecolor=color if focus else "white", markeredgewidth=0.68,
        zorder=6 if focus else 3,
    )
    return line


def _label_figure(figure, handles, title, xlabel, note):
    figure.text(0.092, 0.954, title, fontsize=10.0, weight="bold", va="top")
    legend = figure.legend(
        handles=list(handles.values()), loc="center left", bbox_to_anchor=(0.089, 0.843),
        ncols=len(handles), handlelength=2.0, columnspacing=1.24, handletextpad=0.36, borderaxespad=0,
    )
    if "f_reg" in handles:
        legend.texts[list(handles).index("f_reg")].set_weight("bold")
    figure.supxlabel(xlabel, x=0.539, y=0.097, fontsize=8.0)
    figure.text(0.092, 0.030, note, fontsize=6.5, color="#46505C")


def _save(figure, path):
    figure.savefig(path.with_suffix(".pdf"))
    figure.savefig(path.with_suffix(".png"), dpi=450)


def _plot_geometry(baseline, directory):
    scene = geometry(
        baseline["sensor_count"], baseline["spacing_m"], baseline["sound_speed_m_s"],
        baseline["direction_deg"], baseline["bend_angle_deg"],
    )
    figure, axis = _new_figure(1, 64)
    nominal, = axis.plot(
        *scene.nominal_positions_m.T, "o--", label="名义直阵",
        color=METHOD_STYLES["nominal"][1], linewidth=0.93,
        markersize=2.5, markerfacecolor="white", markeredgewidth=0.68,
    )
    bent, = axis.plot(
        *scene.positions_m.T, "o-", label="仿真阵形",
        color=METHOD_STYLES["f_reg"][1], linewidth=1.53,
        markersize=3.0, markeredgewidth=0.68,
    )
    axis.set_axisbelow(True)
    axis.grid(color="#E5E8EC", linewidth=0.43)
    axis.tick_params(axis="both", length=2.0, width=0.60, pad=2.4)
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(x=0.055)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.set_ylabel("横向坐标（m）", labelpad=3)
    bow = float(scene.positions_m[:, 1].max())
    note = (f"{baseline['sensor_count']} 个阵元，实际段长 {baseline['spacing_m']:g} m，"
            f"切线角幅度 {baseline['bend_angle_deg']:g}°，弓高 {bow:.3f} m。横纵坐标等比例。")
    _label_figure(figure, {"nominal": nominal, "bent": bent},
                  "等长阵段的线列阵几何", "纵向坐标（m）", note)
    _save(figure, directory / "array_geometry")


def _difference(rows, method, metric):
    nominal = rows.get("nominal")
    result = rows.get(method)
    if nominal is None or result is None or nominal["n"] != result["n"]:
        return np.nan
    key = f"mean_{metric}"
    difference = float(result[key]) - float(nominal[key])
    return difference if metric == "output_sinr_db" else -difference


def _series(conditions, data, methods, comparisons, metric):
    if metric == "delay_rmse_us":
        return {
            method: [float(rows[method]["mean_delay_rmse_us"]) if method in rows else np.nan
                     for rows in data]
            for method in methods
        }, []

    values = {}
    intervals = []
    for method in methods:
        pairs = [comparisons.get((condition, method, metric)) for condition in conditions]
        values[method] = [
            float(pair["mean_difference"]) if pair else _difference(rows, method, metric)
            for rows, pair in zip(data, pairs)
        ]
        if method == "f_reg":
            intervals = [
                (index, float(pair["ci_low"]), float(pair["ci_high"]))
                for index, pair in enumerate(pairs) if pair and pair["ci_low"] and pair["ci_high"]
            ]
    return values, intervals


def _plot_sweep(experiment, conditions, summary, comparisons, directory):
    stem, title, x_field, xlabel = SWEEPS[experiment]
    data = [summary[condition] for condition in conditions]
    x = np.array([float(next(iter(rows.values()))[x_field]) for rows in data])
    methods = [method for method in METHOD_STYLES if any(method in rows for rows in data)]
    sample_sizes = {int(rows[method]["n"]) for rows in data for method in methods if method in rows}
    n_min, n_max = min(sample_sizes), max(sample_sizes)
    n_label = str(n_min) if n_min == n_max else f"{n_min}–{n_max}"

    panel_data = [_series(conditions, data, methods, comparisons, metric) for _, metric, _ in SWEEP_PANELS]
    gain_extents = [0.0]
    for values, intervals in panel_data[:2]:
        gain_extents.extend(value for series in values.values() for value in series if np.isfinite(value))
        gain_extents.extend(bound for _, low, high in intervals for bound in (low, high))
    gain_min, gain_max = min(gain_extents), max(gain_extents)
    pad = max(0.07 * (gain_max - gain_min), 0.08)
    gain_limits = gain_min - pad, gain_max + pad

    figure, axes = _new_figure(3, 66)
    for letter, axis, (heading, metric, ylabel), (values, intervals) in zip(
        "abc", axes, SWEEP_PANELS, panel_data
    ):
        _panel(axis, letter, heading, ylabel)
        handles = {method: _draw_method(axis, x, values[method], method) for method in methods}
        if metric != "delay_rmse_us":
            axis.set_ylim(*gain_limits)
            if gain_min < 0:
                axis.axhspan(gain_limits[0], 0, facecolor="#F4F7F9", zorder=0)
            axis.axhline(0, color="#787F89", linewidth=0.64, zorder=2)
        else:
            maximum = max((value for series in values.values() for value in series if np.isfinite(value)), default=0)
            if maximum > 0:
                axis.set_ylim(-0.030 * maximum, 1.08 * maximum)
        if intervals:
            indices, low, high = zip(*intervals)
            positions = x[list(indices)]
            color = METHOD_STYLES["f_reg"][1]
            axis.vlines(positions, low, high, color=color, linewidth=0.87, zorder=7)
            for bounds in (low, high):
                axis.plot(positions, bounds, color=color, marker="_", markersize=4.4,
                          markeredgewidth=0.87, linestyle="none", zorder=7)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        axis.margins(x=0.063)
        axis.set_xticks(x, labels=[f"{value:g}".replace("-", "−") for value in x])

    note = f"每个条件 {n_label} 组。增益以名义补偿为基线。"
    if any(intervals for _, intervals in panel_data):
        note += "蓝线误差棒为点态 95% 成对 Bootstrap 区间。"
    _label_figure(figure, handles, f"{experiment}  {title}", xlabel, note)
    _save(figure, directory / stem)


def _plot_calibration(calibration, directory):
    figure, axes = _new_figure(2, 64)
    panels = (
        ("相干损失选参", "fine_loss_db", "fine_loss_lambda", "平均相干损失（dB）"),
        ("时延误差选参", "fine_rmse_us", "fine_rmse_lambda", "平均时延 RMSE（μs）"),
    )
    for letter, axis, (title, metric, selection, ylabel) in zip("ab", axes, panels):
        _panel(axis, letter, title, ylabel)
        handles = {}
        for method in ("reg", "f_reg"):
            record = calibration["methods"][method]
            grid, values = record["fine_grid"], record[metric]
            handles[method] = _draw_method(axis, grid, values, method, dense=True)
            selected = grid.index(record[selection])
            axis.plot(grid[selected], values[selected], marker="o", markerfacecolor="none",
                      markeredgecolor=METHOD_STYLES[method][1], markersize=6.8,
                      markeredgewidth=1.0, linestyle="none", zorder=8)
        axis.set_xscale("log")
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    n = len(calibration.get("seeds", []))
    note = "曲线为细网格均值，空心圆标示各目标的最小值。"
    if n:
        note = f"{n} 组独立校准样本。" + note
    _label_figure(figure, handles, "E3  两种校准目标的正则化参数选择", "正则化参数 λ（对数刻度）", note)
    _save(figure, directory / "e3_calibration")


def plot_results(output: Path) -> None:
    """在运行目录的 figures 下导出中文正文版 PDF 和 PNG。"""
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    experiments = manifest["experiments"]
    calibration = json.loads((output / "calibration.json").read_text(encoding="utf-8"))
    summary = {}
    for row in _read_rows(output / "summary.csv"):
        summary.setdefault(row["condition"], {})[row["method"]] = row
    comparisons = {
        (row["condition"], row["method"], row["metric"]): row
        for row in _read_rows(output / "comparisons.csv") if row["reference"] == "nominal"
    }

    directory = output / "figures"
    directory.mkdir(exist_ok=True)
    with rc_context(REPORT_STYLE):
        _plot_geometry(manifest["config"]["baseline"], directory)
        for experiment in SWEEPS:
            if experiments.get(experiment):
                _plot_sweep(experiment, experiments[experiment], summary, comparisons, directory)
        _plot_calibration(calibration, directory)

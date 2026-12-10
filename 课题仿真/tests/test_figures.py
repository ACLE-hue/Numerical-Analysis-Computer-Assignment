"""Offline plots from persisted experiment results."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


class FigureTests(unittest.TestCase):
    def test_persisted_results_generate_png_and_pdf_for_geometry_sweeps_and_calibration(self):
        from towed_array import figures

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            summary = [
                ["base", 12, 0, 50, 0, "nominal", 8, 35, 0.8, 8.0],
                ["base", 12, 0, 50, 0, "f_reg", 8, 15, 0.2, 8.6],
                ["low_snr", 12, -5, 50, 0, "nominal", 8, 35, 0.8, 3.0],
                ["low_snr", 12, -5, 50, 0, "f_reg", 8, 42, 0.9, 2.9],
                ["straight", 0, 0, 50, 0, "nominal", 8, 0, 0, 8.0],
                ["straight", 0, 0, 50, 0, "f_reg", 8, 15, 0.2, 7.8],
                ["few", 12, 0, 10, 0, "nominal", 8, 35, 0.8, 8.0],
                ["few", 12, 0, 10, 0, "f_reg", 8, 28, 0.6, 8.2],
                ["echo", 12, 0, 50, 0.2, "nominal", 8, 35, 0.8, 6.0],
                ["echo", 12, 0, 50, 0.2, "f_reg", 8, 20, 0.4, 6.4],
            ]
            with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow([
                    "condition", "bend_angle_deg", "snr_db", "snapshots", "secondary_amplitude",
                    "method", "n", "mean_delay_rmse_us", "mean_coherent_loss_db", "mean_output_sinr_db",
                ])
                writer.writerows(summary)
            with (output / "comparisons.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["condition", "method", "reference", "metric", "n", "mean_difference", "ci_low", "ci_high"])
                writer.writerows([
                    ["base", "f_reg", "nominal", "coherent_loss_db", 8, 0.6, 0.5, 0.8],
                    ["base", "f_reg", "nominal", "output_sinr_db", 8, 0.6, 0.5, 0.8],
                    ["low_snr", "f_reg", "nominal", "output_sinr_db", 8, -0.1, -0.3, 0.05],
                ])
            (output / "manifest.json").write_text(json.dumps({
                "config": {"baseline": {
                    "sensor_count": 4, "spacing_m": 1.6, "sound_speed_m_s": 1500,
                    "direction_deg": 60, "bend_angle_deg": 12,
                }},
                "experiments": {
                    "E2": ["low_snr", "base"], "E4": ["straight", "base"],
                    "E5": ["few", "base"], "E6": ["base", "echo"],
                },
            }), encoding="utf-8")
            (output / "calibration.json").write_text(json.dumps({"methods": {
                "reg": {"fine_grid": [0.01, 0.1, 1.0], "fine_loss_db": [0.8, 0.4, 0.5],
                        "fine_rmse_us": [35, 27, 22], "fine_loss_lambda": 0.1, "fine_rmse_lambda": 1.0},
                "f_reg": {"fine_grid": [0.01, 0.1, 1.0], "fine_loss_db": [0.6, 0.3, 0.4],
                          "fine_rmse_us": [32, 21, 25], "fine_loss_lambda": 0.1, "fine_rmse_lambda": 0.1},
            }}), encoding="utf-8")

            captured = {}
            save = figures._save

            def capture_labels(figure, path):
                captured[path.name] = (
                    [text.get_text() for text in figure.texts],
                    [axis.get_ylabel() for axis in figure.axes],
                    figure.get_figwidth() * 25.4,
                )
                if path.name == "e2_snr":
                    curve = next(line for line in figure.axes[0].lines if line.get_label() == "F-REG")
                    captured["e2_gain"] = list(curve.get_ydata())
                if path.name == "array_geometry":
                    axis, = figure.axes
                    nominal, bent = axis.lines
                    self.assertEqual(axis.get_aspect(), 1.0)
                    np.testing.assert_allclose(nominal.get_ydata(), np.zeros(4))
                    np.testing.assert_allclose(nominal.get_xdata(), [0, 1.6, 3.2, 4.8])
                    self.assertGreater(max(bent.get_ydata()), 0)
                    steps = np.diff(bent.get_xydata(), axis=0)
                    np.testing.assert_allclose(np.linalg.norm(steps, axis=1), [1.6] * 3)
                save(figure, path)

            with patch.object(figures, "_save", side_effect=capture_labels):
                figures.plot_results(output)

            axes = {
                "array_geometry": "纵向坐标（m）",
                "e2_snr": "输入信噪比（单阵元、单线谱，dB）",
                "e3_calibration": "正则化参数 λ（对数刻度）",
                "e4_bend": "阵段切线角幅度（°）",
                "e5_snapshots": "估计快拍数",
                "e6_multipath": "第二路径与主路径的幅度比",
            }
            for stem, x_label in axes.items():
                with self.subTest(report_layout=stem):
                    texts, y_labels, width_mm = captured[stem]
                    self.assertIn(x_label, texts)
                    self.assertAlmostEqual(width_mm, 154.0)
                    if stem == "array_geometry":
                        expected = ["横向坐标（m）"]
                    elif stem == "e3_calibration":
                        expected = ["平均相干损失（dB）", "平均时延 RMSE（μs）"]
                    else:
                        expected = ["输出 SINR 增益（dB）", "相干损失改善量（dB）", "平均时延 RMSE（μs）"]
                    self.assertEqual(y_labels, expected)
            self.assertEqual(captured["e2_gain"], [-0.1, 0.6])

            for stem in axes:
                with self.subTest(figure=stem):
                    self.assertTrue((output / "figures" / f"{stem}.pdf").read_bytes().startswith(b"%PDF-"))
                    self.assertTrue((output / "figures" / f"{stem}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

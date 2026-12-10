"""在独立单径样本上比较相干损失与时延 RMSE 两种选参目标。"""

import numpy as np

from .evaluation import coherent_loss_db, delay_rmse_us


def _score_grid(solver, differences, eta_s, frequencies_hz, grid, weighted):
    losses = []
    errors = []
    for value in grid:
        estimates = solver.estimate(differences, float(value), weighted=weighted)
        losses.append(float(np.mean(coherent_loss_db(estimates, eta_s, frequencies_hz))))
        errors.append(float(np.mean(delay_rmse_us(estimates, eta_s))))
    return losses, errors


def select_parameters(solver, differences, eta_s, frequencies_hz, settings):
    """两种方法共用校准样本和候选范围，正式参数取细网格相干损失最小值。"""
    lower, upper = float(settings["lambda_min"]), float(settings["lambda_max"])
    if not 0 < lower < upper < np.inf:
        raise ValueError("Calibration requires 0 < lambda_min < lambda_max < infinity")
    if not 3 <= settings["coarse_points"] < settings["fine_points"]:
        raise ValueError("Calibration requires at least three coarse points and a finer grid")

    searched = []
    for _ in range(5):
        searched.append([lower, upper])
        methods = {}
        expand_lower = False
        expand_upper = False
        for name, weighted in (("reg", False), ("f_reg", True)):
            schedule = {}
            for label in ("coarse", "fine"):
                grid = np.geomspace(lower, upper, num=settings[f"{label}_points"])
                losses, errors = _score_grid(solver, differences, eta_s, frequencies_hz, grid, weighted)
                loss_choice, error_choice = np.argmin(losses), np.argmin(errors)
                schedule.update({
                    f"{label}_grid": grid.tolist(),
                    f"{label}_loss_db": losses,
                    f"{label}_rmse_us": errors,
                    f"{label}_loss_lambda": float(grid[loss_choice]),
                    f"{label}_rmse_lambda": float(grid[error_choice]),
                })
                expand_lower |= 0 in (loss_choice, error_choice)
                expand_upper |= len(grid) - 1 in (loss_choice, error_choice)
            methods[name] = schedule
        if not (expand_lower or expand_upper):
            return {"searched_ranges": searched, "methods": methods}
        if expand_lower:
            lower /= 10
        if expand_upper:
            upper *= 10
    raise ValueError("Calibration optimum remains at the grid boundary after four expansions")

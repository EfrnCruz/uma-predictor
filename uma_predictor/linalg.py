"""Utilidades numericas y algebra lineal pura (stdlib, sin numpy/scipy)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

Z_10 = -1.2815515655446004
Z_90 = 1.2815515655446004


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def variance(values: Sequence[float], ddof: int = 1) -> float:
    n = len(values)
    if n <= ddof:
        return 0.0
    mu = mean(values)
    return sum((x - mu) ** 2 for x in values) / (n - ddof)


def std(values: Sequence[float], ddof: int = 1) -> float:
    v = variance(values, ddof=ddof)
    return math.sqrt(v) if v > 0 else 0.0


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normal_z(p: float) -> float:
    """Inversa de la CDF normal estandar (aproximacion de Acklam)."""
    if not (0.0 < p < 1.0):
        raise ValueError("La probabilidad p debe estar estrictamente entre 0 y 1.")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def solve_linear_system(a: Sequence[Sequence[float]], b: Sequence[float]) -> list[float]:
    """Eliminacion gaussiana con pivoteo parcial."""
    n = len(b)
    mat = [list(map(float, row)) + [float(b[i])] for i, row in enumerate(a)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot_row][col]) < 1e-12:
            mat[col][col] += 1e-9
        else:
            mat[col], mat[pivot_row] = mat[pivot_row], mat[col]
        pivot = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= pivot
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


@dataclass(frozen=True)
class RidgeSolution:
    intercept: float
    weights: tuple[float, ...]  # en escala original de X
    x_means: tuple[float, ...]
    x_stds: tuple[float, ...]
    lam: float

    def predict(self, x: Sequence[float]) -> float:
        return self.intercept + sum(w * v for w, v in zip(self.weights, x))

    def contributions(self, x: Sequence[float], names: Sequence[str] | None = None) -> dict[str, float]:
        """Contribuciones aditivas exactas respecto a la media de entrenamiento (estilo EBM)."""
        out: dict[str, float] = {}
        for idx, (w, v, mu) in enumerate(zip(self.weights, x, self.x_means)):
            key = names[idx] if names and idx < len(names) else f"x{idx}"
            out[key] = w * (v - mu)
        return out


def solve_ridge(
    x_rows: Sequence[Sequence[float]],
    y: Sequence[float],
    lam: float = 1.0,
    fit_intercept: bool = True,
) -> RidgeSolution:
    """Ajusta regresion Ridge con estandarizacion interna de variables."""
    n = len(x_rows)
    if n == 0:
        raise ValueError("x_rows no puede estar vacio.")
    p = len(x_rows[0])
    y_mean = mean(y) if fit_intercept else 0.0
    x_means = [mean([row[j] for row in x_rows]) for j in range(p)] if fit_intercept else [0.0] * p
    x_stds: list[float] = []
    for j in range(p):
        col = [row[j] - x_means[j] for row in x_rows]
        s = math.sqrt(sum(v * v for v in col) / n)
        x_stds.append(s if s > 1e-12 else 1.0)

    xs = [[(row[j] - x_means[j]) / x_stds[j] for j in range(p)] for row in x_rows]
    ys = [val - y_mean for val in y]

    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, target in zip(xs, ys):
        for i in range(p):
            ri = row[i]
            xty[i] += ri * target
            for j in range(p):
                xtx[i][j] += ri * row[j]
    for i in range(p):
        xtx[i][i] += max(0.0, float(lam))

    beta_std = solve_linear_system(xtx, xty)
    weights = [beta_std[j] / x_stds[j] for j in range(p)]
    intercept = y_mean - sum(w * mu for w, mu in zip(weights, x_means))
    return RidgeSolution(
        intercept=intercept,
        weights=tuple(weights),
        x_means=tuple(x_means),
        x_stds=tuple(x_stds),
        lam=float(lam),
    )

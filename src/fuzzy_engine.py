"""Двигуни нечіткого виводу: Мамдані (центроїд) і Такагі-Сугено (TSK, лінійні консеквенти)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping

import numpy as np

from src.fuzzy_rules import RuleBase


@dataclass(frozen=True)
class InferenceResult:
    crisp_output: float
    active_rules: int


class MamdaniEngine:
    """Мамдані: фазифікація → min-імплікація → max-агрегація → центроїд (CoG)."""

    def __init__(self, rule_base: RuleBase, grid_points: int = 2000) -> None:
        self.rb = rule_base
        self.grid = rule_base.output.grid(grid_points)
        self._consequent_mu = [
            rule_base.output.terms[rule.consequent].membership(self.grid) for rule in rule_base.rules
        ]

    def infer(self, inputs: Mapping[str, float]) -> InferenceResult:
        strengths = self.rb.firing_strengths(inputs)
        aggregated = np.zeros_like(self.grid)
        active = 0
        for w, mu in zip(strengths, self._consequent_mu):
            if w > 0.0:
                active += 1
                np.maximum(aggregated, np.minimum(w, mu), out=aggregated)
        total = aggregated.sum()
        if total <= 0.0:
            raise RuntimeError("Жодне правило не активувалось: база неповна")
        crisp = float((self.grid * aggregated).sum() / total)
        return InferenceResult(crisp, active)


class SugenoEngine:
    """Такагі-Сугено: y_i = a_i * x1/s1 + b_i * x2/s2 + c_i, вихід — зважене середнє.

    Коефіцієнти підбираються методом найменших квадратів за поверхнею Мамдані,
    тож обидва контролери мають близьку поведінку і їх можна порівнювати.
    """

    def __init__(self, rule_base: RuleBase) -> None:
        self.rb = rule_base
        self.names = rule_base.input_names
        self.scales = np.array([rule_base.inputs[n].universe[1] for n in self.names])
        m = len(self.names) + 1
        self.coeffs = np.zeros((len(rule_base.rules), m))

    def _regressors(self, inputs: Mapping[str, float]) -> np.ndarray:
        return np.array([inputs[n] / s for n, s in zip(self.names, self.scales)] + [1.0])

    def fit(self, teacher: MamdaniEngine, samples: List[Dict[str, float]]) -> float:
        """Підгонка консеквентів за еталонним контролером. Повертає RMSE на навчальній вибірці."""
        R = len(self.rb.rules)
        m = len(self.names) + 1
        A = np.zeros((len(samples), R * m))
        y = np.zeros(len(samples))
        for k, sample in enumerate(samples):
            w = self.rb.firing_strengths(sample)
            w_norm = w / w.sum()
            x = self._regressors(sample)
            for i in range(R):
                A[k, i * m:(i + 1) * m] = w_norm[i] * x
            y[k] = teacher.infer(sample).crisp_output
        theta, *_ = np.linalg.lstsq(A, y, rcond=None)
        self.coeffs = theta.reshape(R, m)
        return float(np.sqrt(np.mean((A @ theta - y) ** 2)))

    def infer(self, inputs: Mapping[str, float]) -> InferenceResult:
        w = self.rb.firing_strengths(inputs)
        active = int(np.count_nonzero(w > 0.0))
        f = self.coeffs @ self._regressors(inputs)
        crisp = float((w * f).sum() / w.sum())
        lo, hi = self.rb.output.universe
        crisp = min(hi, max(lo, crisp))
        return InferenceResult(crisp, active)

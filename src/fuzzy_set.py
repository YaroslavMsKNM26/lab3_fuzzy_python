"""Нечіткі множини та лінгвістичні змінні."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from src.fuzzy_mf import make_membership


class FuzzySet:
    """Нечіткий терм: назва і функція належності."""

    def __init__(self, name: str, mf) -> None:
        self.name = name
        self.mf = mf

    def membership(self, x):
        return self.mf.evaluate(x)


class LinguisticVariable:
    """Лінгвістична змінна: назва, універсальна множина та набір термів."""

    def __init__(self, name: str, universe: Tuple[float, float]) -> None:
        lo, hi = universe
        if lo >= hi:
            raise ValueError(f"Некоректна універсальна множина для {name}: {universe}")
        self.name = name
        self.universe = (float(lo), float(hi))
        self.terms: Dict[str, FuzzySet] = {}

    def add_term(self, term_name: str, mf) -> None:
        self.terms[term_name] = FuzzySet(term_name, mf)

    def fuzzify(self, x: float) -> Dict[str, float]:
        lo, hi = self.universe
        if not lo <= x <= hi:
            raise ValueError(f"Значення {x} поза універсальною множиною {self.name} [{lo}, {hi}]")
        return {name: float(term.membership(x)) for name, term in self.terms.items()}

    def grid(self, points: int) -> np.ndarray:
        return np.linspace(self.universe[0], self.universe[1], points)

    @classmethod
    def from_config(cls, name: str, spec: dict) -> LinguisticVariable:
        var = cls(name, tuple(spec["universe"]))
        for term_name, term_spec in spec["terms"].items():
            var.add_term(term_name, make_membership(term_spec["type"], term_spec["params"]))
        return var

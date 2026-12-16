"""Функції належності: трикутна та трапецієподібна."""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np

ArrayLike = Union[float, np.ndarray]


def _rise(x: ArrayLike, a: float, b: float) -> ArrayLike:
    """Висхідна гілка: 0 при x <= a, 1 при x >= b. Вертикальна ділянка при a == b."""
    if a == b:
        return np.where(x >= b, 1.0, 0.0)
    return np.clip((x - a) / (b - a), 0.0, 1.0)


def _fall(x: ArrayLike, c: float, d: float) -> ArrayLike:
    """Низхідна гілка: 1 при x <= c, 0 при x >= d. Вертикальна ділянка при c == d."""
    if c == d:
        return np.where(x <= c, 1.0, 0.0)
    return np.clip((d - x) / (d - c), 0.0, 1.0)


def _shape(x: ArrayLike, value: ArrayLike) -> ArrayLike:
    """Повертає float для скалярного входу і масив для масивного."""
    return float(value) if np.ndim(x) == 0 else value


class TriangularMF:
    """Трикутна функція належності з вершинами a <= b <= c."""

    def __init__(self, a: float, b: float, c: float) -> None:
        if not a <= b <= c or a == c:
            raise ValueError(f"Некоректні параметри трикутної функції: {(a, b, c)}")
        self.a, self.b, self.c = a, b, c

    def evaluate(self, x: ArrayLike) -> ArrayLike:
        result = np.minimum(_rise(x, self.a, self.b), _fall(x, self.b, self.c))
        return _shape(x, result)


class TrapezoidalMF:
    """Трапецієподібна функція належності з параметрами a <= b <= c <= d."""

    def __init__(self, a: float, b: float, c: float, d: float) -> None:
        if not a <= b <= c <= d or a == d:
            raise ValueError(f"Некоректні параметри трапецієподібної функції: {(a, b, c, d)}")
        self.a, self.b, self.c, self.d = a, b, c, d

    def evaluate(self, x: ArrayLike) -> ArrayLike:
        result = np.minimum(_rise(x, self.a, self.b), _fall(x, self.c, self.d))
        return _shape(x, result)


def make_membership(kind: str, params: Sequence[float]) -> Union[TriangularMF, TrapezoidalMF]:
    """Фабрика функцій належності за типом із конфігурації."""
    kind = kind.lower()
    if kind == "triangular":
        return TriangularMF(*params)
    if kind == "trapezoidal":
        return TrapezoidalMF(*params)
    raise ValueError(f"Невідомий тип функції належності: {kind}")

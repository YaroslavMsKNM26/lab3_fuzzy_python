"""Головний скрипт: порівняння нечітких контролерів Мамдані та Такагі-Сугено (Варіант 11)."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
import yaml
from tabulate import tabulate

from src.fuzzy_engine import InferenceResult, MamdaniEngine, SugenoEngine
from src.fuzzy_rules import RuleBase

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config" / "rules_config.yaml"
RESULTS_DIR = PROJECT_ROOT / "results"


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def grid_samples(rb: RuleBase, points: List[int]) -> List[Dict[str, float]]:
    """Рівномірна сітка значень для двох вхідних змінних."""
    name_a, name_b = rb.input_names
    xs = np.linspace(*rb.inputs[name_a].universe, points[0])
    ys = np.linspace(*rb.inputs[name_b].universe, points[1])
    return [{name_a: float(x), name_b: float(y)} for x in xs for y in ys]


def measure_time_ms(func: Callable[[], InferenceResult], repeats: int) -> float:
    """Середній час одного виводу в мілісекундах (time.perf_counter)."""
    start = time.perf_counter()
    for _ in range(repeats):
        func()
    return (time.perf_counter() - start) * 1000.0 / repeats


def measure_memory_kb(func: Callable[[], InferenceResult]) -> float:
    """Пікова пам'ять одного виводу в КБ (tracemalloc)."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    baseline, _ = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    func()
    _, peak = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()
    return (peak - baseline) / 1024.0


def shutter_label(denominator: float) -> str:
    return f"1/{denominator:.0f} с"


def sweep(engine, rb: RuleBase, contrast: float, step: float) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = rb.inputs[rb.input_names[0]].universe
    xs = np.linspace(lo, hi, int(round((hi - lo) / step)) + 1)
    name_a, name_b = rb.input_names
    ys = np.array([engine.infer({name_a: float(x), name_b: contrast}).crisp_output for x in xs])
    return xs, ys


def smoothness_row(name: str, values: np.ndarray) -> dict:
    diffs = np.abs(np.diff(values))
    return {
        "Алгоритм": name,
        "Мін. D": values.min(),
        "Макс. D": values.max(),
        "Макс. зміна за крок": diffs.max(),
        "Сумарна зміна (TV)": diffs.sum(),
    }


def save_membership_csv(rb: RuleBase, points: int = 501) -> Path:
    rows = []
    for var in [*rb.inputs.values(), rb.output]:
        xs = var.grid(points)
        for term_name, term in var.terms.items():
            mu = term.membership(xs)
            rows.extend({"variable": var.name, "term": term_name, "x": x, "mu": m}
                        for x, m in zip(xs, mu))
    path = RESULTS_DIR / "membership_functions.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def main() -> None:
    print("=" * 90)
    print("  ЛАБОРАТОРНА РОБОТА №3: НЕЧІТКА ЛОГІКА ТА НЕЧІТКИЙ ВИВІД (PYTHON 3.10+)")
    print("  ВАРІАНТ 11: Нечітка система керування експозицією камери безпілотника")
    print("=" * 90 + "\n")

    config = load_config(CONFIG_PATH)
    exp = config["experiment"]
    RESULTS_DIR.mkdir(exist_ok=True)

    rb = RuleBase.from_config(config)
    report = rb.completeness_report()
    print(f"База правил: {report['rules']} правил з {report['total_combinations']} можливих комбінацій.")
    print(f"Повнота: {'покрито всі комбінації' if not report['missing'] else report['missing']}. "
          f"Суперечності: {len(report['conflicts'])}.\n")

    mamdani = MamdaniEngine(rb, grid_points=config["output"]["grid_points"])
    sugeno = SugenoEngine(rb)
    rmse_fit = sugeno.fit(mamdani, grid_samples(rb, exp["fit_grid"]))

    # Валідація TSK на незалежній сітці
    val_samples = grid_samples(rb, exp["validation_grid"])
    errors = np.array([
        sugeno.infer(s).crisp_output - mamdani.infer(s).crisp_output for s in val_samples
    ])
    rmse_val = float(np.sqrt(np.mean(errors ** 2)))
    max_err = float(np.max(np.abs(errors)))

    # Тест-кейс
    test_inputs = exp["test_case"]
    repeats = exp["timing_repeats"]
    rows = []
    for name, engine in [("Mamdani (CoG)", mamdani), ("Takagi-Sugeno (TSK)", sugeno)]:
        call = lambda e=engine: e.infer(test_inputs)
        res = call()
        rows.append({
            "Алгоритм": name,
            "Shutter Speed": shutter_label(res.crisp_output),
            "D (crisp)": res.crisp_output,
            "Активні правила": res.active_rules,
            "Час (мс)": measure_time_ms(call, repeats),
            "Пам'ять (КБ)": measure_memory_kb(call),
        })

    print(f"Вхідні дані: освітленість = {test_inputs['illuminance']} лк, "
          f"контрастність = {test_inputs['contrast']}%\n")
    print(tabulate(pd.DataFrame(rows), headers="keys", tablefmt="github",
                   showindex=False, floatfmt=".4f"))

    # Гладкість керування за дослідженням освітленості
    xs, y_m = sweep(mamdani, rb, exp["sweep_contrast"], exp["sweep_step"])
    _, y_s = sweep(sugeno, rb, exp["sweep_contrast"], exp["sweep_step"])
    print(f"\nГладкість керування (контрастність = {exp['sweep_contrast']}%, "
          f"крок освітленості = {exp['sweep_step']} лк):")
    smooth = pd.DataFrame([smoothness_row("Mamdani (CoG)", y_m), smoothness_row("Takagi-Sugeno (TSK)", y_s)])
    print(tabulate(smooth, headers="keys", tablefmt="github", showindex=False, floatfmt=".2f"))

    print(f"\nТочність TSK відносно Мамдані: RMSE (підгонка) = {rmse_fit:.2f}, "
          f"RMSE (валідація) = {rmse_val:.2f}, макс. абсолютна похибка = {max_err:.2f} (од. знаменника витримки)")

    pd.DataFrame({"illuminance": xs, "mamdani_D": y_m, "sugeno_D": y_s}).to_csv(
        RESULTS_DIR / "sweep_illuminance.csv", index=False)
    mf_path = save_membership_csv(rb)
    print(f"\nДані збережено: {RESULTS_DIR / 'sweep_illuminance.csv'}, {mf_path}")
    print("\n[УСПІШНО] Моделювання нечіткого контролера завершено.")


if __name__ == "__main__":
    main()

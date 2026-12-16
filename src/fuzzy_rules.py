"""База нечітких правил IF-THEN."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple

import numpy as np

from src.fuzzy_set import LinguisticVariable


@dataclass(frozen=True)
class Rule:
    """ЯКЩО (змінна1 є терм1) І (змінна2 є терм2) ТОДІ (вихід є терм)."""

    antecedent: Tuple[Tuple[str, str], ...]
    consequent: str


class RuleBase:
    def __init__(
        self,
        inputs: Dict[str, LinguisticVariable],
        output: LinguisticVariable,
        rules: List[Rule],
    ) -> None:
        self.inputs = inputs
        self.output = output
        self.rules = rules
        self.input_names = list(inputs)
        self._validate()

    def _validate(self) -> None:
        for rule in self.rules:
            for var_name, term in rule.antecedent:
                if var_name not in self.inputs:
                    raise ValueError(f"Невідома вхідна змінна: {var_name}")
                if term not in self.inputs[var_name].terms:
                    raise ValueError(f"Невідомий терм {term} для {var_name}")
            if rule.consequent not in self.output.terms:
                raise ValueError(f"Невідомий терм виходу: {rule.consequent}")

    def firing_strengths(self, crisp_inputs: Mapping[str, float]) -> np.ndarray:
        """Ступені активації правил: t-норма min по антецедентах."""
        memberships = {name: self.inputs[name].fuzzify(crisp_inputs[name]) for name in self.input_names}
        strengths = np.empty(len(self.rules))
        for i, rule in enumerate(self.rules):
            strengths[i] = min(memberships[var][term] for var, term in rule.antecedent)
        return strengths

    def completeness_report(self) -> Dict[str, object]:
        """Перевірка повноти (чи покрито всі комбінації термів) і несуперечливості."""
        term_lists = [list(self.inputs[n].terms) for n in self.input_names]
        all_combos = set(itertools.product(*term_lists))
        covered: Dict[tuple, str] = {}
        conflicts = []
        for rule in self.rules:
            key = tuple(term for _, term in rule.antecedent)
            if key in covered and covered[key] != rule.consequent:
                conflicts.append((key, covered[key], rule.consequent))
            covered[key] = rule.consequent
        missing = sorted(all_combos - set(covered))
        return {
            "total_combinations": len(all_combos),
            "rules": len(self.rules),
            "missing": missing,
            "conflicts": conflicts,
        }

    @classmethod
    def from_config(cls, config: dict) -> RuleBase:
        inputs = {name: LinguisticVariable.from_config(name, spec) for name, spec in config["inputs"].items()}
        output_spec = config["output"]
        output = LinguisticVariable.from_config(output_spec["name"], output_spec)
        input_names = list(inputs)
        rules = []
        for row in config["rules"]:
            *terms, consequent = row
            antecedent = tuple(zip(input_names, terms))
            rules.append(Rule(antecedent=antecedent, consequent=consequent))
        return cls(inputs, output, rules)

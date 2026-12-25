"""Result containers for :mod:`farm.stats`."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BootstrapCIResult:
    point_estimate: float
    ci_low: float
    ci_high: float
    confidence_level: float
    n_bootstrap: int
    n: int


@dataclass(frozen=True, slots=True)
class TTestResult:
    statistic: float
    pvalue: float
    dof: float
    mean_a: float
    mean_b: float
    mean_diff: float
    ci_low: float
    ci_high: float
    confidence_level: float
    n_a: int
    n_b: int
    method: str


@dataclass(frozen=True, slots=True)
class WilcoxonResult:
    statistic: float
    pvalue: float
    n: int


@dataclass(frozen=True, slots=True)
class AutocorrCIResult:
    mean: float
    se: float
    ci_low: float
    ci_high: float
    n: int
    burn_in: int
    maxlags: int
    confidence_level: float

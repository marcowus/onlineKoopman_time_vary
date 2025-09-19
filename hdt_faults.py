"""Fault simulation scenarios for the improved HDT pneumatic drying model.

This module reuses the ``hdt`` process model to emulate several
industrial fault conditions that commonly arise in pneumatic dryers.  A
fault is represented by purposeful perturbations to either the model
inputs (boundary conditions) or the physical parameters stored in
:class:`hdt.HDTParams`.  After running each scenario, we perform
lightweight assertions to confirm that the simulated behaviour matches
qualitative expectations discussed in the accompanying analysis.

The scenarios included here correspond to the three fault categories
outlined in the user's specification:

``heater_degradation``
    The hot air temperature delivered to the HDT dryer is too low.  We
    model this by reducing ``T_hot`` by 20 K.  Less thermal energy
    reaches the tobacco, so the final moisture should be higher than in
    the nominal case.

``fan_failure``
    Air velocity through the dryer is insufficient.  Both the convective
    heat- and mass-transfer coefficients (``hHDT`` and ``kHDT``) are
    reduced by 50 %, mimicking the combined effect of fan issues and
    ducting blockages.  The outlet moisture should again increase.

``conveyor_maldistribution``
    The bed on the cooling conveyor is poorly distributed and exhibits
    agglomeration.  Only 10 % of the bed is exposed to air
    (``k_layer``), the diffusion pre-exponential factor ``D0`` is
    reduced to 40 % of its nominal value, the activation energy ``Ea``
    is increased by 20 %, and both the winnower evaporation constant
    and heat-transfer coefficient are curtailed.  These changes
    suppress internal diffusion and surface exchange, so the conveyor
    and final outlets should remain wetter.

The module exposes helper functions to run all scenarios and returns a
structured dictionary summarising the results.  When executed as a
script it prints the key performance indicators and raises an assertion
if a scenario fails to produce the expected qualitative trend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Mapping, MutableMapping

from hdt import HDTParams, predict_complete


@dataclass(frozen=True)
class Scenario:
    """Container describing a single simulation scenario.

    Attributes
    ----------
    label:
        Human-readable name shown in reports.
    adjust_inputs:
        Optional callable that mutates the base input mapping *in place*
        before simulation.  This is used for boundary-condition faults
        (e.g. lowering ``T_hot``).
    adjust_params:
        Optional callable that mutates a freshly copied
        :class:`HDTParams` instance prior to simulation.  This allows us
        to mimic physical degradation by altering transfer coefficients.
    """

    label: str
    adjust_inputs: Callable[[MutableMapping[str, float]], None] | None = None
    adjust_params: Callable[[HDTParams], None] | None = None


def run_scenario(
    scenario: Scenario,
    base_inputs: Mapping[str, float],
) -> Dict[str, float]:
    """Execute ``predict_complete`` for the provided scenario.

    Parameters
    ----------
    scenario:
        Definition containing optional adjustment functions.
    base_inputs:
        Baseline inlet conditions (wet mass flow rate, moisture, inlet
        temperature and hot-air temperature).

    Returns
    -------
    dict
        The result dictionary returned by :func:`predict_complete`.
    """

    inputs = dict(base_inputs)
    params = HDTParams()
    if scenario.adjust_inputs is not None:
        scenario.adjust_inputs(inputs)
    if scenario.adjust_params is not None:
        scenario.adjust_params(params)
    return predict_complete(
        Ft_inlet=inputs["Ft_inlet"],
        X_inlet=inputs["X_inlet"],
        T_inlet=inputs["T_inlet"],
        T_hot=inputs["T_hot"],
        p=params,
    )


def simulate_faults() -> Dict[str, Dict[str, float]]:
    """Run the baseline and three fault scenarios.

    Returns
    -------
    dict
        Mapping from scenario key to the result dictionary produced by
        :func:`predict_complete`.
    """

    base_inputs = {
        "Ft_inlet": 1.25,
        "X_inlet": 0.205,
        "T_inlet": 298.15,
        "T_hot": 423.15,
    }

    scenarios: Dict[str, Scenario] = {
        "baseline": Scenario(label="Baseline (Nominal)"),
        "heater_degradation": Scenario(
            label="Heater Degradation",
            adjust_inputs=lambda inp: inp.__setitem__("T_hot", 403.15),
        ),
        "fan_failure": Scenario(
            label="Fan or Ducting Failure",
            adjust_params=lambda p: (
                setattr(p, "hHDT", p.hHDT * 0.5),
                setattr(p, "kHDT", p.kHDT * 0.5),
            ),
        ),
        "conveyor_maldistribution": Scenario(
            label="Conveyor Maldistribution and Clumping",
            adjust_params=lambda p: (
                setattr(p, "k_layer", 0.1),
                setattr(p, "D0", p.D0 * 0.4),
                setattr(p, "Ea", p.Ea * 1.2),
                setattr(p, "k_evap_winnower", p.k_evap_winnower * 0.2),
                setattr(p, "h_winnower", p.h_winnower * 0.5),
            ),
        ),
    }

    results: Dict[str, Dict[str, float]] = {}
    for key, scenario in scenarios.items():
        results[key] = run_scenario(scenario, base_inputs)
    return results


def verify_fault_behaviour(results: Mapping[str, Mapping[str, float]]) -> None:
    """Confirm that each fault scenario matches qualitative expectations.

    The checks validate that the final moisture increases when faults
    are present and, for the heater scenario, that the dryer outlet
    temperature drops.  These assertions act as unit tests for the fault
    logic without requiring an external testing framework.
    """

    baseline = results["baseline"]

    heater = results["heater_degradation"]
    assert heater["Xcool"] > baseline["Xcool"], "Heater fault should increase final moisture"
    assert heater["THDT"] < baseline["THDT"], "Heater fault should reduce dryer outlet temperature"

    fan = results["fan_failure"]
    assert fan["Xcool"] > baseline["Xcool"], "Fan fault should increase final moisture"
    assert fan["evap_dryer"] < baseline["evap_dryer"], "Fan fault should lower dryer evaporation rate"

    conveyor = results["conveyor_maldistribution"]
    assert conveyor["XConveyor"] > baseline["XConveyor"], "Conveyor fault should raise conveyor outlet moisture"
    assert conveyor["Xcool"] > baseline["Xcool"], "Conveyor fault should keep final product wetter"


def _format_results(results: Mapping[str, Mapping[str, float]]) -> str:
    """Return a human-readable table summarising key indicators."""

    lines = []
    header = (
        "Scenario",
        "XHDT",
        "THDT (K)",
        "XConveyor",
        "TConveyor (K)",
        "Xcool",
        "Tcool (K)",
        "Drying Eff (%)",
    )
    lines.append("{:<32s} {:>8s} {:>10s} {:>12s} {:>14s} {:>8s} {:>10s} {:>14s}".format(*header))
    lines.append("-" * 118)
    for key, res in results.items():
        label = {
            "baseline": "Baseline (Nominal)",
            "heater_degradation": "Heater Degradation",
            "fan_failure": "Fan/Duct Failure",
            "conveyor_maldistribution": "Conveyor Maldistribution",
        }[key]
        lines.append(
            "{:<32s} {:8.4f} {:10.2f} {:12.4f} {:14.2f} {:8.4f} {:10.2f} {:14.2f}".format(
                label,
                res["XHDT"],
                res["THDT"],
                res["XConveyor"],
                res["TConveyor"],
                res["Xcool"],
                res["Tcool"],
                res["drying_efficiency"],
            )
        )
    return "\n".join(lines)


if __name__ == "__main__":
    fault_results = simulate_faults()
    verify_fault_behaviour(fault_results)
    print(_format_results(fault_results))

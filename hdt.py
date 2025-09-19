"""Improved HDT pneumatic drying model
-----------------------------------

This module implements a pneumatic drying process for tobacco strips.
It refactors and documents the original HDT model to clarify the
underlying physics and improve code structure.  All units follow SI
conventions: mass in kilograms, length in metres, time in seconds,
temperature in kelvin and energy in joules.

Key improvements:

* Each function now contains a docstring describing its inputs and
  outputs, including units.
* Unnecessary dependencies on seaborn and matplotlib styles have been
  removed.  When plotting, the default Matplotlib settings are used
  without specifying colours or themes.
* The heat‐ and mass‐transfer logic follows classical transport
  theory: Newton’s law of cooling for convective heat transfer and a
  mass flux proportional to the vapour density difference across the
  boundary layer.
* Physical constants and parameters are encapsulated in the
  ``HDTParams`` dataclass, making it easy to customise the model.
* Intermediate calculations are clamped within reasonable bounds to
  avoid numerical instabilities.

Usage example:

>>> from hdt_pneumatic_dryer_improved import HDTParams, predict_complete
>>> p = HDTParams()
>>> results = predict_complete(Ft_inlet=1.25, X_inlet=0.205,
...                           T_inlet=298.15, T_hot=423.15, p=p)
>>> print(results["Xcool"], results["Tcool"])

"""

from __future__ import annotations

import math
import numpy as np  # required for sensitivity analysis
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Physical constants
# -----------------------------------------------------------------------------
# Universal gas constant (J mol⁻¹ K⁻¹)
R_GAS: float = 8.314462618
# Specific gas constant for water vapour (J kg⁻¹ K⁻¹)
R_WATER: float = 461.5


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------
def safe_exp(x: float, limit: float = 700.0) -> float:
    """Return exp(x) but clamp x to avoid overflow.

    The exponential function grows very rapidly; clamping the exponent
    prevents floating–point overflow for large positive arguments.

    Parameters
    ----------
    x : float
        Exponent.
    limit : float, optional
        Maximum absolute value of the exponent; defaults to 700.

    Returns
    -------
    float
        exp(x_clamped).
    """
    x_clamped = max(-limit, min(limit, x))
    return math.exp(x_clamped)


def clamp(value: float, min_value: float, max_value: float) -> float:
    """Clamp ``value`` within the interval [min_value, max_value]."""
    if value < min_value:
        return min_value
    if value > max_value:
        return max_value
    return value


# -----------------------------------------------------------------------------
# Parameter class
# -----------------------------------------------------------------------------
@dataclass
class HDTParams:
    """Container for all adjustable parameters of the HDT drying model.

    Each attribute has an associated SI unit and a default value
    representative of typical pneumatic drying conditions for shredded
    tobacco.  Users may override these values to match a particular
    process or to perform sensitivity analyses.
    """

    # Mass transfer coefficient (m s⁻¹).  Represents a mass–transfer
    # velocity from the tobacco surface into the gas phase.  Typical
    # values for high–velocity air lie between 0.001 and 0.02 m/s.
    kHDT: float = 0.008

    # Convective heat transfer coefficient (W m⁻² K⁻¹).  Values of
    # 100–200 W m⁻² K⁻¹ are common for forced convection in pneumatic
    # dryers.  Here we choose 90 W m⁻² K⁻¹ to represent moderate
    # turbulence.  Adjust this coefficient to reflect different gas
    # velocities or geometries.
    hHDT: float = 90.0

    # Tobacco geometry (m).  Each tobacco strip is modelled as a
    # cylinder of radius ``r`` and length ``Lt``.  These values
    # determine the surface area for heat and mass transfer.
    r: float = 0.0005  # radius (0.5 mm)
    Lt: float = 0.015   # length (15 mm)

    # Specific heat contributions (J kg⁻¹ K⁻¹).  ``hCp1`` is the specific
    # heat of dry tobacco, while ``hCp2`` represents the contribution
    # from bound water.  The overall specific heat is a weighted
    # combination of these (see :func:`moisture_weighted_cp`).
    hCp1: float = 1300.0
    hCp2: float = 4186.0

    # Apparent density of tobacco (kg m⁻³).  Loose packing leads to
    # densities around 350–400 kg m⁻³.  This value affects the number
    # of particles in the dryer and thus the total surface area.
    rho_tobacco: float = 360.0

    # Water activity parameter (dimensionless).  ``haw1`` controls the
    # Arrhenius-type temperature dependence in the empirical
    # ``water_activity`` function.  The previous implementation exposed
    # additional coefficients that were never used; they have been
    # removed for clarity.
    haw1: float = -3000.0

    # Modified Oswin model parameters for equilibrium moisture.
    HXe1: float = 0.075
    HXe2: float = -0.0001
    HXe3: float = 0.55

    # Diffusion coefficient parameters (Arrhenius model).
    D0: float = 2.5e-4
    Ea: float = 3.5e4  # J mol⁻¹
    D_RH_factor: float = 0.5

    # Environmental conditions.
    RH: float = 54.83  # relative humidity (%)
    Tair: float = 298.15  # ambient temperature (K)
    P: float = 101_325.0  # atmospheric pressure (Pa)

    # Process gas humidity ratio (kg water per kg dry air).
    H_gas: float = 0.008

    # Conveyor parameters.
    k_layer: float = 0.3        # fraction of bed exposed to air (dimensionless)
    vConveyor: float = 0.6333   # conveyor speed (m s⁻¹)
    belt_width: float = 0.4     # belt width (m)
    Lthick: float = 0.03        # bed thickness (m)
    tConveyor: float = 45.0     # residence time on conveyor (s)
    h_conveyor: float = 15.0    # convective heat transfer coefficient (W m⁻² K⁻¹)

    # Winnower parameters.
    h_winnower: float = 1200.0   # effective heat transfer coefficient (W K⁻¹)
    mWinnower: float = 0.05     # resident wet mass in winnower (kg)
    XWinnower: float = 0.14     # initial dry–basis moisture of resident material
    TWinnower: float = 305.0    # initial temperature of resident material (K)
    tWinnower: float = 9.0      # residence time in the winnower (s)
    k_evap_winnower: float = 5e-4  # evaporation rate constant (s⁻¹)

    # Residence time in HDT dryer (s).
    tHDT: float = 3.0

    def copy(self) -> "HDTParams":
        """Return a deep copy of the parameters.

        The model functions may modify certain parameters (e.g.
        ``XWinnower`` and ``TWinnower``) to carry over state between
        calls.  Use this method to obtain an isolated copy before
        simulation.
        """
        return HDTParams(**asdict(self))


# -----------------------------------------------------------------------------
# Property functions
# -----------------------------------------------------------------------------
def sat_vapor_pressure(T: float) -> float:
    """Compute saturated vapour pressure of water at temperature ``T``.

    The Magnus formula is used because it provides good accuracy over
    typical drying temperatures.  The temperature is clipped to
    [−50 °C, 200 °C] to avoid extrapolation.

    Parameters
    ----------
    T : float
        Temperature in kelvin.

    Returns
    -------
    float
        Saturated vapour pressure (Pa).
    """
    # Convert to degrees Celsius and clamp within reasonable range
    T_c = clamp(T - 273.15, -50.0, 200.0)
    a, b = 17.27, 237.7
    exponent = a * T_c / (b + T_c)
    P_sat = 610.78 * safe_exp(exponent)
    return max(P_sat, 1.0)


def moisture_weighted_cp(X: float, p: HDTParams) -> float:
    """Return the specific heat capacity of wet tobacco.

    The heat capacity is modelled as a weighted average of the dry and
    water contributions on a mass basis:

    .. math::

       C_p(X) = \frac{C_{p,\text{dry}} + X C_{p,\text{water}}}{1 + X}

    Parameters
    ----------
    X : float
        Dry–basis moisture content (kg water per kg dry mass).
    p : HDTParams
        Model parameters containing ``hCp1`` and ``hCp2``.

    Returns
    -------
    float
        Specific heat capacity (J kg⁻¹ K⁻¹).
    """
    return (p.hCp1 + X * p.hCp2) / (1.0 + X)


def water_activity(T: float, X: float, p: HDTParams) -> float:
    """Estimate the water activity of wet tobacco.

    Water activity (aw) is the ratio of the vapour pressure of water in
    the material to the saturated vapour pressure at the same
    temperature.  Here aw is modelled empirically as a piecewise
    function of moisture content with an Arrhenius temperature
    correction.  This function returns a value in [0, 0.99].

    Parameters
    ----------
    T : float
        Temperature in kelvin.
    X : float
        Dry–basis moisture content (kg water per kg dry mass).
    p : HDTParams
        Model parameters containing the ``haw1`` temperature coefficient.

    Returns
    -------
    float
        Water activity (dimensionless).
    """
    # Temperature factor ensures monotonic temperature dependence
    T_ref = 298.15
    T_factor = safe_exp(p.haw1 * (1.0 / T - 1.0 / T_ref))
    # Simple piecewise moisture dependence: aw increases roughly linearly
    # up to a monolayer content and then changes slope
    X_mono = 0.05
    if X < X_mono:
        aw = (X / X_mono) * 0.3
    elif X < 0.2:
        aw = 0.3 + (X - X_mono) / (0.2 - X_mono) * 0.5
    else:
        # saturates at aw ≈ 0.99 for very wet material
        aw = 0.8 + (X - 0.2) / (0.5 - 0.2) * 0.19
    aw *= clamp(T_factor, 0.1, 10.0)
    return clamp(aw, 0.0, 0.99)


def latent_heat(T: float, X: float, aw: float) -> float:
    """Compute the latent heat of vaporisation for bound water.

    The latent heat of free water is temperature dependent.  Bound water
    requires extra energy to escape the matrix; this is accounted for
    by multiplying with ``1 + 0.25 (1 − aw)``.  See [1] for a similar
    formulation.

    Parameters
    ----------
    T : float
        Temperature in kelvin.
    X : float
        Dry–basis moisture content (unused but included for future
        extensions).
    aw : float
        Water activity (dimensionless).

    Returns
    -------
    float
        Latent heat (J kg⁻¹).
    """
    T_c = T - 273.15
    # Latent heat of free water (kJ/kg), converted to J/kg
    L_free = (2501.0 - 2.361 * T_c) * 1000.0
    binding_factor = 1.0 + 0.25 * (1.0 - aw)
    return L_free * binding_factor


def equilibrium_moisture(T: float, RH_percent: float, p: HDTParams) -> float:
    """Return the equilibrium dry–basis moisture content.

    The modified Oswin equation relates equilibrium moisture to
    temperature and relative humidity.  If ``RH_percent`` is given in
    percent, it is converted to a fraction.  The result is clipped to
    [0.001, 0.5] to avoid unrealistic values.

    Parameters
    ----------
    T : float
        Temperature (K).
    RH_percent : float
        Relative humidity (%) of the air.
    p : HDTParams
        Model parameters containing Oswin coefficients.

    Returns
    -------
    float
        Equilibrium moisture content (dry basis).
    """
    RH = clamp(RH_percent / 100.0, 0.001, 0.999)
    K = p.HXe1 + p.HXe2 * T
    Xe = K * (RH / (1.0 - RH)) ** p.HXe3
    return clamp(Xe, 0.001, 0.5)


def effective_diffusivity(T: float, RH_percent: float, X: float, p: HDTParams) -> float:
    r"""Estimate the effective moisture diffusivity in the conveyor bed.

    A simplified Arrhenius model is used for the temperature dependence,
    modified by moisture and relative humidity:

    .. math::

       D_{\mathrm{eff}} = D_0 \exp\left(-\frac{E_a}{RT}\right) (1 + 2X)(1 - f_{\mathrm{RH}}\,\mathrm{RH}),

    where :math:`\mathrm{RH}` is the relative humidity fraction.  The
    function clamps the result to the range 10⁻¹²–10⁻⁶ m² s⁻¹.

    Parameters
    ----------
    T : float
        Temperature (K).
    RH_percent : float
        Relative humidity (%) of the air.
    X : float
        Dry–basis moisture content.
    p : HDTParams
        Model parameters containing diffusion constants.

    Returns
    -------
    float
        Effective diffusivity (m² s⁻¹).
    """
    D_base = p.D0 * safe_exp(-p.Ea / (R_GAS * T))
    moisture_factor = 1.0 + 2.0 * X
    RH_factor = 1.0 - p.D_RH_factor * (RH_percent / 100.0)
    D_eff = D_base * moisture_factor * RH_factor
    return clamp(D_eff, 1e-12, 1e-6)


# -----------------------------------------------------------------------------
# Model sections
# -----------------------------------------------------------------------------
def hdt_dryer_section(
    Ft_inlet: float,
    X_inlet: float,
    T_inlet: float,
    T_hot: float,
    p: HDTParams,
) -> Tuple[float, float, float]:
    """Simulate the HDT dryer section.

    This function performs a transient simulation of the convective
    heating and evaporation of tobacco strips within the high–velocity
    dryer.  It solves ordinary differential balances for moisture and
    temperature using explicit time stepping.

    Parameters
    ----------
    Ft_inlet : float
        Wet mass flow rate entering the dryer (kg s⁻¹).
    X_inlet : float
        Inlet dry–basis moisture content (dimensionless).
    T_inlet : float
        Inlet temperature of the tobacco (K).
    T_hot : float
        Hot air temperature (K).
    p : HDTParams
        Model parameters.

    Returns
    -------
    Tuple[float, float, float]
        A tuple ``(X_out, T_out, evap_rate)`` containing the outlet
        moisture, outlet temperature and average evaporation rate
        (kg s⁻¹) over the residence time.
    """
    # Compute total mass and dry mass in the dryer
    M_wet = Ft_inlet * p.tHDT
    M_dry = M_wet / (1.0 + X_inlet)
    # Estimate total surface area by approximating each strip as a
    # cylinder; the number of particles is the total volume divided by
    # the particle volume
    volume = M_wet / p.rho_tobacco
    volume_particle = math.pi * p.r ** 2 * p.Lt
    n_particles = max(volume / max(volume_particle, 1e-12), 1.0)
    area_particle = 2.0 * math.pi * p.r * p.Lt + 2.0 * math.pi * p.r ** 2
    A_total = clamp(n_particles * area_particle, 1e-4, 1e4)
    # Time stepping
    dt = 0.1
    n_steps = max(int(p.tHDT / dt), 1)
    X = X_inlet
    T = T_inlet
    total_evap = 0.0
    for _ in range(n_steps):
        Cp = moisture_weighted_cp(X, p)
        # Convective heat transfer (Newton's law)
        q_conv = p.hHDT * A_total * (T_hot - T)
        Q_conv = q_conv * dt
        T_new = T + Q_conv / (Cp * M_wet)
        T_new = clamp(T_new, T_inlet, T_hot)
        # Mass transfer based on vapour density difference
        aw = water_activity(T_new, X, p)
        P_sat = sat_vapor_pressure(T_new)
        # Surface vapour pressure cannot exceed total pressure
        P_v_surface = min(aw * P_sat, p.P * 0.999)
        # Gas-phase vapour pressure from humidity ratio H_gas
        w = p.H_gas
        P_v_gas = w * p.P / (0.622 + w)
        rho_v_surface = P_v_surface / (R_WATER * T_new)
        rho_v_gas = P_v_gas / (R_WATER * T_new)
        mass_flux = p.kHDT * max(0.0, rho_v_surface - rho_v_gas)
        dm_evap = mass_flux * A_total * dt
        # Water available for evaporation
        water_available = M_dry * X
        dm_evap = min(dm_evap, water_available)
        # Energy available for evaporation
        L_vap = latent_heat(T_new, X, aw)
        if L_vap > 0:
            dm_max_energy = Q_conv / L_vap
            dm_evap = min(dm_evap, max(dm_max_energy, 0.0))
        # Moisture update
        if M_dry > 0:
            X_new = X - dm_evap / M_dry
        else:
            X_new = X
        # Prevent overshooting below equilibrium
        local_RH = p.RH * 0.1  # local humidity inside dryer assumed lower
        Xe = equilibrium_moisture(T_new, local_RH, p)
        X = max(Xe, X_new)
        # Evaporative cooling
        Q_evap = dm_evap * L_vap
        T = T_new - Q_evap / (Cp * M_wet) if Cp * M_wet > 0 else T_new
        T = clamp(T, T_inlet, T_hot)
        total_evap += dm_evap
    evap_rate = total_evap / p.tHDT
    return float(X), float(T), float(evap_rate)


def conveyor_section(
    Ft_dry: float,
    X_HDT: float,
    T_HDT: float,
    p: HDTParams,
) -> Tuple[float, float, float]:
    """Simulate the conveyor section with diffusion-driven drying.

    Water removal on the conveyor is governed by moisture diffusion
    within the bed and by convective cooling and evaporation to the
    ambient air.  The model solves a simplified diffusion equation
    assuming that only the top fraction (``k_layer``) of the bed
    exchanges moisture with the air.

    Parameters
    ----------
    Ft_dry : float
        Dry mass flow rate entering the conveyor (kg s⁻¹).
    X_HDT : float
        Moisture content at the dryer outlet (dry basis).
    T_HDT : float
        Temperature at the dryer outlet (K).
    p : HDTParams
        Model parameters.

    Returns
    -------
    Tuple[float, float, float]
        ``(X_out, T_out, evap_rate)``: moisture, temperature and
        average evaporation rate (kg s⁻¹).
    """
    X = X_HDT
    T = T_HDT
    total_evap = 0.0
    dt = 1.0
    n_steps = max(int(p.tConveyor / dt), 1)
    Xe = equilibrium_moisture(p.Tair, p.RH, p)
    for _ in range(n_steps):
        # Moisture diffusion term
        D_eff = effective_diffusivity(T, p.RH, X, p)
        L_char = p.Lthick / 2.0
        moisture_gradient = X - Xe
        dm_dt = D_eff * moisture_gradient / (L_char ** 2)
        dX = -p.k_layer * dm_dt * dt
        X_prev = X
        X = max(Xe, X + dX)
        # Evaporation mass (per dt) from dry mass portion of feed
        evap_mass = max(0.0, Ft_dry * (X_prev - X) * dt)
        total_evap += evap_mass
        # Heat losses: convection to ambient and latent heat of evaporation
        A_surface = p.vConveyor * dt * p.belt_width
        Q_conv = p.h_conveyor * A_surface * (T - p.Tair)
        aw = water_activity(T, X, p)
        L_vap = latent_heat(T, X, aw)
        Q_evap = evap_mass * L_vap
        mass_tobacco = Ft_dry * (1.0 + X) * dt
        Cp = moisture_weighted_cp(X, p)
        if Cp * mass_tobacco > 0.0:
            dT = -(Q_conv + Q_evap) / (Cp * mass_tobacco)
        else:
            dT = 0.0
        T = max(p.Tair, T + dT)
    evap_rate = total_evap / p.tConveyor
    return float(X), float(T), float(evap_rate)


def winnower_section(
    Ft_dry: float,
    X_HDT: float,
    T_HDT: float,
    X_conv: float,
    T_conv: float,
    p: HDTParams,
) -> Tuple[float, float, float]:
    """Simulate the winnower section where mixing and additional drying occur.

    The winnower mixes freshly dried material with a small resident mass
    to homogenise the moisture content and temperature.  A simple
    exponential model is used for further evaporation driven by air
    flow.  The resident mass properties are updated and persist
    across calls to reflect the machine's memory.

    Parameters
    ----------
    Ft_dry : float
        Dry mass flow rate entering the winnower (kg s⁻¹).
    X_HDT : float
        Moisture content at the dryer outlet (dry basis).
    T_HDT : float
        Temperature at the dryer outlet (K).
    X_conv : float
        Moisture content at conveyor outlet (dry basis).
    T_conv : float
        Temperature at conveyor outlet (K).
    p : HDTParams
        Model parameters; ``p.XWinnower`` and ``p.TWinnower`` are
        updated in place.

    Returns
    -------
    Tuple[float, float, float]
        ``(X_out, T_out, evap_rate)``: moisture, temperature and
        average evaporation rate (kg s⁻¹).
    """
    # Mixed inlet moisture: weighted average between conveyor outlet
    # (top layer) and dryer outlet (bottom layer)
    X_in = p.k_layer * X_conv + (1.0 - p.k_layer) * X_HDT
    # Mixed inlet temperature using heat–capacity weighting
    Cp_conv = moisture_weighted_cp(X_conv, p)
    Cp_HDT = moisture_weighted_cp(X_HDT, p)
    numerator = p.k_layer * Cp_conv * T_conv + (1.0 - p.k_layer) * Cp_HDT * T_HDT
    denominator = p.k_layer * Cp_conv + (1.0 - p.k_layer) * Cp_HDT + 1e-12
    T_in = numerator / denominator
    # Dry masses entering and resident (wet mass converted to dry mass)
    mA_dry = Ft_dry * p.tWinnower
    mB_dry = p.mWinnower / (1.0 + p.XWinnower)
    # Mix moisture and temperature
    X_mix = (mA_dry * X_in + mB_dry * p.XWinnower) / (mA_dry + mB_dry + 1e-12)
    Cp_A = moisture_weighted_cp(X_in, p)
    Cp_B = moisture_weighted_cp(p.XWinnower, p)
    T_mix = (
        mA_dry * Cp_A * T_in + mB_dry * Cp_B * p.TWinnower
    ) / (mA_dry * Cp_A + mB_dry * Cp_B + 1e-12)
    # Evaporation within winnower
    Xe = equilibrium_moisture(p.Tair, p.RH * 0.7, p)
    moisture_excess = max(0.0, X_mix - Xe)
    # Exponential decay model for evaporation; coefficient depends on
    # residence time and temperature difference to ambient
    evap_fraction = 1.0 - safe_exp(-p.k_evap_winnower * p.tWinnower * (T_mix - p.Tair))
    moisture_removed = moisture_excess * evap_fraction * 0.5
    X_final = max(0.0, X_mix - moisture_removed)
    # Compute energy changes
    total_mass = (mA_dry + mB_dry) * (1.0 + X_mix)
    evap_mass = (mA_dry + mB_dry) * moisture_removed
    aw = water_activity(T_mix, X_mix, p)
    L_vap = latent_heat(T_mix, X_mix, aw)
    Q_evap = evap_mass * L_vap
    Q_conv = p.h_winnower * (T_mix - p.Tair) * p.tWinnower
    Cp_final = moisture_weighted_cp(X_final, p)
    if Cp_final * total_mass > 0.0:
        T_final = T_mix - (Q_evap + Q_conv) / (Cp_final * total_mass)
    else:
        T_final = T_mix
    T_final = max(p.Tair, T_final)
    # Update resident mass state for next call
    p.XWinnower = X_final
    p.TWinnower = T_final
    # Evaporation rate (kg s⁻¹) of water leaving the winnower.
    # The rate is based on the total dry mass present (incoming plus
    # resident) and the actual moisture reduction from the mixed state.
    evap_rate = ((mA_dry + mB_dry) * max(0.0, X_mix - X_final)) / p.tWinnower
    return float(X_final), float(T_final), float(evap_rate)


# -----------------------------------------------------------------------------
# Top-level functions
# -----------------------------------------------------------------------------
def predict_complete(
    Ft_inlet: float,
    X_inlet: float,
    T_inlet: float,
    T_hot: float,
    p: Optional[HDTParams] = None,
) -> Dict[str, float]:
    """Simulate the entire HDT drying process.

    This function ties together the three model sections (dryer,
    conveyor and winnower) and returns a dictionary of key results.

    Parameters
    ----------
    Ft_inlet : float
        Wet mass flow rate at the dryer inlet (kg s⁻¹).
    X_inlet : float
        Dry–basis moisture content at the dryer inlet.
    T_inlet : float
        Temperature at the dryer inlet (K).
    T_hot : float
        Hot air temperature for the dryer (K).
    p : HDTParams, optional
        Parameter set; if ``None`` a default set is used.

    Returns
    -------
    Dict[str, float]
        Results dictionary containing outlet conditions and evaporation
        rates at each stage.  Keys include ``XHDT``, ``THDT``,
        ``XConveyor``, ``TConveyor``, ``Xcool``, ``Tcool``,
        ``evap_dryer``, ``evap_conveyor``, ``evap_winnower``,
        ``total_moisture_removed`` and ``drying_efficiency``.
    """
    if p is None:
        p = HDTParams()
    # Copy parameters because winnower state is updated in place
    params = p.copy()
    # Dryer section
    X_HDT, T_HDT, evap_dryer = hdt_dryer_section(Ft_inlet, X_inlet, T_inlet, T_hot, params)
    # Dry mass flow rate remains constant throughout
    Ft_dry = Ft_inlet / (1.0 + X_inlet)
    # Conveyor section
    X_conv, T_conv, evap_conveyor = conveyor_section(Ft_dry, X_HDT, T_HDT, params)
    # Winnower section
    X_cool, T_cool, evap_win = winnower_section(Ft_dry, X_HDT, T_HDT, X_conv, T_conv, params)
    results = {
        "XHDT": X_HDT,
        "THDT": T_HDT,
        "XConveyor": X_conv,
        "TConveyor": T_conv,
        "Xcool": X_cool,
        "Tcool": T_cool,
        "evap_dryer": evap_dryer,
        "evap_conveyor": evap_conveyor,
        "evap_winnower": evap_win,
        "total_moisture_removed": X_inlet - X_cool,
        "drying_efficiency": (X_inlet - X_cool) / X_inlet * 100.0 if X_inlet > 0.0 else 0.0,
    }
    return results


def sensitivity_analysis(
    base_inputs: Dict[str, float],
    p: Optional[HDTParams] = None,
) -> Dict[str, Dict[str, list]]:
    """Perform a sensitivity analysis on selected parameters.

    This function varies inlet conditions and model parameters one at a
    time within a specified range and records the effect on the final
    moisture and drying efficiency.  It returns a summary of results
    and also produces a grid of plots (if run interactively).

    Parameters
    ----------
    base_inputs : Dict[str, float]
        Dictionary containing baseline values for ``Ft_inlet``,
        ``X_inlet``, ``T_inlet`` and ``T_hot``.
    p : HDTParams, optional
        Base parameter set.  A copy of ``p`` is used in each
        simulation to avoid cross–contamination of state.

    Returns
    -------
    Dict[str, Dict[str, list]]
        Summary of sensitivity results for each varied variable.
    """
    if p is None:
        p = HDTParams()
    # Define variables to vary: (key, label, values, param_name or None, type)
    analyses = [
        ("X_inlet", "Inlet Moisture", list(np.linspace(0.195, 0.215, 20)), None, "input"),
        ("T_hot", "Hot Air Temperature (K)", list(np.linspace(380, 450, 20)), None, "input"),
        ("Ft_inlet", "Mass Flow Rate (kg/s)", list(np.linspace(0.8, 1.8, 20)), None, "input"),
        ("Lt", "Characteristic Length (m)", list(np.linspace(0.005, 0.025, 20)), "Lt", "param"),
        ("Ea", "Activation Energy (kJ/mol)", list(np.linspace(20, 50, 20) * 1000.0), "Ea", "param"),
        ("hHDT", "Heat Transfer Coeff (W/m^2K)", list(np.linspace(50, 300, 20)), "hHDT", "param"),
        ("kHDT", "Mass Transfer Coeff (m/s)", list(np.linspace(0.001, 0.02, 20)), "kHDT", "param"),
        ("RH", "Relative Humidity (%)", list(np.linspace(30, 80, 20)), "RH", "param"),
    ]
    # Prepare summary and figure
    results_summary: Dict[str, Dict[str, list]] = {}
    n_plots = len(analyses)
    n_cols = 4
    n_rows = (n_plots + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 12))
    fig.suptitle("Sensitivity Analysis - HDT Drying Model", fontsize=16, fontweight="bold")
    axes = axes.flatten()
    for idx, (var_name, var_label, var_range, param_name, var_type) in enumerate(analyses):
        x_vals = []
        X_cool_list = []
        eff_list = []
        for value in var_range:
            # Copy base input and parameters
            inputs = base_inputs.copy()
            params = p.copy()
            if var_type == "param":
                setattr(params, param_name, float(value))
            else:
                inputs[var_name] = float(value)
            try:
                res = predict_complete(
                    Ft_inlet=inputs["Ft_inlet"],
                    X_inlet=inputs["X_inlet"],
                    T_inlet=inputs["T_inlet"],
                    T_hot=inputs["T_hot"],
                    p=params,
                )
                X_cool_list.append(res["Xcool"])
                eff_list.append(res["drying_efficiency"])
            except Exception:
                X_cool_list.append(float("nan"))
                eff_list.append(float("nan"))
            x_vals.append(value / 1000.0 if var_name == "Ea" else value)
        # Plot results
        ax = axes[idx]
        ax2 = ax.twinx()
        ax.plot(x_vals, X_cool_list, label="Final Moisture")
        ax2.plot(x_vals, eff_list, linestyle="--", label="Efficiency (%)")
        ax.set_xlabel(var_label, fontsize=9)
        ax.set_ylabel("Final Moisture", fontsize=9)
        ax2.set_ylabel("Efficiency (%)", fontsize=9)
        ax.grid(True, alpha=0.3)
        lines = ax.get_lines() + ax2.get_lines()
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, fontsize=8, loc="best")
        ax.set_title(var_label, fontsize=10)
        results_summary[var_name] = {
            "range": var_range,
            "X_cool": X_cool_list,
            "efficiency": eff_list,
        }
    # Hide unused subplots
    for j in range(idx + 1, len(axes)):
        fig.delaxes(axes[j])
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()
    return results_summary


if __name__ == "__main__":
    # Demonstration of the improved model
    import numpy as np
    base_params = HDTParams()
    base_inputs = {
        "Ft_inlet": 1.25,
        "X_inlet": 0.205,
        "T_inlet": 298.15,
        "T_hot": 423.15,
    }
    print("Running base case simulation...")
    res = predict_complete(
        Ft_inlet=base_inputs["Ft_inlet"],
        X_inlet=base_inputs["X_inlet"],
        T_inlet=base_inputs["T_inlet"],
        T_hot=base_inputs["T_hot"],
        p=base_params,
    )
    for k, v in res.items():
        print(f"{k}: {v}")
    print("\nPerforming sensitivity analysis...")
    summary = sensitivity_analysis(base_inputs, base_params)

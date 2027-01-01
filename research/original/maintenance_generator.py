"""Corrective maintenance event and labour-burden generation."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def _centred_terms(df: pd.DataFrame, count_cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    environment = df["environment_severity"].to_numpy(dtype=float)
    dispersion = df["support_dispersion"].to_numpy(dtype=float)
    age = df["aircraft_age_months"].to_numpy(dtype=float)
    month = df["month"].to_numpy(dtype=float)
    return {
        "E_star": environment - float(count_cfg["environment_center"]),
        "D_star": dispersion - float(count_cfg["support_dispersion_center"]),
        "A_star": (age - float(count_cfg["age_center_months"])) / float(count_cfg["age_scale_months"]),
        "T_star": (month - float(count_cfg["calendar_center_month"])) / float(count_cfg["calendar_scale_months"]),
    }


def add_corrective_maintenance_outcomes(
    cfg: Dict[str, Any],
    df: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Add unplanned event counts and corrective labour-hour outcomes."""
    out = df.copy()
    ccfg = cfg["maintenance_count_model"]
    lcfg = cfg["labour_model"]

    terms_count = _centred_terms(out, ccfg)
    E_star = terms_count["E_star"]
    D_star = terms_count["D_star"]
    A_star = terms_count["A_star"]
    T_star = terms_count["T_star"]
    Q = np.maximum(out["planned_tempo_index"].to_numpy(dtype=float) - 1.0, 0.0)
    is_B = (out["configuration_block"].astype(str).to_numpy() == "B").astype(float)
    is_constrained = (out["support_regime"].astype(str).to_numpy() == "constrained").astype(float)

    log_mu = (
        np.log(out["flying_hours"].to_numpy(dtype=float) / 20.0)
        + np.log(float(ccfg["base_events_per_20_fh"]))
        + out["aircraft_random_effect_count"].to_numpy(dtype=float)
        + out["element_random_effect_count"].to_numpy(dtype=float)
        + float(ccfg["environment_coef"]) * E_star
        + float(ccfg["support_dispersion_coef"]) * D_star
        + float(ccfg["env_disp_interaction_coef"]) * E_star * D_star
        + float(ccfg["positive_tempo_coef"]) * Q
        + float(ccfg["age_coef"]) * A_star
        + float(ccfg["configuration_B_coef"]) * is_B
        + float(ccfg["constrained_regime_coef"]) * is_constrained
        + float(ccfg["calendar_time_coef"]) * T_star
    )
    mu = np.exp(log_mu)

    # Gamma-Poisson mixture implements NB with Var(N)=mu+mu^2/kappa.
    kappa = float(ccfg["negative_binomial_kappa"])
    poisson_rate = rng.gamma(shape=kappa, scale=mu / kappa)
    event_count = rng.poisson(poisson_rate).astype(int)

    # Labour-severity model. The same centred definitions are used except for
    # labour-specific coefficients and sigma.
    E_lab = out["environment_severity"].to_numpy(dtype=float) - float(lcfg["environment_center"])
    D_lab = out["support_dispersion"].to_numpy(dtype=float) - float(lcfg["support_dispersion_center"])
    A_lab = (out["aircraft_age_months"].to_numpy(dtype=float) - float(lcfg["age_center_months"])) / float(lcfg["age_scale_months"])

    eta = (
        np.log(float(lcfg["median_labour_hours_per_event"]))
        + out["aircraft_random_effect_labour"].to_numpy(dtype=float)
        + float(lcfg["environment_coef"]) * E_lab
        + float(lcfg["support_dispersion_coef"]) * D_lab
        + float(lcfg["constrained_regime_coef"]) * is_constrained
        + float(lcfg["age_coef"]) * A_lab
        + float(lcfg["configuration_B_coef"]) * is_B
    )

    labour = np.zeros(len(out), dtype=float)
    sigma = float(lcfg["lognormal_sigma_labour"])
    for idx, n_events in enumerate(event_count):
        if n_events > 0:
            labour[idx] = float(rng.lognormal(mean=eta[idx], sigma=sigma, size=int(n_events)).sum())

    out["unplanned_event_count"] = event_count
    out["corrective_labour_hours"] = labour
    return out


def add_element_aggregates_and_threshold_flag(
    df: pd.DataFrame,
    capacity_threshold: float | None,
) -> pd.DataFrame:
    """Add operating-element-month aggregate burden and threshold-exceedance flag."""
    out = df.copy()
    group_cols = ["simulation_id", "scenario_id", "element_id", "month"]
    agg = (
        out.groupby(group_cols, as_index=False)["corrective_labour_hours"]
        .sum()
        .rename(columns={"corrective_labour_hours": "element_corrective_labour_hours"})
    )
    out = out.merge(agg, on=group_cols, how="left", validate="many_to_one")
    if capacity_threshold is None:
        out["corrective_burden_threshold_exceeded"] = pd.NA
    else:
        out["corrective_burden_threshold_exceeded"] = (
            out["element_corrective_labour_hours"] > float(capacity_threshold)
        ).astype(int)
    return out

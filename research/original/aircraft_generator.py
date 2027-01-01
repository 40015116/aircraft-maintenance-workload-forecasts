"""Aircraft-level and aircraft-month covariate generation."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def generate_aircraft_table(
    cfg: Dict[str, Any],
    scenario_id: str,
    simulation_id: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate fixed aircraft-level attributes for one scenario/replicate."""
    n_aircraft = int(cfg["fleet"]["n_aircraft"])
    n_elements = int(cfg["fleet"]["n_elements"])
    aircraft_per_element = int(cfg["fleet"]["aircraft_per_element"])
    acfg = cfg["aircraft"]

    if n_aircraft != n_elements * aircraft_per_element:
        raise ValueError("n_aircraft must equal n_elements * aircraft_per_element")

    rows = []
    element_effects = {
        f"E{g:02d}": rng.normal(0.0, float(acfg["element_random_effect_count_sigma"]))
        for g in range(1, n_elements + 1)
    }

    # Static configuration allocation for S1, S2 and S4.
    static_B_count = int(round(float(cfg["configuration"]["static_B_fraction"]) * n_aircraft))
    static_config = np.array(["B"] * static_B_count + ["A"] * (n_aircraft - static_B_count), dtype=object)
    rng.shuffle(static_config)

    # S3 upgrade allocation.
    upgrade_count = int(round(float(cfg["configuration"]["S3_upgrade_fraction"]) * n_aircraft))
    upgrade_flags = np.array([True] * upgrade_count + [False] * (n_aircraft - upgrade_count), dtype=bool)
    rng.shuffle(upgrade_flags)
    upgrade_months = np.full(n_aircraft, fill_value=-1, dtype=int)
    if upgrade_count > 0:
        start = int(cfg["configuration"]["S3_upgrade_start_month"])
        end = int(cfg["configuration"]["S3_upgrade_end_month"])
        upgrade_months[upgrade_flags] = rng.integers(start, end + 1, size=upgrade_count)

    for idx in range(n_aircraft):
        element_number = idx // aircraft_per_element + 1
        element_id = f"E{element_number:02d}"
        aircraft_id = f"A{idx + 1:03d}"
        rows.append(
            {
                "simulation_id": int(simulation_id),
                "scenario_id": scenario_id,
                "aircraft_id": aircraft_id,
                "element_id": element_id,
                "initial_aircraft_age_months": rng.uniform(
                    float(acfg["initial_age_months_min"]),
                    float(acfg["initial_age_months_max"]),
                ),
                "aircraft_random_effect_count": rng.normal(0.0, float(acfg["random_effect_count_sigma"])),
                "aircraft_random_effect_labour": rng.normal(0.0, float(acfg["random_effect_labour_sigma"])),
                "element_random_effect_count": element_effects[element_id],
                "aircraft_utilisation_multiplier": rng.lognormal(
                    mean=0.0,
                    sigma=float(acfg["utilisation_multiplier_sigma"]),
                ),
                "maintenance_phase_month": int(rng.integers(1, int(cfg["scheduled_maintenance"]["interval_months"]) + 1)),
                "static_configuration_block": static_config[idx],
                "S3_upgrade_month": int(upgrade_months[idx]),
            }
        )

    return pd.DataFrame(rows)


def _configuration_for_month(row: pd.Series, scenario_id: str, month: int) -> str:
    if scenario_id == "S3":
        upgrade_month = int(row["S3_upgrade_month"])
        if upgrade_month > 0 and month >= upgrade_month:
            return "B"
        return "A"
    return str(row["static_configuration_block"])


def expand_aircraft_months(
    cfg: Dict[str, Any],
    aircraft_df: pd.DataFrame,
    context_df: pd.DataFrame,
    scenario_id: str,
    simulation_id: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Expand fixed aircraft attributes and context records to aircraft-month data."""
    n_months = int(cfg["fleet"]["n_months"])
    train_end = int(cfg["fleet"]["train_end_month"])
    val_end = int(cfg["fleet"]["validation_end_month"])
    smcfg = cfg["scheduled_maintenance"]
    ucfg = cfg["utilisation"]

    rows = []
    for _, ac in aircraft_df.iterrows():
        phase = int(ac["maintenance_phase_month"])
        interval = int(smcfg["interval_months"])
        for month in range(1, n_months + 1):
            scheduled = ((month - phase) % interval) == 0
            if scheduled:
                sched_days = int(float(smcfg["base_days"]) + rng.poisson(float(smcfg["poisson_extra_days_mean"])))
            else:
                sched_days = 0
            previous_month_scheduled = ((month - 1 - phase) % interval) == 0 if month > 1 else False

            if month <= train_end:
                part = "train"
            elif month <= val_end:
                part = "validation"
            else:
                part = "test"

            rows.append(
                {
                    "simulation_id": int(simulation_id),
                    "scenario_id": scenario_id,
                    "element_id": ac["element_id"],
                    "aircraft_id": ac["aircraft_id"],
                    "month": month,
                    "data_partition": part,
                    "aircraft_age_months": float(ac["initial_aircraft_age_months"] + (month - 1)),
                    "configuration_block": _configuration_for_month(ac, scenario_id, month),
                    "scheduled_maintenance_days": sched_days,
                    "post_scheduled_maintenance": int(previous_month_scheduled),
                    "aircraft_random_effect_count": float(ac["aircraft_random_effect_count"]),
                    "aircraft_random_effect_labour": float(ac["aircraft_random_effect_labour"]),
                    "element_random_effect_count": float(ac["element_random_effect_count"]),
                    "aircraft_utilisation_multiplier": float(ac["aircraft_utilisation_multiplier"]),
                }
            )

    base = pd.DataFrame(rows)
    df = base.merge(
        context_df,
        on=["simulation_id", "scenario_id", "element_id", "month"],
        how="left",
        validate="many_to_one",
    )
    if df["planned_tempo_index"].isna().any():
        raise RuntimeError("Context merge failed for at least one aircraft-month row")

    expected_mean_fh = (
        float(ucfg["base_monthly_flying_hours"])
        * df["planned_tempo_index"].to_numpy(dtype=float)
        * df["aircraft_utilisation_multiplier"].to_numpy(dtype=float)
        * np.exp(-float(ucfg["scheduled_maintenance_fh_decay_per_day"]) * df["scheduled_maintenance_days"].to_numpy(dtype=float))
    )
    flying_hours = rng.lognormal(
        mean=np.log(expected_mean_fh),
        sigma=float(ucfg["lognormal_sigma_flying_hours"]),
    )
    flying_hours = np.clip(
        flying_hours,
        float(ucfg["min_flying_hours"]),
        float(ucfg["max_flying_hours"]),
    )

    sortie_lambda = flying_hours / df["nominal_sortie_duration"].to_numpy(dtype=float)
    sorties = rng.poisson(np.maximum(sortie_lambda, 1e-9))
    sorties = np.maximum(sorties, 1)

    df["flying_hours"] = flying_hours.astype(float)
    df["sorties"] = sorties.astype(int)
    df["mean_sortie_duration"] = df["flying_hours"] / df["sorties"]

    return df

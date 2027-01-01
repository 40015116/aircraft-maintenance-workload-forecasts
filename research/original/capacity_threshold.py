"""Generic corrective-burden threshold generation."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .maintenance_generator import add_corrective_maintenance_outcomes


def _draw_baseline_context_block(
    cfg: Dict[str, Any],
    n_blocks: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Draw independent C1 operating-element-month descriptors for reference blocks."""
    c1 = cfg["context_states"]["descriptors"][cfg["capacity_threshold"]["reference_context"]]
    dist = cfg["context_distribution"]
    env_mean = float(c1["environment_mean"])
    disp_mean = float(c1["support_dispersion_mean"])
    env_phi = float(dist["beta_concentration_environment"])
    disp_phi = float(dist["beta_concentration_support_dispersion"])
    regimes = ["routine", "distributed", "constrained"]
    probs = [float(c1["support_regime_probs"][r]) for r in regimes]

    return pd.DataFrame(
        {
            "planned_tempo_index": rng.lognormal(
                mean=np.log(float(c1["planned_tempo_median"])),
                sigma=float(dist["lognormal_sigma_tempo"]),
                size=n_blocks,
            ),
            "environment_severity": rng.beta(env_mean * env_phi, (1.0 - env_mean) * env_phi, size=n_blocks),
            "support_dispersion": rng.beta(disp_mean * disp_phi, (1.0 - disp_mean) * disp_phi, size=n_blocks),
            "support_regime": rng.choice(regimes, p=probs, size=n_blocks),
            "nominal_sortie_duration": rng.lognormal(
                mean=np.log(float(c1["nominal_sortie_duration_median"])),
                sigma=float(dist["lognormal_sigma_sortie_duration"]),
                size=n_blocks,
            ),
        }
    )


def _simulate_reference_chunk(
    cfg: Dict[str, Any],
    n_blocks: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate aggregate corrective burdens for a chunk of reference element-months."""
    aircraft_per_element = int(cfg["fleet"]["aircraft_per_element"])
    acfg = cfg["aircraft"]
    smcfg = cfg["scheduled_maintenance"]
    ucfg = cfg["utilisation"]

    context = _draw_baseline_context_block(cfg, n_blocks, rng)
    rows: List[Dict[str, Any]] = []

    for block_idx in range(n_blocks):
        # 50/50 configuration mix where possible.
        n_B = aircraft_per_element // 2
        configs = np.array(["B"] * n_B + ["A"] * (aircraft_per_element - n_B), dtype=object)
        if len(configs) < aircraft_per_element:
            configs = np.append(configs, "A")
        rng.shuffle(configs)

        element_effect = rng.normal(0.0, float(acfg["element_random_effect_count_sigma"]))
        for a in range(aircraft_per_element):
            scheduled = rng.random() < (1.0 / float(smcfg["interval_months"]))
            sched_days = int(float(smcfg["base_days"]) + rng.poisson(float(smcfg["poisson_extra_days_mean"]))) if scheduled else 0
            row = {
                "simulation_id": 0,
                "scenario_id": "REF",
                "element_id": f"REF{block_idx:06d}",
                "aircraft_id": f"REF{block_idx:06d}_A{a:02d}",
                "month": 36,
                "data_partition": "reference",
                "aircraft_age_months": rng.uniform(
                    float(acfg["initial_age_months_min"]),
                    float(acfg["initial_age_months_max"]),
                ),
                "configuration_block": configs[a],
                "scheduled_maintenance_days": sched_days,
                "post_scheduled_maintenance": int(rng.random() < (1.0 / float(smcfg["interval_months"]))),
                "aircraft_random_effect_count": rng.normal(0.0, float(acfg["random_effect_count_sigma"])),
                "aircraft_random_effect_labour": rng.normal(0.0, float(acfg["random_effect_labour_sigma"])),
                "element_random_effect_count": element_effect,
                "aircraft_utilisation_multiplier": rng.lognormal(
                    mean=0.0,
                    sigma=float(acfg["utilisation_multiplier_sigma"]),
                ),
                "true_context_state": cfg["capacity_threshold"]["reference_context"],
            }
            for col in [
                "planned_tempo_index",
                "environment_severity",
                "support_dispersion",
                "support_regime",
                "nominal_sortie_duration",
            ]:
                row[col] = context.loc[block_idx, col]
            rows.append(row)

    df = pd.DataFrame(rows)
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
    sorties = rng.poisson(np.maximum(flying_hours / df["nominal_sortie_duration"].to_numpy(dtype=float), 1e-9))
    sorties = np.maximum(sorties, 1)
    df["flying_hours"] = flying_hours
    df["sorties"] = sorties.astype(int)
    df["mean_sortie_duration"] = df["flying_hours"] / df["sorties"]

    df = add_corrective_maintenance_outcomes(cfg, df, rng)
    burdens = df.groupby("element_id")["corrective_labour_hours"].sum().to_numpy(dtype=float)
    return burdens


def generate_reference_burdens(cfg: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """Generate independent baseline reference burdens for threshold construction."""
    tcfg = cfg["capacity_threshold"]
    n_total = int(tcfg["n_reference_element_months"])
    chunk_size = int(tcfg["chunk_size"])
    chunks = []
    remaining = n_total
    while remaining > 0:
        n_chunk = min(chunk_size, remaining)
        chunks.append(_simulate_reference_chunk(cfg, n_chunk, rng))
        remaining -= n_chunk
    return np.concatenate(chunks)


def compute_capacity_threshold(cfg: Dict[str, Any], seed: int | None = None) -> Dict[str, Any]:
    """Compute the generic corrective-burden allowance threshold.

    Returns a dictionary containing the threshold value and metadata. This
    function is deterministic for a fixed seed and configuration.
    """
    if seed is None:
        seed = int(cfg["random_seeds"]["threshold_seed"])
    rng = np.random.default_rng(seed)
    burdens = generate_reference_burdens(cfg, rng)
    q = float(cfg["capacity_threshold"]["quantile"])
    multiplier = float(cfg["capacity_threshold"]["multiplier"])
    quantile_value = float(np.quantile(burdens, q))
    threshold = float(multiplier * quantile_value)
    return {
        "capacity_threshold": threshold,
        "reference_quantile": q,
        "reference_quantile_value": quantile_value,
        "multiplier": multiplier,
        "n_reference_element_months": int(cfg["capacity_threshold"]["n_reference_element_months"]),
        "seed": int(seed),
    }

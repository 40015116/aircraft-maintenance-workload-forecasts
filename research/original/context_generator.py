"""Operating-context generation for the synthetic aircraft-support benchmark."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def _logistic(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def _draw_categorical(rng: np.random.Generator, labels: List[str], probs: List[float]) -> str:
    idx = rng.choice(len(labels), p=np.asarray(probs, dtype=float))
    return labels[int(idx)]


def _state_index(labels: List[str], state: str) -> int:
    return labels.index(state)


def _draw_descriptors_for_state(
    rng: np.random.Generator,
    cfg: Dict[str, Any],
    state: str,
) -> Dict[str, Any]:
    desc = cfg["context_states"]["descriptors"][state]
    dist = cfg["context_distribution"]

    tempo = rng.lognormal(
        mean=np.log(float(desc["planned_tempo_median"])),
        sigma=float(dist["lognormal_sigma_tempo"]),
    )

    env_mean = float(desc["environment_mean"])
    env_phi = float(dist["beta_concentration_environment"])
    env = rng.beta(env_mean * env_phi, (1.0 - env_mean) * env_phi)

    disp_mean = float(desc["support_dispersion_mean"])
    disp_phi = float(dist["beta_concentration_support_dispersion"])
    disp = rng.beta(disp_mean * disp_phi, (1.0 - disp_mean) * disp_phi)

    duration = rng.lognormal(
        mean=np.log(float(desc["nominal_sortie_duration_median"])),
        sigma=float(dist["lognormal_sigma_sortie_duration"]),
    )

    probs_dict = desc["support_regime_probs"]
    regime_labels = ["routine", "distributed", "constrained"]
    regime_probs = [float(probs_dict[label]) for label in regime_labels]
    regime = _draw_categorical(rng, regime_labels, regime_probs)

    return {
        "planned_tempo_index": float(tempo),
        "environment_severity": float(env),
        "support_dispersion": float(disp),
        "support_regime": regime,
        "nominal_sortie_duration": float(duration),
    }


def _transition_for_structured_scenario(cfg: Dict[str, Any], scenario_id: str, next_month: int) -> np.ndarray:
    if scenario_id == "S1":
        return np.asarray(cfg["scenario_markov"]["S1"]["transition"], dtype=float)
    if scenario_id == "S2":
        test_start = int(cfg["scenario_markov"]["S2"]["test"]["starts_at_month"])
        key = "test" if next_month >= test_start else "early"
        return np.asarray(cfg["scenario_markov"]["S2"][key]["transition"], dtype=float)
    if scenario_id == "S3":
        late_start = int(cfg["scenario_markov"]["S3"]["late"]["starts_at_month"])
        key = "late" if next_month >= late_start else "early"
        return np.asarray(cfg["scenario_markov"]["S3"][key]["transition"], dtype=float)
    raise ValueError(f"Unsupported structured scenario: {scenario_id}")


def _initial_probs_for_structured_scenario(cfg: Dict[str, Any], scenario_id: str) -> np.ndarray:
    if scenario_id == "S1":
        return np.asarray(cfg["scenario_markov"]["S1"]["initial_probs"], dtype=float)
    if scenario_id == "S2":
        return np.asarray(cfg["scenario_markov"]["S2"]["early"]["initial_probs"], dtype=float)
    if scenario_id == "S3":
        return np.asarray(cfg["scenario_markov"]["S3"]["early"]["initial_probs"], dtype=float)
    raise ValueError(f"Unsupported structured scenario: {scenario_id}")


def generate_structured_contexts(
    cfg: Dict[str, Any],
    scenario_id: str,
    simulation_id: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate contexts for S1-S3 using latent Markov states.

    The latent state is used only to generate observable conditions and for
    verification. It does not enter the maintenance outcome equations directly.
    """
    labels = list(cfg["context_states"]["labels"])
    n_elements = int(cfg["fleet"]["n_elements"])
    n_months = int(cfg["fleet"]["n_months"])

    rows = []
    initial_probs = _initial_probs_for_structured_scenario(cfg, scenario_id)

    for g in range(1, n_elements + 1):
        state_idx = int(rng.choice(len(labels), p=initial_probs))
        for month in range(1, n_months + 1):
            state = labels[state_idx]
            descriptors = _draw_descriptors_for_state(rng, cfg, state)
            rows.append(
                {
                    "simulation_id": int(simulation_id),
                    "scenario_id": scenario_id,
                    "element_id": f"E{g:02d}",
                    "month": month,
                    "true_context_state": state,
                    **descriptors,
                }
            )
            if month < n_months:
                P = _transition_for_structured_scenario(cfg, scenario_id, next_month=month + 1)
                state_idx = int(rng.choice(len(labels), p=P[state_idx, :]))

    return pd.DataFrame(rows)


def generate_continuous_contexts(
    cfg: Dict[str, Any],
    simulation_id: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate S4 continuous-context negative-control data.

    There is no true discrete context state in S4. Any later clustering therefore
    represents a discretisation of continuous conditions, not recovery of a true
    state structure.
    """
    ccfg = cfg["continuous_context"]
    n_elements = int(cfg["fleet"]["n_elements"])
    n_months = int(cfg["fleet"]["n_months"])
    phi = float(ccfg["ar_phi"])
    innovation_sigma = float(np.sqrt(1.0 - phi**2))

    rows = []
    for g in range(1, n_elements + 1):
        u_env = rng.normal(0.0, 1.0)
        u_disp = rng.normal(0.0, 1.0)
        for month in range(1, n_months + 1):
            if month > 1:
                u_env = phi * u_env + rng.normal(0.0, innovation_sigma)
                u_disp = phi * u_disp + rng.normal(0.0, innovation_sigma)

            environment = _logistic(
                float(ccfg["environment_intercept"]) + float(ccfg["environment_loading"]) * u_env
            )
            dispersion = _logistic(
                float(ccfg["dispersion_intercept"]) + float(ccfg["dispersion_loading"]) * u_disp
            )
            tempo = np.exp(
                np.log(float(ccfg["tempo_log_median"]))
                + float(ccfg["tempo_loading_environment"]) * u_env
                + float(ccfg["tempo_loading_dispersion"]) * u_disp
                + rng.normal(0.0, float(ccfg["tempo_noise_sigma"]))
            )
            duration = np.exp(
                np.log(float(ccfg["sortie_duration_log_median"]))
                + float(ccfg["sortie_duration_loading_environment"]) * u_env
                + float(ccfg["sortie_duration_loading_dispersion"]) * u_disp
                + rng.normal(0.0, float(ccfg["sortie_duration_noise_sigma"]))
            )

            # Smooth support-regime probabilities; no latent classes are used.
            logits = np.array(
                [
                    1.20 - 1.20 * dispersion - 0.80 * environment,
                    0.20 + 1.10 * dispersion + 0.20 * environment,
                    -1.00 + 0.80 * dispersion + 1.00 * environment + 0.20 * max(tempo - 1.0, 0.0),
                ],
                dtype=float,
            )
            logits -= logits.max()
            probs = np.exp(logits) / np.exp(logits).sum()
            regime = _draw_categorical(rng, ["routine", "distributed", "constrained"], probs.tolist())

            rows.append(
                {
                    "simulation_id": int(simulation_id),
                    "scenario_id": "S4",
                    "element_id": f"E{g:02d}",
                    "month": month,
                    "true_context_state": "continuous_no_discrete_state",
                    "planned_tempo_index": float(tempo),
                    "environment_severity": float(environment),
                    "support_dispersion": float(dispersion),
                    "support_regime": regime,
                    "nominal_sortie_duration": float(duration),
                }
            )

    return pd.DataFrame(rows)


def generate_contexts(
    cfg: Dict[str, Any],
    scenario_id: str,
    simulation_id: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate operating-element-month context table for a scenario."""
    if scenario_id in {"S1", "S2", "S3"}:
        return generate_structured_contexts(cfg, scenario_id, simulation_id, rng)
    if scenario_id == "S4":
        return generate_continuous_contexts(cfg, simulation_id, rng)
    raise ValueError(f"Unknown scenario_id: {scenario_id}")

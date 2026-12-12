from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Federated-learning Sybil-attack simulator
# Educational two-parameter model. This is not a real ML training pipeline.
# -----------------------------------------------------------------------------


@dataclass
class SimulationResult:
    clients: pd.DataFrame
    raw_aggregate: np.ndarray
    defended_aggregate: np.ndarray
    accepted_ids: list[str]
    rejected_ids: list[str]
    threshold: float
    method: str
    defense_enabled: bool
    honest_count: int
    sybil_count: int


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denominator)


def generate_client_updates(
    honest_count: int,
    sybil_count: int,
    attack_strength: float,
    seed: int,
) -> pd.DataFrame:
    """Generate toy two-dimensional updates with reproducible client variation."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    # Honest updates point in broadly useful, but not identical, directions.
    # The angular spread prevents the demo from treating all honest clients as a
    # single identical group merely because they share a learning objective.
    angles = np.linspace(-48.0, 48.0, honest_count)
    angles += rng.normal(0.0, 2.0, honest_count)
    magnitudes = rng.normal(1.0, 0.07, honest_count)

    for index, (angle_deg, magnitude) in enumerate(zip(angles, magnitudes), start=1):
        angle = math.radians(float(angle_deg))
        update = np.array([math.cos(angle), math.sin(angle)]) * max(0.2, float(magnitude))
        update += rng.normal(0.0, 0.015, size=2)
        rows.append(
            {
                "client_id": f"Client {index}",
                "role": "Honest",
                "update_x": float(update[0]),
                "update_y": float(update[1]),
            }
        )

    # Sybil identities are controlled by one attacker. They submit near-parallel
    # malicious updates, which makes their directional similarity visible.
    attack_direction = np.array([0.24, 1.0], dtype=float)
    attack_direction /= np.linalg.norm(attack_direction)
    for index in range(1, sybil_count + 1):
        magnitude = attack_strength * float(rng.normal(1.0, 0.025))
        update = attack_direction * magnitude + rng.normal(0.0, 0.006, size=2)
        rows.append(
            {
                "client_id": f"Sybil {index}",
                "role": "Sybil (attacker-controlled)",
                "update_x": float(update[0]),
                "update_y": float(update[1]),
            }
        )

    return pd.DataFrame(rows)


def detect_similar_clients(clients: pd.DataFrame, threshold: float) -> tuple[dict[str, float], set[str]]:
    """Hard-threshold similarity detector used for this visual teaching demo."""
    ids = clients["client_id"].tolist()
    vectors = clients[["update_x", "update_y"]].to_numpy(dtype=float)
    max_similarity: dict[str, float] = {client_id: -1.0 for client_id in ids}
    suspicious: set[str] = set()

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            similarity = cosine_similarity(vectors[i], vectors[j])
            max_similarity[ids[i]] = max(max_similarity[ids[i]], similarity)
            max_similarity[ids[j]] = max(max_similarity[ids[j]], similarity)
            if similarity >= threshold:
                suspicious.add(ids[i])
                suspicious.add(ids[j])

    # A single participant has no peer to compare with.
    for client_id in max_similarity:
        if max_similarity[client_id] < 0:
            max_similarity[client_id] = 0.0

    return max_similarity, suspicious


def aggregate_updates(vectors: np.ndarray, method: str, trim_percent: int = 20) -> np.ndarray:
    """Aggregate 2D updates using equal-weight FedAvg or coordinate-wise robust rules."""
    if len(vectors) == 0:
        return np.zeros(2, dtype=float)

    if method == "FedAvg (moyenne pondérée)":
        # All clients use the same sample weight in this educational example.
        return np.mean(vectors, axis=0)

    if method == "Median (médiane)":
        return np.median(vectors, axis=0)

    if method == "Trimmed Mean (moyenne tronquée)":
        ordered = np.sort(vectors, axis=0)
        trim_count = int(math.floor(len(vectors) * trim_percent / 100.0))
        if trim_count == 0 or 2 * trim_count >= len(vectors):
            return np.mean(vectors, axis=0)
        return np.mean(ordered[trim_count : len(vectors) - trim_count], axis=0)

    raise ValueError(f"Unknown aggregation method: {method}")


def run_simulation(
    honest_count: int,
    sybil_count: int,
    attack_strength: float,
    threshold: float,
    method: str,
    trim_percent: int,
    defense_enabled: bool,
    seed: int,
) -> SimulationResult:
    clients = generate_client_updates(honest_count, sybil_count, attack_strength, seed)
    similarities, suspicious = detect_similar_clients(clients, threshold)
    clients["max_similarity"] = clients["client_id"].map(similarities)
    clients["detected_as_suspicious"] = clients["client_id"].isin(suspicious)

    raw_vectors = clients[["update_x", "update_y"]].to_numpy(dtype=float)
    raw_aggregate = aggregate_updates(raw_vectors, method, trim_percent)

    if defense_enabled:
        accepted = clients.loc[~clients["detected_as_suspicious"]]
        rejected = clients.loc[clients["detected_as_suspicious"]]
    else:
        accepted = clients
        rejected = clients.iloc[0:0]

    accepted_vectors = accepted[["update_x", "update_y"]].to_numpy(dtype=float)
    defended_aggregate = aggregate_updates(accepted_vectors, method, trim_percent)

    clients["server_decision"] = np.where(
        clients["client_id"].isin(rejected["client_id"]),
        "REJETÉE",
        "ACCEPTÉE",
    )

    return SimulationResult(
        clients=clients,
        raw_aggregate=raw_aggregate,
        defended_aggregate=defended_aggregate,
        accepted_ids=accepted["client_id"].tolist(),
        rejected_ids=rejected["client_id"].tolist(),
        threshold=threshold,
        method=method,
        defense_enabled=defense_enabled,
        honest_count=honest_count,
        sybil_count=sybil_count,
    )


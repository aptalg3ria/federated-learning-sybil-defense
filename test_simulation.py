"""Quick logic checks for the educational simulation core."""

from simulation import run_simulation


def test_default_attack_is_detected_and_filtered():
    result = run_simulation(
        honest_count=6,
        sybil_count=3,
        attack_strength=2.8,
        threshold=0.995,
        method="FedAvg (moyenne pondérée)",
        trim_percent=20,
        defense_enabled=True,
        seed=42,
    )
    assert len(result.rejected_ids) == 3
    assert all(client_id.startswith("Sybil") for client_id in result.rejected_ids)
    assert len(result.accepted_ids) == 6
    assert result.defended_aggregate[1] < result.raw_aggregate[1]


def test_disabling_filter_accepts_every_update():
    result = run_simulation(
        honest_count=6,
        sybil_count=3,
        attack_strength=2.8,
        threshold=0.995,
        method="FedAvg (moyenne pondérée)",
        trim_percent=20,
        defense_enabled=False,
        seed=42,
    )
    assert len(result.rejected_ids) == 0
    assert len(result.accepted_ids) == 9
    assert (result.raw_aggregate == result.defended_aggregate).all()

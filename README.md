# Federated Learning & Sybil Defense — Interactive Maquette

A small Python + Streamlit application for demonstrating one federated-learning round and a Sybil-style coordinated-update attack.

## What the maquette demonstrates

1. The server distributes a global model (represented by a toy two-parameter model).
2. Honest clients and several attacker-controlled Sybil identities generate local updates.
3. A similarity detector compares update directions using cosine similarity.
4. When the Sybil filter is enabled, suspicious contributions are rejected before aggregation.
5. The dashboard compares the global update produced with all submissions against the update produced after filtering.

## Run on Windows (PowerShell)

Open PowerShell in this folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

The application should open in your browser. If it does not, visit:

```text
http://localhost:8501
```

To stop it, press `Ctrl+C` in PowerShell.

If PowerShell blocks environment activation, run the app without activating the environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Suggested live demonstration

1. Keep the defaults: 6 honest clients, 3 Sybil identities, attack strength 2.8, and FedAvg.
2. Click **Lancer la ronde**. Point out that Sybil updates are highly similar and are rejected.
3. Uncheck **Activer le filtre Sybil**, then click **Lancer la ronde** again. The malicious contributions are now accepted and can shift the aggregate.
4. Re-enable the filter and change the aggregation method to Median or Trimmed Mean.

## Important scientific note

This is an educational simulation, not a real federated-learning system. Updates are two-dimensional toy vectors rather than neural-network weights. The detector is a one-round, hard-threshold similarity filter inspired by FoolsGold. The original FoolsGold approach uses similarity between accumulated client gradient histories to adjust contribution weights; it does not simply reject every client whose one-round cosine similarity crosses a fixed threshold. The interface explains this distinction.

The demo intentionally makes Sybil identities submit near-parallel updates so that the defense can be observed clearly. Real systems need more careful calibration because honest clients can also have similar updates, and adaptive attackers may try to evade similarity-based detection.

## Project files

- `app.py` — Streamlit user interface and charts.
- `simulation.py` — simulation logic: client updates, similarity detection, and aggregation.
- `test_simulation.py` — small checks for the default attack and the disabled-filter case.

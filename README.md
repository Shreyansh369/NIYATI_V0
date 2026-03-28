# NIYATI V0
### Physics-Informed Neural Networks for Railway Infrastructure Intelligence

---

## Overview

NIYATI is a predictive structural health monitoring platform for Indian Railways, bridges, and metro systems. Instead of pattern-matching on raw data, NIYATI embeds the governing physics equations directly into the neural network loss function — so the model understands *why* a structure behaves the way it does, not just *that* it deviates from normal.

**V0** is the validation prototype, built on the CWRU bearing dataset benchmark.

---

## Governing Physics

### Bearing Fault Detection — Damped Harmonic Oscillator

```
m·ẍ(t) + c·ẋ(t) + k·x(t) = F_fault(t)

Loss: L = L_data + λ · L_physics
      L_physics = mean( [m·ẍ + c·ẋ + k·x]² )
```

The PINN simultaneously:
1. Fits the measured vibration signal `x(t)`
2. Identifies physical parameters `(m, c, k)` — inverse problem
3. Computes ODE residual `R(t)` — the anomaly indicator

**Fault characteristic frequencies (CWRU 6205-2RS bearing):**
- BPFO = (n/2)·fr·(1 - d/D)  — outer race fault
- BPFI = (n/2)·fr·(1 + d/D)  — inner race fault  
- BSF  = (D/2d)·fr·(1-(d/D)²) — ball spin fault
- FTF  = (fr/2)·(1 - d/D)    — cage fault

### Bridge SHM — Euler-Bernoulli Beam

```
EI·∂⁴w/∂x⁴ + ρA·∂²w/∂t² = q(x,t)
```

Inverse problem: given sparse `w(x,t)` sensor measurements → recover `EI(x)` → locate damage where stiffness drops.

---

## Architecture

```
SENSOR DATA → FFT FEATURES → SHALLOW PINN → PHYSICS RESIDUAL → FAULT CLASS + RUL
              (12-dim)        (ODE constraint)  (anomaly score)
```

**Two-stage pipeline:**
1. FFT extracts fault-frequency band energy, kurtosis, RMS, spectral entropy
2. PINN physics residual augments feature vector — adds interpretable anomaly score
3. Random Forest classifier on combined features

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train model (run once, ~2 min)
cd core && python train.py

# Launch Streamlit app
cd .. && streamlit run app.py

# Open Jupyter notebook
jupyter notebook notebooks/NIYATI_V0_Technical_Walkthrough.ipynb
```

---

## Results (V0 Validation)

| Metric | Value |
|---|---|
| Dataset | CWRU-equivalent synthetic (600 samples) |
| Classes | Healthy, Inner Race, Outer Race, Ball |
| Test Accuracy | **100%** |
| Features | 12 FFT + 1 PINN residual = 13-dim |
| Backend | autograd + scipy (pure numpy, no PyTorch) |

---

## Roadmap

| Phase | Dates | Milestone |
|---|---|---|
| **Phase 1 (current)** | Mar–Apr 2026 | CWRU validation, PINN baseline |
| Phase 2 | Apr–May 2026 | Real railway dataset integration |
| Phase 3 | May–Jun 2026 | Edge deployment on locomotive DAQ |
| Phase 4 | Jun–Aug 2026 | Bridge SHM field trial |

---

## Project Structure

```
NIYATI_V0/
├── app.py                    # Streamlit interface (5 tabs)
├── requirements.txt
├── core/
│   ├── data_generator.py     # Physics-accurate signal synthesis
│   ├── pinn_model.py         # PINN, FFT features, RUL, beam simulation
│   └── train.py              # Training pipeline
├── models/
│   └── niyati_v0_classifier.pkl
└── notebooks/
    └── NIYATI_V0_Technical_Walkthrough.ipynb
```

---

## Legal

Private research prototype. Not for distribution.  
Gati Shakti Vishwavidyalaya · B.Tech Railway Engineering · 2023–2027

# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, institutional-grade fixed-income pricing, risk analytics, and primary-issuance demand-elasticity engine engineered for **Yubi & Yubi Wealth**.

## Architectural Execution Flow

```
  Term Sheet + Market Snapshot (JSON / API / CLI)
                       │
                       ▼
        [1] Pydantic v2 Schema & Arbitrage Guardrails
                       │
                       ▼
        [2] Calendar & Schedule Engine (calendar.py, daycount.py, schedule.py)
            • Holiday rolling (IN_MUMBAI fixed + extra_holidays, algorithmic US_NYSE & TARGET) & EOM preservation
            • Day counts: ACT/ACT (ICMA & ISDA), ACT/365F, ACT/360, 30/360 US, 30E/360
            • Unadjusted accrual periods vs. rolled payment dates, Stubs, Step-Up, Amortizing, Zero-Coupon, Ex-Div
                       │
            ┌──────────┴──────────┐
            ▼                     ▼
  [3a] 34-Digit Decimal Core    [3b] Vectorized NumPy Fast Path (batch.py)
       (pricer.py, curve.py)         • Padded (N, M) SIMD cash-flow tensors
       • Log-price safeguarded       • Parity verified < 1e-10 vs Decimal
         Newton-Raphson YTM
       • Z-spread, Duration, DV01
            │                     │
            └──────────┬──────────┘
                       ▼
        [4] Demand Elasticity & Issuance Clearing (elasticity.py)
            • Isoelastic & Logistic demand curves, Ed, Ey, Market Clearing Q(P*)=S
                       │
                       ▼
        [5] Outputs: CLI Report + output/dashboard.html + Starlette Workbench UI
```

## One-Command Execution (`python run.py` Completes End-to-End Within ~25 Seconds)

```bash
# Cross-platform (Windows PowerShell, macOS, Linux)
python run.py

# Or via Docker (strictly pinned production container)
docker build -t yubi-bond-engine:1.0.0 .
docker run --rm yubi-bond-engine:1.0.0

# Or via Make (Linux/macOS)
make run
```

This single command:
1. Prices the multi-instrument sample fixed-income portfolio (`data/sample_bonds.json`) against the sovereign zero curve (`data/market_curves.json`).
2. Solves primary-issuance market-clearing price/yield and demand elasticity (`Ed`, `Ey`).
3. Executes runtime invariant checks (clean-dirty parity, round-trip `Price <-> YTM`, monotonicity, convexity, principal conservation).
4. Benchmarks 25,000 bond valuations across Decimal vs. vectorized NumPy paths with parity verification.
5. Generates a self-contained interactive visual report at `output/dashboard.html`.

## Interactive Workbench & REST API

```bash
python run.py ui --port 8000
```
Open `http://127.0.0.1:8000` for the live Bond Pricing Workbench (`POST /api/price`, `POST /api/schedule`, `POST /api/elasticity`, `GET /health`).

## Automated Test & Pre-Submission Verification

```bash
# Run full unit, edge-case, adversarial & invariant test suite (33 tests, ~17s)
python -m pytest

# Verify repo structure, pinned dependencies, SUBMISSION.md <= 800 words, and tests
python scripts/verify_submission.py
```

> **Holiday Calendar Note:** `US_NYSE` and `TARGET` compute movable exchange holidays algorithmically (Easter/Good Friday, Thanksgiving, Memorial/Labor Day, observed weekends). `IN_MUMBAI` includes fixed Indian national holidays (`Jan 26`, `May 1`, `Aug 15`, `Oct 2`, `Dec 25`); year-specific lunar/exchange holidays (Diwali, Eid, Holi) are injected dynamically via `MarketSnapshot.extra_holidays` rather than hardcoded as a partial official calendar.

## Repository Structure

```
yubi-challenge-1/
├── README.md                    # Architectural overview & one-command execution
├── SUBMISSION.md                # Technical write-up (<= 800 words)
├── Dockerfile                   # Reproducible Python 3.13.14 production container
├── pyproject.toml               # Pinned project configuration
├── requirements.lock            # Strictly pinned == dependency lockfile
├── Makefile                     # make run / test / bench / ui / verify
├── run.py                       # Cross-platform single-command entry point
├── data/                        # Sample Indian & global bond term sheets + yield curve
├── scripts/verify_submission.py # Automated compliance & word-count audit
├── src/yubi_bond_engine/        # Modular pricing, schedule, elasticity, batch & UI codebase
└── tests/                       # Unit, edge-case, adversarial & invariant test suite
```

"""Developer 5 - scenario-based manganese ore supply / demand / shortfall forecasting.

Aggregation rule (from the project spec): we forecast ONLY at the level the data exists -
All-India and MOIL company level. Mine-level history is a single IBM data point (2023-24
ROM at Balaghat mine), so no mine-level time-series forecast is produced.

Definitions (tonnes of manganese ORE, gross weight, not contained Mn):
  apparent_consumption = domestic_production + imports - exports
  domestic_gap         = max(0, demand - domestic_supply)          (import dependence)
  shortfall            = max(0, demand - domestic_supply - import_capacity)

Model: log-linear trend fitted to the short official series, with parameter uncertainty
from a residual bootstrap (n is tiny - 4 to 6 points - so intervals are deliberately wide).
Scenario multipliers are explicit assumptions, never mixed with observations.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from ..shared.config import REFERENCE

MODEL_VERSION = "d5-loglinear-bootstrap-v1"
PANEL = REFERENCE / "production_panel.csv"


def fy_start(fy: str) -> int:
    return int(fy.split("-")[0])


def fy_label(y: int) -> str:
    return f"{y}-{str(y + 1)[-2:]}"


def load_panel() -> pd.DataFrame:
    df = pd.read_csv(PANEL)
    df["year"] = df["fiscal_year"].map(fy_start)
    return df


def national_series(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    nat = df[(df.entity == "All_India")]
    piv = nat.pivot_table(index="year", columns="metric", values="value_tonnes", aggfunc="first")
    stat = nat.pivot_table(index="year", columns="metric", values="status", aggfunc="first")
    out = pd.DataFrame(index=piv.index)
    out["production"] = piv.get("production_ore")
    out["imports"] = piv.get("imports_ore")
    out["exports"] = piv.get("exports_ore")
    computed = out["production"] + out["imports"] - out["exports"]
    out["demand"] = computed.where(computed.notna(), piv.get("consumption_ore"))
    out["demand_basis"] = np.where(computed.notna(), "computed_apparent_consumption(IBM)",
                                   np.where(piv.get("consumption_ore").notna(), "industry_estimate", None))
    out["production_status"] = stat.get("production_ore")
    return out, stat


@dataclass
class Scenario:
    scenario_id: str
    label: str
    description: str
    supply_growth_adj: float = 0.0      # added to fitted annual log-growth of domestic production
    demand_growth_adj: float = 0.0
    import_capacity_growth: float = 0.04   # annual growth of import capacity from last observed imports
    shock_year: int | None = None        # fiscal start year of a one-off supply shock
    shock_pct: float = 0.0               # e.g. -0.15 = 15% loss in shock year
    recovery_years: int = 2
    assumptions: list[str] = field(default_factory=list)


DEFAULT_SCENARIOS = {
    s.scenario_id: s for s in [
        Scenario("baseline", "Baseline", "Historical trends continue",
                 assumptions=["Domestic production and demand follow fitted log-linear trend",
                              "Import capacity grows 4%/yr from the highest official imports (6.50 Mt in 2021-22, IBM IMYB 2023)"]),
        Scenario("optimistic", "Optimistic", "Faster domestic ramp-up (e.g. MOIL capacity expansion, new shafts)",
                 supply_growth_adj=+0.03, import_capacity_growth=0.05,
                 assumptions=["+3 pp/yr domestic supply growth vs trend",
                              "MOIL guidance of 3.5 Mt by 2029-30 treated as plausible upside"]),
        Scenario("pessimistic", "Pessimistic", "Clearance delays, processing constraints, faster steel demand",
                 supply_growth_adj=-0.03, demand_growth_adj=+0.01, import_capacity_growth=0.02,
                 assumptions=["-3 pp/yr domestic supply growth vs trend", "+1 pp/yr demand growth",
                              "Import capacity grows only 2%/yr (freight/port constraints)"]),
        Scenario("disruption_flooding", "Disruption", "Monsoon flooding / mine inrush halts underground hoisting",
                 shock_year=2027, shock_pct=-0.15, recovery_years=2,
                 assumptions=["15% one-year loss of domestic supply in 2027-28", "Linear recovery over 2 years"]),
    ]
}


def _fit_loglinear(years: np.ndarray, values: np.ndarray, n_boot: int, rng) -> tuple[float, float, np.ndarray]:
    """Return (intercept, slope, bootstrap slopes/intercepts array [n_boot, 2])."""
    x = years - years.min()
    y = np.log(values)
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    boots = np.empty((n_boot, 2))
    for i in range(n_boot):
        yb = A @ coef + rng.choice(resid, size=len(resid), replace=True)
        boots[i], *_ = np.linalg.lstsq(A, yb, rcond=None)
    return coef[0], coef[1], boots


def run_forecast(scenario_ids: list[str] | None = None, horizon_end: int = 2030,
                 custom: dict | None = None, n_boot: int = 2000, seed: int = 7) -> dict:
    df = load_panel()
    nat, _ = national_series(df)
    rng = np.random.default_rng(seed)

    sup = nat["production"].dropna()
    dem = nat["demand"].dropna()
    y0 = int(sup.index.min())
    _, _, sup_boot = _fit_loglinear(sup.index.values.astype(float), sup.values, n_boot, rng)
    _, _, dem_boot = _fit_loglinear(dem.index.values.astype(float), dem.values, n_boot, rng)
    d0 = int(dem.index.min())
    # Import capacity is anchored on the highest official annual imports (demonstrated port/logistics
    # capacity), not the latest year: 2022-23 imports fell to 4.64 Mt because demand fell, not capacity.
    imps = nat["imports"].dropna()
    last_imports_year = int(imps.idxmax())
    last_imports = float(imps.max())

    scenarios = dict(DEFAULT_SCENARIOS)
    if custom:
        s = Scenario(**custom)
        scenarios[s.scenario_id] = s
    ids = scenario_ids or list(scenarios)
    last_obs = int(max(sup.index.max(), dem.index.max()))
    years = np.arange(last_obs + 1, horizon_end + 1)

    results, summaries = [], []
    for sid in ids:
        sc = scenarios[sid]
        # Monte Carlo over bootstrap parameter draws
        sup_draw = np.exp(sup_boot[:, [0]] + (sup_boot[:, [1]] + sc.supply_growth_adj) * (years - y0))
        # anchor supply growth adjustments at the last observed year so scenarios diverge from today
        anchor = np.exp(sup_boot[:, [0]] + sup_boot[:, [1]] * (last_obs - y0))
        anchor_adj = np.exp(sup_boot[:, [0]] + (sup_boot[:, [1]] + sc.supply_growth_adj) * (last_obs - y0))
        sup_draw *= anchor / anchor_adj
        dem_draw = np.exp(dem_boot[:, [0]] + (dem_boot[:, [1]] + sc.demand_growth_adj) * (years - d0))
        danchor = np.exp(dem_boot[:, [0]] + dem_boot[:, [1]] * (last_obs - d0))
        danchor_adj = np.exp(dem_boot[:, [0]] + (dem_boot[:, [1]] + sc.demand_growth_adj) * (last_obs - d0))
        dem_draw *= danchor / danchor_adj
        if sc.shock_year:
            mult = np.ones_like(years, dtype=float)
            for j, y in enumerate(years):
                k = y - sc.shock_year
                if k == 0:
                    mult[j] = 1 + sc.shock_pct
                elif 0 < k <= sc.recovery_years:
                    mult[j] = 1 + sc.shock_pct * (1 - k / (sc.recovery_years + 1))
            sup_draw = sup_draw * mult
        imp_cap = last_imports * (1 + sc.import_capacity_growth) ** (years - last_imports_year)
        gap = np.maximum(0, dem_draw - sup_draw)
        short = np.maximum(0, dem_draw - sup_draw - imp_cap)

        def q(a):
            return np.percentile(a, [10, 50, 90], axis=0)

        sq, dq, gq, shq = q(sup_draw), q(dem_draw), q(gap), q(short)
        p_short = (short > 0).mean(axis=0)
        for j, y in enumerate(years):
            fid = hashlib.sha1(f"{sid}-{y}-{MODEL_VERSION}".encode()).hexdigest()[:10]
            results.append({
                "forecast_id": f"FCST_{sid.upper()}_{fid}", "scenario_id": sid, "geography": "India",
                "commodity_basis": "manganese_ore_gross_tonnes", "period": fy_label(int(y)), "horizon": int(y - last_obs),
                "supply_value": float(sq[1, j]), "supply_p10": float(sq[0, j]), "supply_p90": float(sq[2, j]),
                "demand_value": float(dq[1, j]), "demand_p10": float(dq[0, j]), "demand_p90": float(dq[2, j]),
                "import_capacity": float(imp_cap[j]),
                "domestic_gap_value": float(gq[1, j]),
                "shortfall_value": float(shq[1, j]), "interval_lower": float(shq[0, j]), "interval_upper": float(shq[2, j]),
                "prob_shortfall": float(p_short[j]),
                "shortfall_pct_of_demand": float(shq[1, j] / dq[1, j] * 100),
                "unit": "tonnes", "value_type": "forecast", "model_version": MODEL_VERSION,
                "assumptions": sc.assumptions,
            })
        summaries.append({"scenario_id": sid, "label": sc.label, "description": sc.description,
                          "assumptions": sc.assumptions, **{k: v for k, v in asdict(sc).items() if k not in ("assumptions",)}})

    hist = []
    for y, r in nat.iterrows():
        hist.append({"period": fy_label(int(y)), "production": _nn(r.production), "imports": _nn(r.imports),
                     "exports": _nn(r.exports), "demand": _nn(r.demand), "demand_basis": r.demand_basis,
                     "production_status": r.production_status, "value_type": "observed"})
    moil = df[df.entity == "MOIL_Limited"][["fiscal_year", "metric", "value_tonnes", "status", "source"]]
    return {
        "model_version": MODEL_VERSION, "geography": "India", "unit": "tonnes of manganese ore (gross)",
        "fit": {"supply_points": int(len(sup)), "demand_points": int(len(dem)),
                "supply_growth_median": float(np.median(sup_boot[:, 1])),
                "demand_growth_median": float(np.median(dem_boot[:, 1])),
                "warning": "Very short series (<=6 points incl. industry estimates); treat as scenario exploration, not prediction."},
        "history": hist, "moil_company_series": moil.to_dict("records"),
        "scenarios": summaries, "forecasts": results,
    }


def _nn(v):
    return None if pd.isna(v) else float(v)


if __name__ == "__main__":
    out = run_forecast()
    print(json.dumps(out["fit"], indent=2))
    f = pd.DataFrame(out["forecasts"])
    print(f[["scenario_id", "period", "supply_value", "demand_value", "import_capacity",
             "shortfall_value", "prob_shortfall"]].round(0).to_string(index=False))

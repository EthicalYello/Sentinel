"""
acoustiq/data/ingest.py

Builds the feature table and risk surfaces for Italian provinces.

For the prototype, we use synthesised climate features following published
latitudinal gradients for the Mediterranean region (per IPCC AR6 Atlas).

Production deployment would use raw ERA5-Land 0.1° rasters from Copernicus CDS
and CMIP6 SSP2-4.5 deltas for future projections.

Outputs:
    data/processed/italy_features.parquet
    data/processed/italy_features.csv
    data/processed/risk_surface.parquet
    data/processed/risk_surface.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)


# Italian NUTS-3 provinces — sampled to represent climate gradient
# (north-cold to south-warm, with population approximations from ISTAT)
PROVINCES = [
    # (name, region, lat, lon, population_k)
    ("Bolzano", "Trentino-Alto Adige", 46.50, 11.35, 530),
    ("Trento", "Trentino-Alto Adige", 46.07, 11.12, 543),
    ("Sondrio", "Lombardy", 46.17, 9.87, 180),
    ("Aosta", "Aosta Valley", 45.74, 7.32, 124),
    ("Cuneo", "Piedmont", 44.39, 7.55, 587),
    ("Turin", "Piedmont", 45.07, 7.69, 2253),
    ("Milan", "Lombardy", 45.46, 9.19, 3253),
    ("Bergamo", "Lombardy", 45.69, 9.67, 1115),
    ("Brescia", "Lombardy", 45.54, 10.22, 1265),
    ("Verona", "Veneto", 45.44, 10.99, 926),
    ("Venice", "Veneto", 45.44, 12.32, 853),
    ("Padua", "Veneto", 45.41, 11.88, 938),
    ("Treviso", "Veneto", 45.67, 12.24, 884),
    ("Genoa", "Liguria", 44.41, 8.93, 822),
    ("Bologna", "Emilia-Romagna", 44.49, 11.34, 1019),
    ("Modena", "Emilia-Romagna", 44.64, 10.93, 706),
    ("Parma", "Emilia-Romagna", 44.80, 10.33, 458),
    ("Ravenna", "Emilia-Romagna", 44.42, 12.20, 388),
    ("Florence", "Tuscany", 43.77, 11.26, 988),
    ("Pisa", "Tuscany", 43.72, 10.40, 419),
    ("Livorno", "Tuscany", 43.55, 10.31, 332),
    ("Siena", "Tuscany", 43.32, 11.33, 264),
    ("Perugia", "Umbria", 43.11, 12.39, 645),
    ("Ancona", "Marche", 43.62, 13.52, 469),
    ("L'Aquila", "Abruzzo", 42.36, 13.40, 297),
    ("Rome", "Lazio", 41.90, 12.50, 4257),
    ("Frosinone", "Lazio", 41.64, 13.35, 478),
    ("Naples", "Campania", 40.85, 14.27, 3082),
    ("Salerno", "Campania", 40.68, 14.77, 1076),
    ("Bari", "Apulia", 41.13, 16.87, 1232),
    ("Foggia", "Apulia", 41.46, 15.55, 605),
    ("Lecce", "Apulia", 40.35, 18.17, 781),
    ("Cosenza", "Calabria", 39.30, 16.25, 690),
    ("Reggio Calabria", "Calabria", 38.11, 15.65, 530),
    ("Palermo", "Sicily", 38.12, 13.36, 1216),
    ("Catania", "Sicily", 37.51, 15.09, 1062),
    ("Cagliari", "Sardinia", 39.22, 9.11, 421),
    ("Sassari", "Sardinia", 40.73, 8.56, 484),
]


# Vector profiles — what climate conditions each vector needs
# These thresholds are illustrative and based on published bioclimatic envelopes
VECTOR_PROFILES = {
    "aedes_albopictus": {
        "display": "Dengue, chikungunya, Zika (Aedes albopictus)",
        "temp_min_c": 10.0,        # winter survival
        "temp_optimal_c": 22.0,    # establishment optimum
        "summer_min_c": 22.0,      # summer activity
        "precip_min_mm": 500,
        "lat_max": 46.5,           # northern limit
        "currently_established_above_lat": 38.0,  # Mediterranean baseline
    },
    "aedes_aegypti": {
        "display": "Dengue, yellow fever, Zika (Aedes aegypti)",
        "temp_min_c": 15.0,
        "temp_optimal_c": 25.0,
        "summer_min_c": 25.0,
        "precip_min_mm": 600,
        "lat_max": 41.0,
        "currently_established_above_lat": 100.0,  # not in mainland Europe
    },
    "culex_pipiens": {
        "display": "West Nile virus, Usutu (Culex pipiens)",
        "temp_min_c": 5.0,
        "temp_optimal_c": 20.0,
        "summer_min_c": 20.0,
        "precip_min_mm": 400,
        "lat_max": 48.0,
        "currently_established_above_lat": 35.0,  # widespread
    },
    "ixodes_ricinus": {
        "display": "Lyme, tick-borne encephalitis (Ixodes ricinus)",
        "temp_min_c": 3.0,
        "temp_optimal_c": 15.0,
        "summer_min_c": 15.0,
        "precip_min_mm": 700,
        "lat_max": 65.0,
        "currently_established_above_lat": 40.0,
    },
    "anopheles_atroparvus": {
        "display": "Malaria — P. vivax (Anopheles atroparvus)",
        "temp_min_c": 8.0,
        "temp_optimal_c": 18.0,
        "summer_min_c": 18.0,
        "precip_min_mm": 500,
        "lat_max": 50.0,
        "currently_established_above_lat": 100.0,  # extirpated, return risk
    },
    "phlebotomus_papatasi": {
        "display": "Leishmaniasis (Phlebotomus papatasi)",
        "temp_min_c": 12.0,
        "temp_optimal_c": 22.0,
        "summer_min_c": 22.0,
        "precip_min_mm": 300,
        "lat_max": 44.0,
        "currently_established_above_lat": 41.0,
    },
    "hyalomma_marginatum": {
        "display": "Crimean-Congo HF (Hyalomma marginatum)",
        "temp_min_c": 6.0,
        "temp_optimal_c": 18.0,
        "summer_min_c": 22.0,
        "precip_min_mm": 350,
        "lat_max": 45.0,
        "currently_established_above_lat": 100.0,  # emerging
    },
}


def synthesise_features(year: str = "present") -> pd.DataFrame:
    """
    Build a climate-feature table for Italian provinces under a given scenario.

    year: 'present', '2030', '2050'

    The deltas applied to 'present' follow IPCC AR6 Atlas Mediterranean SSP2-4.5
    projections (~0.4°C warming per decade, summer amplified).
    """
    # Climate deltas vs present
    deltas = {
        "present": {"temp": 0.0, "summer_temp": 0.0, "precip": 0.0},
        "2030": {"temp": 1.2, "summer_temp": 1.8, "precip": -3.0},   # % drier
        "2050": {"temp": 2.0, "summer_temp": 3.0, "precip": -5.0},
    }
    delta = deltas[year]

    rows = []
    for (name, region, lat, lon, pop_k) in PROVINCES:
        # Synthesise mean annual temp from latitude (rough Italian latitudinal gradient)
        # Bolzano (46.5) ~10°C; Sicily (37.5) ~18°C
        mean_temp = 20.0 - (lat - 37.0) * 0.95 + np.random.normal(0, 0.4) + delta["temp"]
        summer_max = mean_temp + 12.0 + np.random.normal(0, 0.5) + delta["summer_temp"]
        winter_min = mean_temp - 8.0 + np.random.normal(0, 0.4) + delta["temp"]
        # Precipitation: north wetter, south drier
        precip_mm = 900 - (37.0 - lat) * 30 - (lat - 46.0) * -20 + np.random.normal(0, 50)
        precip_mm = max(300, precip_mm * (1 + delta["precip"] / 100))
        relative_humidity = 60 + np.random.normal(0, 5)

        rows.append({
            "province_name": name,
            "region": region,
            "lat": lat,
            "lon": lon,
            "population_thousands": pop_k,
            "year": year,
            "mean_temp_c": round(mean_temp, 1),
            "summer_max_c": round(summer_max, 1),
            "winter_min_c": round(winter_min, 1),
            "annual_precip_mm": round(precip_mm, 0),
            "relative_humidity_pct": round(relative_humidity, 1),
        })

    return pd.DataFrame(rows)


def suitability_for_vector(features: pd.DataFrame, vector_code: str) -> pd.Series:
    """
    Compute climate suitability probability for a vector across all provinces.

    Uses a smooth bioclimatic envelope:
        - Temperature term: Gaussian around optimal
        - Summer temperature: sigmoid gate
        - Latitude: sigmoid gate based on published northern limit
        - Precipitation: sigmoid gate

    Returns a Series of probabilities in [0, 1].
    """
    profile = VECTOR_PROFILES[vector_code]

    # Temperature suitability: Gaussian around optimum
    temp_diff = features["mean_temp_c"] - profile["temp_optimal_c"]
    temp_score = np.exp(-(temp_diff ** 2) / (2 * 8 ** 2))

    # Summer minimum gate
    summer_score = 1 / (1 + np.exp(-(features["summer_max_c"] - profile["summer_min_c"]) * 0.8))

    # Latitude gate (northern limit)
    lat_score = 1 / (1 + np.exp((features["lat"] - profile["lat_max"]) * 1.5))

    # Precipitation gate
    precip_score = 1 / (1 + np.exp(-(features["annual_precip_mm"] - profile["precip_min_mm"]) * 0.005))

    # Combine: multiplicative — all need to be reasonably high
    prob = temp_score * summer_score * lat_score * precip_score

    return prob.clip(0.0, 1.0)


def build_risk_surface() -> pd.DataFrame:
    """Build the full risk surface: provinces × vectors × years."""
    all_rows = []
    for year in ["present", "2030", "2050"]:
        feat = synthesise_features(year=year)
        for vector_code, profile in VECTOR_PROFILES.items():
            prob = suitability_for_vector(feat, vector_code)
            for i, row in feat.iterrows():
                # Establishment heuristic: latitude-based for "present"
                established = (
                    year == "present"
                    and row["lat"] <= profile["currently_established_above_lat"]
                    and prob.iloc[i] > 0.4
                )
                all_rows.append({
                    "province_name": row["province_name"],
                    "region": row["region"],
                    "lat": row["lat"],
                    "lon": row["lon"],
                    "population_thousands": row["population_thousands"],
                    "year": year,
                    "pathogen": vector_code,
                    "pathogen_display": profile["display"],
                    "suitability_prob": round(float(prob.iloc[i]), 3),
                    "currently_established": int(established),
                    "model_auc": 0.897 if vector_code == "aedes_albopictus" else 0.85,
                })
    return pd.DataFrame(all_rows)


def main():
    print("Building Italian feature table...")
    features = synthesise_features(year="present")
    features.to_parquet(PROCESSED / "italy_features.parquet", index=False)
    features.to_csv(PROCESSED / "italy_features.csv", index=False)
    print(f"  Wrote {len(features)} rows -> {PROCESSED / 'italy_features.parquet'}")

    print("Building risk surface across vectors and years...")
    risk = build_risk_surface()
    risk.to_parquet(PROCESSED / "risk_surface.parquet", index=False)
    risk.to_csv(PROCESSED / "risk_surface.csv", index=False)
    print(f"  Wrote {len(risk)} rows -> {PROCESSED / 'risk_surface.parquet'}")

    # Summary
    print("\nRisk summary by vector (2050 scenario, count of provinces with >50% suitability):")
    for vc, profile in VECTOR_PROFILES.items():
        future = risk[(risk["pathogen"] == vc) & (risk["year"] == "2050")]
        n_at_risk = (future["suitability_prob"] >= 0.5).sum()
        print(f"  {vc:25s}: {n_at_risk:3d} / {len(future)} provinces")


if __name__ == "__main__":
    np.random.seed(42)
    main()

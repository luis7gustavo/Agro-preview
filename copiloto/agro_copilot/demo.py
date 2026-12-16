from uuid import UUID

ID = UUID("11111111-1111-4111-8111-111111111111")
YEAR = 2025
CASES = ("aligned", "missing-price", "mismatch", "api-error")


def snapshot(case="aligned"):
    record = {
        "crop": "soja",
        "eligible": True,
        "yield": {
            "p50": 3800,
            "target_year": YEAR,
            "type": "predicted",
            "source": "Demo sintética",
        },
        "cost": {
            "total_brl_ha": 4000,
            "reference_periods": ["2025-03"],
            "type": "estimated",
            "source": "Demo sintética",
            "source_locations": ["Exemplo"],
        },
        "price": {
            "p50": 1.5,
            "unit": "BRL/kg",
            "reference_period": "2025-01/2025-12",
            "type": "observed",
            "source": "Demo sintética",
            "coverage_level": "municipality",
        },
    }
    if case == "missing-price":
        del record["price"]
    if case == "mismatch":
        record["cost"]["reference_periods"] = ["2026-03"]
    return {
        "analysis_id": str(ID),
        "production_system": "rainfed",
        "location": {"codigo_ibge": "5107925", "municipio": "Sorriso", "uf": "MT"},
        "recommendations": [record],
    }

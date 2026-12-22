"""Ejemplo rapido de uso de uma-predictor (100% offline)."""
from __future__ import annotations

from uma_predictor import ForecasterResult, UMAPredictor, predict_uma


def main() -> None:
    print("1) Nowcast rapido UMA 2027 (offline + impacto en nomina)")
    pred = predict_uma(2027, include_impact=True)
    for key in ("conservador", "base", "estresado"):
        sc = pred.scenarios[key]
        print(f"   - {sc.label:<18} INPC +{sc.yoy_pct:.2f}% -> ${sc.uma_daily:.2f} / dia (${sc.uma_annual:,.2f} / ano)")

    print("\n2) Nowcast UMA 2027 con ancla de consenso Banxico (3.80%)")
    anchored = predict_uma(2027, consensus_yoy_pct=3.80)
    print(f"   - Base anclada: ${anchored.scenarios['base'].uma_daily:.2f} (peso consenso={anchored.consensus_weight:.2f})")

    print("\n3) Proyeccion multi-ano 2027-2029")
    predictor = UMAPredictor()
    for p in predictor.predict_horizon(2027, years=3):
        b = p.scenarios["base"]
        lo = p.scenarios["conservador"]
        hi = p.scenarios["estresado"]
        print(f"   - {p.target_year} ({p.mode:<8}): P10=${lo.uma_daily:.2f} | Base=${b.uma_daily:.2f} | P90=${hi.uma_daily:.2f}")

    print("\n4) Conectar un modelo plug-in personalizado")

    class CustomConservativeModel:
        name = "custom_flat_032"

        def fit(self, dataset) -> None:
            pass

        def forecast(self, target_months, dataset) -> ForecasterResult:
            return ForecasterResult(
                model_name=self.name,
                monthly_log_returns={ym: 0.0032 for ym in target_months},
                residual_std=0.0020,
            )

    predictor.register_forecaster(CustomConservativeModel(), weight=0.25)
    with_plugin = predictor.predict_year(2027)
    print(f"   - Base con plug-in: ${with_plugin.scenarios['base'].uma_daily:.2f}")
    print(f"   - Modelos activos: {list(with_plugin.model_breakdown.keys())}")


if __name__ == "__main__":
    main()

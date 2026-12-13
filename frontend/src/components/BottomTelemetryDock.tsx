import React from "react";
import {
  ORGAN_LABELS,
  type ActionName,
  type OrganName,
  type OrganState,
  type PatientVitals,
} from "../types/icu";

interface BottomTelemetryDockProps {
  organStates: OrganState[];
  vitals: PatientVitals;
  selectedOrgan: OrganName | null;
  onSelectOrgan: (organ: OrganName) => void;
}

const ACTION_COLUMNS: { key: ActionName; label: string }[] = [
  { key: "lung_protective_vent", label: "LPV Vent" },
  { key: "sepsis_resus_norepi_abx", label: "Norepi+Abx" },
  { key: "active_targeted_cooling", label: "Cooling" },
  { key: "gated_bedside_crrt", label: "Gated CRRT" },
  { key: "intermittent_hd_disconnect", label: "iHD" },
];

function formatDrivingInputs(organ: OrganName, vitals: PatientVitals): string {
  switch (organ) {
    case "pulmonary":
      return `PF ${vitals.pao2_fio2_ratio.toFixed(0)} | PEEP ${vitals.ventilator_peep.toFixed(0)}`;
    case "renal":
      return `Cr ${vitals.serum_creatinine.toFixed(1)} | UO ${vitals.urine_output_ml_hr.toFixed(0)}`;
    case "hepatic":
      return `Bili ${vitals.total_bilirubin.toFixed(1)} | AST ${vitals.ast_level.toFixed(0)}`;
    case "cardio":
      return `MAP ${vitals.mean_arterial_pressure.toFixed(0)} | Lac ${vitals.serum_lactate.toFixed(1)}`;
    case "neuro":
      return `GCS ${vitals.gcs_score.toFixed(0)} | Na ${vitals.serum_sodium.toFixed(0)} | Temp ${vitals.core_temp_f.toFixed(1)}°F`;
  }
}

export const BottomTelemetryDock: React.FC<BottomTelemetryDockProps> = ({
  organStates,
  vitals,
  selectedOrgan,
  onSelectOrgan,
}) => {
  return (
    <section className="flex flex-col gap-1.5">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800/80 bg-[#081020]/70 px-3 py-1.5 font-mono text-[10px] text-slate-300">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5">
          <span className="font-bold uppercase tracking-wider text-cyan-300">
            Matrix Key:
          </span>
          <span>Norepi+Abx = Hour-1 Resuscitation/Vasopressor</span>
          <span>• LPV Vent = Lung-Protective Ventilation</span>
          <span>• Cooling = Targeted Temp Control</span>
          <span>• Gated CRRT = Phase-2 Continuous RRT</span>
          <span>• iHD = Intermittent HD Disconnect</span>
        </div>
        <span className="font-semibold text-emerald-300">
          4h SOFA Recovery Index: -1.0 harm to +1.0 recovery
        </span>
      </div>

      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-5">
        {organStates.map((org) => {
          const riskPct = Math.round(org.failure_risk * 100);
          const isSelected = selectedOrgan === org.name;
          const barColor =
            org.failure_risk > 0.7
              ? "bg-rose-500"
              : org.failure_risk >= 0.4
              ? "bg-amber-400"
              : "bg-emerald-400";
          const badgeClass =
            org.failure_risk > 0.7
              ? "text-rose-300 bg-rose-500/15 border-rose-500/40"
              : org.failure_risk >= 0.4
              ? "text-amber-300 bg-amber-500/15 border-amber-500/40"
              : "text-emerald-300 bg-emerald-500/15 border-emerald-500/40";

          return (
            <button
              key={org.name}
              type="button"
              onClick={() => onSelectOrgan(org.name)}
              className={`flex flex-col gap-1.5 rounded-xl border p-2.5 text-left backdrop-blur-xl transition ${
                isSelected
                  ? "border-cyan-400/80 bg-cyan-950/30 shadow-[0_0_16px_rgba(34,211,238,0.2)]"
                  : "border-slate-800/80 bg-[#081020]/85 hover:border-slate-700"
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs font-semibold text-slate-100">
                  {ORGAN_LABELS[org.name]}
                </span>
                <span
                  className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${badgeClass}`}
                >
                  {riskPct}% Risk
                </span>
              </div>

              <div className="truncate font-mono text-[10px] text-cyan-300/90">
                {formatDrivingInputs(org.name, vitals)}
              </div>

              <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full transition-all duration-300 ${barColor}`}
                  style={{ width: `${riskPct}%` }}
                />
              </div>

              <div className="grid grid-cols-5 gap-1 pt-0.5">
                {ACTION_COLUMNS.map((col) => {
                  const delta = org.predicted_deltas_by_action[col.key] ?? 0;
                  const deltaColor =
                    delta > 0.15
                      ? "text-emerald-300"
                      : delta < -0.15
                      ? "text-rose-400"
                      : "text-slate-400";
                  return (
                    <div
                      key={col.key}
                      className="rounded bg-slate-950/85 px-0.5 py-0.5 text-center font-mono"
                    >
                      <div className="truncate text-[8px] text-slate-500">
                        {col.label}
                      </div>
                      <div className={`text-[10px] font-semibold ${deltaColor}`}>
                        {delta >= 0 ? `+${delta.toFixed(1)}` : delta.toFixed(1)}
                      </div>
                    </div>
                  );
                })}
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
};

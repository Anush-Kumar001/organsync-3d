import React from "react";
import {
  Activity,
  Database,
  Flame,
  GitCompare,
  HeartPulse,
  RotateCcw,
  Sliders,
} from "lucide-react";
import type { PatientVitals, PresetCase, RealCohortBenchmark } from "../types/icu";

export type InputMode = "benchmark" | "simulator";

interface LeftControlDrawerProps {
  mode: InputMode;
  onChangeMode: (mode: InputMode) => void;
  presets: Record<string, PresetCase>;
  activePresetId: string | null;
  benchmarks: RealCohortBenchmark[];
  activeBenchmarkId: string | null;
  vitals: PatientVitals;
  onSelectPreset: (presetId: string) => void;
  onSelectBenchmark: (caseId: string) => void;
  onResetToCase: () => void;
  onChangeVital: (key: keyof PatientVitals, value: number) => void;
}

interface SliderSpec {
  key: keyof PatientVitals;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  normalRange: string;
  isAbnormal: (v: number) => boolean;
}

const SLIDER_GROUPS: { title: string; items: SliderSpec[] }[] = [
  {
    title: "Pulmonary",
    items: [
      {
        key: "pao2_fio2_ratio",
        label: "PaO2 / FiO2",
        unit: "mmHg",
        min: 50,
        max: 500,
        step: 5,
        normalRange: "350–450",
        isAbnormal: (v) => v < 250,
      },
      {
        key: "ventilator_peep",
        label: "PEEP",
        unit: "cmH2O",
        min: 4,
        max: 22,
        step: 0.5,
        normalRange: "5–8",
        isAbnormal: (v) => v >= 10,
      },
    ],
  },
  {
    title: "Cardio & Renal",
    items: [
      {
        key: "mean_arterial_pressure",
        label: "MAP",
        unit: "mmHg",
        min: 35,
        max: 130,
        step: 1,
        normalRange: "70–100",
        isAbnormal: (v) => v < 65,
      },
      {
        key: "heart_rate",
        label: "Heart Rate",
        unit: "bpm",
        min: 40,
        max: 170,
        step: 1,
        normalRange: "60–100",
        isAbnormal: (v) => v > 115 || v < 50,
      },
      {
        key: "serum_lactate",
        label: "Lactate",
        unit: "mmol/L",
        min: 0.5,
        max: 12,
        step: 0.1,
        normalRange: "0.5–1.8",
        isAbnormal: (v) => v >= 2.5,
      },
      {
        key: "serum_creatinine",
        label: "Creatinine",
        unit: "mg/dL",
        min: 0.4,
        max: 10,
        step: 0.1,
        normalRange: "0.6–1.2",
        isAbnormal: (v) => v >= 2.0,
      },
      {
        key: "urine_output_ml_hr",
        label: "Urine Output",
        unit: "mL/hr",
        min: 0,
        max: 150,
        step: 1,
        normalRange: "30–80",
        isAbnormal: (v) => v < 25,
      },
    ],
  },
  {
    title: "Neuro & Hepatic",
    items: [
      {
        key: "gcs_score",
        label: "GCS Score",
        unit: "pts",
        min: 3,
        max: 15,
        step: 1,
        normalRange: "15",
        isAbnormal: (v) => v <= 12,
      },
      {
        key: "serum_sodium",
        label: "Serum Sodium",
        unit: "mEq/L",
        min: 120,
        max: 170,
        step: 1,
        normalRange: "135–145",
        isAbnormal: (v) => v > 150 || v < 130,
      },
      {
        key: "core_temp_f",
        label: "Core Temp",
        unit: "°F",
        min: 93,
        max: 109,
        step: 0.2,
        normalRange: "97.8–99.2",
        isAbnormal: (v) => v >= 102,
      },
      {
        key: "total_bilirubin",
        label: "Total Bilirubin",
        unit: "mg/dL",
        min: 0.2,
        max: 18,
        step: 0.1,
        normalRange: "0.2–1.2",
        isAbnormal: (v) => v >= 2.0,
      },
      {
        key: "ast_level",
        label: "AST",
        unit: "U/L",
        min: 10,
        max: 1200,
        step: 10,
        normalRange: "10–40",
        isAbnormal: (v) => v >= 200,
      },
    ],
  },
];

const PRESET_BUTTONS: { id: string; title: string; icon: React.ReactNode }[] = [
  {
    id: "hyperpyrexia_alcohol_crisis",
    title: "107°F Multi-Organ Crisis",
    icon: <Flame className="h-3 w-3 text-rose-400" />,
  },
  {
    id: "septic_shock_ards",
    title: "Septic Shock + ARDS",
    icon: <HeartPulse className="h-3 w-3 text-amber-400" />,
  },
  {
    id: "hepatorenal_decompensation",
    title: "Hepatorenal Failure",
    icon: <Activity className="h-3 w-3 text-orange-400" />,
  },
];

export const LeftControlDrawer: React.FC<LeftControlDrawerProps> = ({
  mode,
  onChangeMode,
  activePresetId,
  benchmarks,
  activeBenchmarkId,
  vitals,
  onSelectPreset,
  onSelectBenchmark,
  onResetToCase,
  onChangeVital,
}) => {
  const activeBenchmark =
    benchmarks.find((b) => b.case_id === activeBenchmarkId) ?? benchmarks[0] ?? null;

  return (
    <aside className="flex h-full flex-col gap-2 overflow-y-auto rounded-2xl border border-slate-800/80 bg-[#081020]/85 p-3 backdrop-blur-xl">
      {/* Mode Toggle: Real Cohort Benchmark Cases vs What-If Parameter Simulator */}
      <div className="grid grid-cols-2 gap-1 rounded-xl border border-slate-800 bg-slate-950/80 p-1">
        <button
          type="button"
          onClick={() => onChangeMode("benchmark")}
          className={`flex items-center justify-center gap-1 rounded-lg px-2 py-1.5 font-mono text-[10px] font-semibold transition ${
            mode === "benchmark"
              ? "bg-cyan-500/20 text-cyan-200 border border-cyan-500/40"
              : "text-slate-400 hover:text-slate-200"
          }`}
        >
          <Database className="h-3 w-3" />
          Real Cohort Benchmark Cases
        </button>
        <button
          type="button"
          onClick={() => onChangeMode("simulator")}
          className={`flex items-center justify-center gap-1 rounded-lg px-2 py-1.5 font-mono text-[10px] font-semibold transition ${
            mode === "simulator"
              ? "bg-cyan-500/20 text-cyan-200 border border-cyan-500/40"
              : "text-slate-400 hover:text-slate-200"
          }`}
        >
          <Sliders className="h-3 w-3" />
          What-If Parameter Simulator
        </button>
      </div>

      {mode === "benchmark" ? (
        <div className="space-y-2 rounded-xl border border-cyan-500/30 bg-slate-950/60 p-2.5">
          <div className="flex flex-wrap items-center justify-between gap-1">
            <div className="flex flex-wrap gap-1">
              {benchmarks.map((b) => {
                const selected = activeBenchmark?.case_id === b.case_id;
                return (
                  <button
                    key={b.case_id}
                    type="button"
                    onClick={() => onSelectBenchmark(b.case_id)}
                    className={`rounded-md border px-2 py-1 font-mono text-[10px] font-semibold transition ${
                      selected
                        ? "border-cyan-400 bg-cyan-500/20 text-cyan-100"
                        : "border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {b.case_id}
                  </button>
                );
              })}
            </div>
            <button
              type="button"
              onClick={onResetToCase}
              className="flex items-center gap-1 rounded-md border border-cyan-400/60 bg-cyan-500/15 px-2 py-1 font-mono text-[10px] font-semibold text-cyan-200 transition hover:bg-cyan-500/25"
            >
              <RotateCcw className="h-3 w-3" />
              Reset to Case
            </button>
          </div>

          {activeBenchmark && (
            <div className="space-y-1.5 text-[10px]">
              <div className="font-mono text-[9px] uppercase tracking-wider text-cyan-300">
                {activeBenchmark.source_cohort}
              </div>
              <p className="leading-snug text-slate-200">
                {activeBenchmark.patient_summary}
              </p>

              {/* Side-by-Side Comparison */}
              <div className="grid grid-cols-1 gap-1.5 pt-1">
                <div className="rounded-lg border border-amber-500/30 bg-amber-950/20 p-1.5">
                  <div className="flex items-center gap-1 font-mono text-[9px] font-semibold uppercase text-amber-300">
                    <GitCompare className="h-2.5 w-2.5" />
                    Actual ICU Clinician Sequence
                  </div>
                  <ul className="mt-0.5 space-y-0.5 text-[10px] text-slate-300">
                    {activeBenchmark.recorded_clinician_actions.map((act) => (
                      <li key={act}>• {act}</li>
                    ))}
                  </ul>
                </div>

                <div className="rounded-lg border border-emerald-500/30 bg-emerald-950/20 p-1.5">
                  <div className="font-mono text-[9px] font-semibold uppercase text-emerald-300">
                    OrganSync Guideline Sequence
                  </div>
                  <ul className="mt-0.5 space-y-0.5 font-mono text-[10px] text-emerald-200">
                    {activeBenchmark.model_guideline_sequence.map((seq) => (
                      <li key={seq}>• {seq}</li>
                    ))}
                  </ul>
                </div>
              </div>
              <div className="text-[9px] italic text-slate-400">
                {activeBenchmark.concordance_note}
              </div>
            </div>
          )}
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-1">
          {PRESET_BUTTONS.map((btn) => {
            const active = activePresetId === btn.id;
            return (
              <button
                key={btn.id}
                type="button"
                onClick={() => onSelectPreset(btn.id)}
                className={`flex items-center gap-1 rounded-lg border px-2 py-1.5 text-left text-[10px] font-medium transition ${
                  active
                    ? "border-cyan-400/70 bg-cyan-500/15 text-cyan-100"
                    : "border-slate-800 bg-slate-900/60 text-slate-300 hover:border-slate-700"
                }`}
              >
                {btn.icon}
                <span className="truncate">{btn.title}</span>
              </button>
            );
          })}
          <button
            type="button"
            onClick={onResetToCase}
            className="flex items-center justify-center gap-1.5 rounded-lg border border-cyan-400/70 bg-cyan-500/20 px-2 py-1.5 font-mono text-[10px] font-bold text-cyan-100 shadow-[0_0_12px_rgba(34,211,238,0.2)] transition hover:bg-cyan-500/30"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Reset to Case</span>
          </button>
        </div>
      )}

      {/* All 12 Physiological Inputs Always Visible in 3 Compact Groups */}
      <div className="flex flex-col gap-2">
        {SLIDER_GROUPS.map((group) => (
          <div
            key={group.title}
            className="rounded-xl border border-slate-800/80 bg-slate-950/60 px-2.5 py-2"
          >
            <div className="mb-1 font-mono text-[9px] font-semibold uppercase tracking-widest text-cyan-300/80">
              {group.title}
            </div>
            <div className="space-y-1.5">
              {group.items.map((item) => {
                const val = vitals[item.key];
                const abnormal = item.isAbnormal(val);
                return (
                  <div key={item.key} className="space-y-0.5">
                    <div className="flex items-center justify-between text-[10px]">
                      <span className="text-slate-300">{item.label}</span>
                      <div className="flex items-center gap-1 font-mono">
                        <span className="text-[9px] text-slate-500">
                          [{item.normalRange}]
                        </span>
                        <span
                          className={`font-semibold ${
                            abnormal ? "text-rose-400" : "text-cyan-300"
                          }`}
                        >
                          {val.toFixed(item.step < 1 ? 1 : 0)} {item.unit}
                        </span>
                      </div>
                    </div>
                    <input
                      type="range"
                      min={item.min}
                      max={item.max}
                      step={item.step}
                      value={val}
                      onChange={(e) =>
                        onChangeVital(item.key, parseFloat(e.target.value))
                      }
                      className="h-1 w-full cursor-pointer appearance-none rounded-lg bg-slate-800"
                    />
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </aside>
  );
};

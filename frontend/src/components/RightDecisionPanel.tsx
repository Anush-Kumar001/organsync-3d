import React, { useState } from "react";
import {
  AlertOctagon,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Info,
  Layers,
  ShieldAlert,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import {
  ACTION_LABELS,
  ORGAN_LABELS,
  type ActionName,
  type AnalyzeResponse,
  type StrategyTier,
  type SynergyProtocol,
} from "../types/icu";

interface RightDecisionPanelProps {
  analysis: AnalyzeResponse | null;
  loading: boolean;
  strategyTier: StrategyTier;
  onSelectTier: (tier: StrategyTier) => void;
  activeProtocol: SynergyProtocol | null;
}

const Y_AXIS_TICKS = [100, 75, 50, 25, 0];

const SHORT_ACTION_NAME: Record<ActionName, string> = {
  sepsis_resus_norepi_abx: "Sepsis Hour-1 Bundle",
  lung_protective_vent: "ARDSNet LPV",
  active_targeted_cooling: "Targeted Cooling",
  gated_bedside_crrt: "Early CRRT",
  intermittent_hd_disconnect: "Intermittent HD",
};

function summarizeVetoLine(action: ActionName, organ: string, reason: string): string {
  const lower = reason.toLowerCase();
  let trigger = "Red Line";
  if (lower.includes("map < 65") || lower.includes("hemodynamic")) {
    trigger = `${organ} Red Line (MAP < 65 mmHg)`;
  } else if (lower.includes("renal shield") || lower.includes("starrt-aki")) {
    trigger = "Renal STARRT-AKI Shield (No urgent trigger)";
  } else if (lower.includes("pulmonary shield")) {
    trigger = "Pulmonary Shield (PF < 200 or PEEP >= 10)";
  } else if (lower.includes("neuro osmotic")) {
    trigger = "Neuro Osmotic Shield (Na > 150 mEq/L)";
  } else {
    trigger = `${organ} Shield`;
  }
  return `VETOED: ${SHORT_ACTION_NAME[action] ?? action} — ${trigger}`;
}

export const RightDecisionPanel: React.FC<RightDecisionPanelProps> = ({
  analysis,
  strategyTier,
  onSelectTier,
  activeProtocol,
}) => {
  const [hoveredHour, setHoveredHour] = useState<number | null>(null);
  const [expandedVetoes, setExpandedVetoes] = useState<Record<string, boolean>>({});
  const [showHowComputed, setShowHowComputed] = useState(false);
  const [showRationale, setShowRationale] = useState(false);

  if (!analysis) {
    return (
      <aside className="flex h-full items-center justify-center rounded-2xl border border-slate-800/80 bg-[#081020]/85 p-6 font-mono text-xs text-slate-400">
        Initializing Multi-Organ Synergy Coordinator...
      </aside>
    );
  }

  const { survival_metrics, vetoed_interventions } = analysis;
  const curve = activeProtocol?.timeline_curve ?? survival_metrics.timeline_curve;

  const baseLow = Math.round(survival_metrics.baseline_range[0] * 100);
  const baseHigh = Math.round(survival_metrics.baseline_range[1] * 100);

  const postProb = activeProtocol?.survival_prob ?? survival_metrics.post_synergy_prob;
  const synLow = Math.round(
    (activeProtocol ? Math.max(0.05, postProb - 0.06) : survival_metrics.synergy_range[0]) * 100
  );
  const synHigh = Math.round(
    (activeProtocol ? Math.min(0.96, postProb + 0.06) : survival_metrics.synergy_range[1]) * 100
  );

  const liftProb = activeProtocol?.absolute_lift ?? survival_metrics.absolute_lift;
  const liftLow = Math.round(
    (activeProtocol ? Math.max(0, liftProb - 0.04) : survival_metrics.estimated_lift_range[0]) * 100
  );
  const liftHigh = Math.round(
    (activeProtocol ? Math.min(0.8, liftProb + 0.04) : survival_metrics.estimated_lift_range[1]) * 100
  );

  const width = 300;
  const height = 94;
  const padLeft = 28;
  const padRight = 12;
  const padTop = 8;
  const padBottom = 16;
  const maxHour = 24;

  const toX = (h: number) =>
    padLeft + (h / maxHour) * (width - padLeft - padRight);
  const toY = (p: number) =>
    height - padBottom - p * (height - padTop - padBottom);

  const baselinePath = curve
    .map((pt, i) => `${i === 0 ? "M" : "L"}${toX(pt.hour)},${toY(pt.baseline)}`)
    .join(" ");
  const synergyPath = curve
    .map((pt, i) => `${i === 0 ? "M" : "L"}${toX(pt.hour)},${toY(pt.synergy)}`)
    .join(" ");

  const hoveredPoint =
    hoveredHour !== null
      ? curve.find((c) => c.hour === hoveredHour) ?? null
      : null;

  const tiers: {
    id: StrategyTier;
    label: string;
    proto: SynergyProtocol | null;
  }[] = [
    { id: "single", label: "1-Organ Focus", proto: analysis.single_organ_best },
    { id: "two", label: "2-Organ Synergy", proto: analysis.two_organ_synergy },
    {
      id: "supreme",
      label: "Multi-Organ Guideline Sequence",
      proto: analysis.multi_organ_supreme ?? analysis.top_synergy_protocol,
    },
  ];

  return (
    <aside className="flex h-full flex-col gap-2.5 overflow-y-auto rounded-2xl border border-slate-800/80 bg-[#081020]/85 p-3 backdrop-blur-xl">
      {/* 1. VERY TOP: Compact Neuro-Symbolic Safety Vetoes with Details Toggle */}
      <div className="shrink-0 rounded-xl border border-rose-500/45 bg-rose-950/25 p-2.5 shadow-md">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5 font-mono text-[10px] font-bold uppercase tracking-wider text-rose-300">
            <ShieldAlert className="h-3.5 w-3.5" />
            NEURO-SYMBOLIC SAFETY VETOES ({vetoed_interventions.length})
          </div>
          <span className="rounded bg-rose-500/20 px-1.5 py-0.5 font-mono text-[9px] text-rose-200">
            HARD RED LINES
          </span>
        </div>

        {vetoed_interventions.length === 0 ? (
          <div className="mt-1.5 text-[11px] text-emerald-300/90">
            No deterministic Hard Red Line vetoes triggered for current state.
          </div>
        ) : (
          <div className="mt-1.5 space-y-1.5">
            {vetoed_interventions.map((v) => {
              const isOpen = Boolean(expandedVetoes[v.action]);
              return (
                <div
                  key={v.action}
                  className="rounded-lg border border-amber-500/35 bg-slate-950/85 px-2.5 py-1.5 text-[10px]"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-1.5 font-semibold text-rose-200">
                      <AlertOctagon className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                      <span className="truncate">
                        {summarizeVetoLine(v.action, v.vetoed_by_organ, v.clinical_reason)}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() =>
                        setExpandedVetoes((prev) => ({
                          ...prev,
                          [v.action]: !prev[v.action],
                        }))
                      }
                      className="inline-flex shrink-0 items-center gap-0.5 rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[9px] text-cyan-300 hover:border-cyan-400"
                    >
                      {isOpen ? (
                        <>
                          Hide <ChevronUp className="h-2.5 w-2.5" />
                        </>
                      ) : (
                        <>
                          Details <ChevronDown className="h-2.5 w-2.5" />
                        </>
                      )}
                    </button>
                  </div>
                  {isOpen && (
                    <p className="mt-1.5 border-t border-slate-800/80 pt-1.5 leading-snug text-slate-300">
                      {v.clinical_reason}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* 2. SECOND: Survival Trajectory Card + "How this is computed" */}
      <div className="shrink-0 rounded-xl border border-cyan-500/35 bg-gradient-to-br from-slate-900/95 via-[#09172d] to-emerald-950/25 p-3">
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex items-center gap-2">
            <span className="flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
              <TrendingUp className="h-3.5 w-3.5" />
              Survival Trajectory
            </span>
            <button
              type="button"
              onClick={() => setShowHowComputed((p) => !p)}
              className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900/90 px-1.5 py-0.5 font-mono text-[9px] text-cyan-200 transition hover:border-cyan-400"
            >
              <Info className="h-2.5 w-2.5" />
              How this is computed
            </button>
          </div>
          <span className="rounded-full border border-emerald-400/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-300">
            +{liftLow}% to +{liftHigh}% Estimated Cohort Shift
          </span>
        </div>

        {showHowComputed && (
          <div className="mt-2 rounded-lg border border-cyan-500/30 bg-slate-950/90 p-2 text-[10px] leading-relaxed text-slate-300">
            <div>
              • <strong className="text-cyan-200">Cohort Source:</strong> Trained on{" "}
              {survival_metrics.data_source} (37,525 4-hour ICU trajectories).
            </div>
            <div>
              • <strong className="text-cyan-200">Method:</strong> Inverse-probability-weighted
              (IPW) neural survival model combining 12 vitals, 5 calibrated RF organ risks, and
              predicted 4h recovery deltas.
            </div>
            <div>
              • <strong className="text-amber-300">Disclaimer:</strong> Simulated Prototype
              Estimate • Not Clinically Validated for standalone bedside use.
            </div>
          </div>
        )}

        <div className="mt-2 flex items-center gap-2">
          <div className="flex-1 rounded-lg border border-rose-500/30 bg-rose-950/20 px-2.5 py-1.5">
            <div className="font-mono text-[9px] uppercase text-rose-300/90">
              Baseline Cohort Survival
            </div>
            <div className="font-mono text-sm font-bold text-rose-200">
              {baseLow}%–{baseHigh}%
            </div>
          </div>

          <ArrowRight className="h-4 w-4 shrink-0 text-cyan-400" />

          <div className="flex-1 rounded-lg border border-emerald-400/40 bg-emerald-950/30 px-2.5 py-1.5">
            <div className="font-mono text-[9px] uppercase text-emerald-300">
              Guideline Synergy Range
            </div>
            <div className="font-mono text-sm font-bold text-emerald-300">
              {synLow}%–{synHigh}%
            </div>
          </div>
        </div>

        <div className="mt-2 rounded-lg border border-slate-800/80 bg-slate-950/85 px-2 py-1.5">
          <div className="mb-1 flex items-center justify-between font-mono text-[9px]">
            <div className="flex items-center gap-2.5">
              <span className="flex items-center gap-1 text-rose-400">
                <span className="inline-block h-0.5 w-2.5 bg-rose-400" /> Baseline
              </span>
              <span className="flex items-center gap-1 text-cyan-300">
                <span className="inline-block h-0.5 w-2.5 bg-cyan-300" /> Guideline Synergy
              </span>
            </div>
            {hoveredPoint && (
              <span className="text-cyan-200">
                {hoveredPoint.hour}h: {(hoveredPoint.synergy * 100).toFixed(0)}% vs{" "}
                {(hoveredPoint.baseline * 100).toFixed(0)}%
              </span>
            )}
          </div>

          <svg viewBox={`0 0 ${width} ${height}`} className="w-full overflow-visible">
            {Y_AXIS_TICKS.map((tick) => {
              const y = toY(tick / 100);
              return (
                <g key={tick}>
                  <line
                    x1={padLeft}
                    y1={y}
                    x2={width - padRight}
                    y2={y}
                    stroke="#1e293b"
                    strokeWidth="0.8"
                  />
                  <text
                    x={padLeft - 4}
                    y={y + 2.5}
                    textAnchor="end"
                    className="fill-slate-500 font-mono text-[7px]"
                  >
                    {tick}%
                  </text>
                </g>
              );
            })}

            <path
              d={baselinePath}
              fill="none"
              stroke="#fb7185"
              strokeWidth="2"
              strokeDasharray="4 3"
            />
            <path d={synergyPath} fill="none" stroke="#22d3ee" strokeWidth="2.5" />

            {curve.map((pt) => (
              <g
                key={pt.hour}
                onMouseEnter={() => setHoveredHour(pt.hour)}
                onMouseLeave={() => setHoveredHour(null)}
                className="cursor-pointer"
              >
                <circle cx={toX(pt.hour)} cy={toY(pt.baseline)} r={2.5} fill="#fb7185" />
                <circle
                  cx={toX(pt.hour)}
                  cy={toY(pt.synergy)}
                  r={hoveredHour === pt.hour ? 4.5 : 3.2}
                  fill="#22d3ee"
                />
                <text
                  x={toX(pt.hour)}
                  y={height - 2}
                  textAnchor="middle"
                  className="fill-slate-400 font-mono text-[8px]"
                >
                  {pt.hour}h
                </text>
              </g>
            ))}
          </svg>

          <div className="mt-1 flex items-center justify-between border-t border-slate-800/70 pt-1 font-mono text-[8px] text-slate-400">
            <span>{survival_metrics.data_source}</span>
            <span className="text-amber-300/90">
              Simulated Prototype Estimate • Not Clinically Validated
            </span>
          </div>
        </div>
      </div>

      {/* 3. THIRD: Strategy Selector + Phased Steps + Explain This Recommendation */}
      <div className="shrink-0 rounded-xl border border-teal-500/30 bg-slate-900/75 p-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-teal-300">
            <Layers className="h-3.5 w-3.5" />
            Strategy Selector
          </div>
          {activeProtocol && (
            <span className="rounded bg-teal-500/20 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-teal-200">
              SCORE {activeProtocol.synergy_score.toFixed(2)}
            </span>
          )}
        </div>

        <div className="mt-2 grid grid-cols-3 gap-1.5">
          {tiers.map((t) => {
            const selected = strategyTier === t.id;
            const disabled = !t.proto;
            return (
              <button
                key={t.id}
                type="button"
                disabled={disabled}
                onClick={() => onSelectTier(t.id)}
                className={`rounded-lg border px-1.5 py-1.5 text-center font-mono text-[9px] font-semibold leading-tight transition ${
                  disabled
                    ? "cursor-not-allowed border-slate-800/60 bg-slate-950/40 text-slate-600"
                    : selected
                    ? "border-cyan-400 bg-cyan-500/20 text-cyan-100"
                    : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                }`}
              >
                <div>{t.label}</div>
                {t.proto && (
                  <div className="mt-0.5 text-[9px] text-emerald-300">
                    {t.proto.num_organs_saved} organ{t.proto.num_organs_saved > 1 ? "s" : ""}
                  </div>
                )}
              </button>
            );
          })}
        </div>

        {activeProtocol ? (
          <div className="mt-2.5 space-y-2">
            <div className="flex flex-wrap gap-1">
              {activeProtocol.actions.map((act) => (
                <span
                  key={act}
                  className="inline-flex items-center gap-1 rounded-md border border-cyan-500/40 bg-cyan-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-cyan-100"
                >
                  <Sparkles className="h-3 w-3 text-cyan-300" />
                  {ACTION_LABELS[act] ?? act}
                </span>
              ))}
            </div>

            <div className="flex flex-wrap gap-1">
              {activeProtocol.organs_saved.map((org) => (
                <span
                  key={org}
                  className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-300"
                >
                  <CheckCircle2 className="h-2.5 w-2.5" />
                  {ORGAN_LABELS[org]} (+
                  {(activeProtocol.net_organ_deltas[org] * 100).toFixed(0)}%)
                </span>
              ))}
            </div>

            <div className="space-y-1 border-t border-slate-800 pt-2">
              <div className="font-mono text-[9px] uppercase text-slate-400">
                Phased Clinical Execution (Hour 0–1 → Hour 1–4)
              </div>
              {activeProtocol.phased_steps.map((step) => (
                <div
                  key={step}
                  className="rounded-lg bg-slate-950/75 px-2.5 py-1.5 font-mono text-[10px] text-slate-200"
                >
                  {step}
                </div>
              ))}
            </div>

            {/* Prominent Explain This Recommendation Button & Structured Rationale Drawer */}
            <button
              type="button"
              onClick={() => setShowRationale((p) => !p)}
              className="flex w-full items-center justify-center gap-2 rounded-xl border border-cyan-400/60 bg-cyan-500/15 px-3 py-2 font-mono text-[11px] font-bold text-cyan-100 transition hover:bg-cyan-500/25"
            >
              <BookOpen className="h-3.5 w-3.5 text-cyan-300" />
              <span>
                {showRationale ? "Hide Clinical Rationale" : "Explain This Recommendation"}
              </span>
            </button>

            {showRationale && (
              <div className="space-y-2 rounded-xl border border-cyan-500/35 bg-slate-950/90 p-2.5 text-[11px] leading-relaxed text-slate-200">
                <div>
                  <span className="font-mono text-[10px] font-bold text-cyan-300">
                    (a) Phase 1 → Phase 2 Sequencing:
                  </span>{" "}
                  Hour 0–1 resuscitation, norepinephrine to MAP ≥ 65 mmHg, ARDSNet lung-protective
                  ventilation, and active cooling are scheduled before Phase 2 CRRT (Hour 1–4) so
                  coronary/cerebral perfusion and oxygenation stabilize prior to extracorporeal
                  filtration.
                </div>
                <div>
                  <span className="font-mono text-[10px] font-bold text-emerald-300">
                    (b) Multi-Organ Simultaneous Rescue:
                  </span>{" "}
                  Combining{" "}
                  {activeProtocol.actions.map((a) => ACTION_LABELS[a] ?? a).join(" + ")} produces
                  net positive 4h recovery across {activeProtocol.num_organs_saved} organs:{" "}
                  {activeProtocol.organs_saved
                    .map(
                      (o) =>
                        `${ORGAN_LABELS[o]} (+${(activeProtocol.net_organ_deltas[o] * 100).toFixed(0)}%)`
                    )
                    .join(", ")}
                  .
                </div>
                <div>
                  <span className="font-mono text-[10px] font-bold text-rose-300">
                    (c) Symbolic Safety Blocks:
                  </span>{" "}
                  {vetoed_interventions.length > 0
                    ? vetoed_interventions
                        .map((v) =>
                          summarizeVetoLine(v.action, v.vetoed_by_organ, v.clinical_reason)
                        )
                        .join(" | ")
                    : "No alternative interventions triggered Hard Red Line vetoes under current physiology."}
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="mt-2 rounded-lg bg-slate-950/60 p-2 text-xs text-slate-400">
            Patient is hemodynamically stable — no multi-organ rescue escalation required.
          </div>
        )}
      </div>
    </aside>
  );
};

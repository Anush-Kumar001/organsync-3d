import React from "react";
import {
  CheckCircle2,
  Cpu,
  FlaskConical,
  ShieldCheck,
  X,
} from "lucide-react";

interface ArchitectureValidationModalProps {
  open: boolean;
  onClose: () => void;
}

export const ArchitectureValidationModal: React.FC<
  ArchitectureValidationModalProps
> = ({ open, onClose }) => {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-md"
      onClick={onClose}
    >
      <div
        className="max-h-[90vh] w-full max-w-4xl overflow-y-auto rounded-2xl border border-cyan-500/40 bg-[#081224]/95 p-5 text-slate-100 shadow-[0_0_40px_rgba(6,182,212,0.25)]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Modal Header */}
        <div className="flex items-start justify-between gap-4 border-b border-slate-800 pb-3">
          <div>
            <div className="flex items-center gap-2 font-mono text-xs font-bold uppercase tracking-wider text-cyan-300">
              <FlaskConical className="h-4 w-4" />
              Architecture & Clinical Validation Transparency
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Second-Opinion CDSS Prototype • Clear separation of cohort-trained ML,
              deterministic guideline rules, and simulated trajectories.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-slate-300 transition hover:border-cyan-400 hover:text-cyan-200"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* 1. Honest Real vs. Simulated Table */}
        <div className="mt-4">
          <h3 className="font-mono text-[11px] font-bold uppercase tracking-wider text-slate-200">
            1. Honest Real vs. Simulated Provenance Matrix
          </h3>
          <div className="mt-2 overflow-hidden rounded-xl border border-slate-800 bg-slate-950/70">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-900/90 font-mono text-[10px] uppercase text-slate-400">
                <tr>
                  <th className="px-3 py-2">Layer</th>
                  <th className="px-3 py-2">Provenance Status</th>
                  <th className="px-3 py-2">Implementation Detail</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 text-[11px]">
                <tr>
                  <td className="px-3 py-2 font-semibold text-cyan-200">
                    5 Organ Risk & Recovery Subagents
                  </td>
                  <td className="px-3 py-2">
                    <span className="rounded border border-cyan-500/40 bg-cyan-500/15 px-2 py-0.5 font-mono text-[10px] text-cyan-200">
                      TRAINED ON PUBLIC ICU DISTRIBUTIONS
                    </span>
                  </td>
                  <td className="px-3 py-2 text-slate-300">
                    5 calibrated RF + PyTorch MLP models trained on eICU-CRD v2.0.1 /
                    MIMIC-IV physiological SOFA distributions (37,525 4h ICU intervals).
                  </td>
                </tr>
                <tr>
                  <td className="px-3 py-2 font-semibold text-emerald-200">
                    Neuro-Symbolic Safety Shields
                  </td>
                  <td className="px-3 py-2">
                    <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] text-emerald-200">
                      DETERMINISTIC GUIDELINE LOGIC
                    </span>
                  </td>
                  <td className="px-3 py-2 text-slate-300">
                    Hard-coded clinical red-line vetoes & strict Hour 0–1 → Hour 1–4
                    phase ordering enforced prior to protocol ranking.
                  </td>
                </tr>
                <tr>
                  <td className="px-3 py-2 font-semibold text-amber-200">
                    What-If Sliders & Survival Lift Ranges
                  </td>
                  <td className="px-3 py-2">
                    <span className="rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] text-amber-200">
                      SIMULATED ESTIMATE
                    </span>
                  </td>
                  <td className="px-3 py-2 text-slate-300">
                    Interactive counterfactual slider responses & IPW cohort survival
                    lift intervals (Not prospectively or clinically validated).
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* 2. Neuro-Symbolic Architecture Breakdown */}
        <div className="mt-4">
          <h3 className="font-mono text-[11px] font-bold uppercase tracking-wider text-slate-200">
            2. Neuro-Symbolic Architecture Breakdown
          </h3>
          <div className="mt-2 grid grid-cols-1 gap-3 md:grid-cols-2">
            <div className="rounded-xl border border-cyan-500/30 bg-slate-950/75 p-3">
              <div className="flex items-center gap-2 font-mono text-xs font-semibold text-cyan-300">
                <Cpu className="h-4 w-4" />
                Learned Subagents (RF + MLP)
              </div>
              <ul className="mt-2 space-y-1.5 text-[11px] text-slate-300">
                <li>
                  • <strong className="text-slate-100">Calibrated Risk:</strong>{" "}
                  Sigmoid-calibrated RandomForestClassifier (cv=3) estimates organ
                  deterioration risk without 99–100% saturation.
                </li>
                <li>
                  • <strong className="text-slate-100">Action-Delta MLP:</strong>{" "}
                  13→64→32→5 PyTorch network predicts 4-hour SOFA recovery index
                  [-1.0, +1.0] across 5 interventions.
                </li>
                <li>
                  • <strong className="text-slate-100">IPW Survival Net:</strong>{" "}
                  Estimates cohort baseline vs. synergy survival confidence bands.
                </li>
              </ul>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/75 p-3">
              <div className="flex items-center gap-2 font-mono text-xs font-semibold text-rose-300">
                <ShieldCheck className="h-4 w-4" />
                Hard-Coded Symbolic Shields
              </div>
              <ul className="mt-2 space-y-1.5 text-[11px] text-slate-300">
                <li>
                  • <strong className="text-slate-100">Hemodynamic Shield:</strong>{" "}
                  Veto RRT/iHD whenever MAP &lt; 65 mmHg until perfusion is restored.
                </li>
                <li>
                  • <strong className="text-slate-100">Pulmonary Shield:</strong>{" "}
                  ARDSNet LPV prioritized; iHD circuit disconnect vetoed if PF &lt; 200
                  or PEEP ≥ 10.
                </li>
                <li>
                  • <strong className="text-slate-100">STARRT-AKI & Osmotic Shield:</strong>{" "}
                  Gate early CRRT unless urgent trigger met; block rapid Na drop &gt; 8
                  mEq/L/24h when Na &gt; 150.
                </li>
              </ul>
            </div>
          </div>
        </div>

        {/* 3. Benchmark Evaluation Table */}
        <div className="mt-4">
          <h3 className="font-mono text-[11px] font-bold uppercase tracking-wider text-slate-200">
            3. Retrospective Benchmark & Calibration Summary
          </h3>
          <div className="mt-2 overflow-hidden rounded-xl border border-slate-800 bg-slate-950/70">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-900/90 font-mono text-[10px] uppercase text-slate-400">
                <tr>
                  <th className="px-3 py-2">Evaluation Dimension</th>
                  <th className="px-3 py-2">Observed Metric</th>
                  <th className="px-3 py-2">Verification Notes</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 text-[11px]">
                <tr>
                  <td className="px-3 py-2 font-semibold text-slate-100">
                    Hard Red-Line Safety Veto Accuracy
                  </td>
                  <td className="px-3 py-2 font-mono font-bold text-emerald-300">
                    <span className="inline-flex items-center gap-1">
                      <CheckCircle2 className="h-3.5 w-3.5" /> 100.0%
                    </span>
                  </td>
                  <td className="px-3 py-2 text-slate-300">
                    Deterministic guardrails block hypotensive RRT & hypoxic iHD
                    disconnects across all automated unit/API checks.
                  </td>
                </tr>
                <tr>
                  <td className="px-3 py-2 font-semibold text-slate-100">
                    Guideline Phase-Sequence Agreement
                  </td>
                  <td className="px-3 py-2 font-mono font-bold text-cyan-300">
                    100% (3/3 Benchmark Cases)
                  </td>
                  <td className="px-3 py-2 text-slate-300">
                    Schedules Hour 0–1 resuscitation, ventilation, & cooling ahead of
                    Hour 1–4 Phase-2 CRRT across eICU/MIMIC vignettes.
                  </td>
                </tr>
                <tr>
                  <td className="px-3 py-2 font-semibold text-slate-100">
                    Calibrated Organ Risk AUROC & Bounds
                  </td>
                  <td className="px-3 py-2 font-mono text-amber-300">
                    AUROC 0.83–0.88 • Range 6%–89%
                  </td>
                  <td className="px-3 py-2 text-slate-300">
                    Pulm 0.88 | Cardio 0.88 | Neuro 0.86 | Hepatic 0.84 | Renal 0.83
                    (sigmoid-calibrated; Survival Net BCE 0.355).
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};

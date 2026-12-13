import React, { useCallback, useEffect, useRef, useState } from "react";
import { Cpu, FlaskConical } from "lucide-react";
import { ArchitectureValidationModal } from "./components/ArchitectureValidationModal";
import { BottomTelemetryDock } from "./components/BottomTelemetryDock";
import {
  LeftControlDrawer,
  type InputMode,
} from "./components/LeftControlDrawer";
import { OrganDigitalTwin3D } from "./components/OrganDigitalTwin3D";
import { RightDecisionPanel } from "./components/RightDecisionPanel";
import { VoiceAssistantBar } from "./components/VoiceAssistantBar";
import { useClinicalVoiceAssistant } from "./hooks/useClinicalVoiceAssistant";
import type {
  AnalyzeResponse,
  OrganName,
  PatientVitals,
  PresetCase,
  RealCohortBenchmark,
  StrategyTier,
  SynergyProtocol,
} from "./types/icu";

const API_BASE = import.meta.env.VITE_API_URL ?? "";

const FALLBACK_VITALS: PatientVitals = {
  pao2_fio2_ratio: 130,
  ventilator_peep: 12,
  serum_creatinine: 3.1,
  urine_output_ml_hr: 18,
  total_bilirubin: 1.4,
  ast_level: 65,
  mean_arterial_pressure: 54,
  heart_rate: 126,
  gcs_score: 13,
  serum_sodium: 141,
  core_temp_f: 101.8,
  serum_lactate: 5.2,
};

export function App() {
  const [mode, setMode] = useState<InputMode>("benchmark");
  const [presets, setPresets] = useState<Record<string, PresetCase>>({});
  const [activePresetId, setActivePresetId] = useState<string | null>(
    "septic_shock_ards"
  );
  const [benchmarks, setBenchmarks] = useState<RealCohortBenchmark[]>([]);
  const [activeBenchmarkId, setActiveBenchmarkId] = useState<string | null>(null);
  const [vitals, setVitals] = useState<PatientVitals>(FALLBACK_VITALS);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const [selectedOrgan, setSelectedOrgan] = useState<OrganName | null>(null);
  const [strategyTier, setStrategyTier] = useState<StrategyTier>("supreme");
  const [validationOpen, setValidationOpen] = useState(false);
  const [lastCase, setLastCase] = useState<{
    type: "preset" | "benchmark";
    id: string;
  }>({ type: "preset", id: "septic_shock_ards" });
  const debounceRef = useRef<number | null>(null);

  const activeProtocol: SynergyProtocol | null = analysis
    ? strategyTier === "single"
      ? analysis.single_organ_best
      : strategyTier === "two"
      ? analysis.two_organ_synergy
      : analysis.multi_organ_supreme ?? analysis.top_synergy_protocol
    : null;

  const runAnalyze = useCallback(async (payload: PatientVitals) => {
    setLoading(true);
    try {
      const resp = await fetch(`${API_BASE}/api/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const data: AnalyzeResponse = await resp.json();
      setAnalysis(data);
      setApiError(null);
    } catch {
      setApiError("Backend offline — start FastAPI on :8000");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const resp = await fetch(`${API_BASE}/api/presets`);
        if (resp.ok) {
          const data = await resp.json();
          if (mounted && data?.presets) {
            setPresets(data.presets);
            const bmList: RealCohortBenchmark[] = data.real_cohort_benchmarks ?? [];
            setBenchmarks(bmList);
            if (bmList.length > 0) {
              setActiveBenchmarkId(bmList[0].case_id);
              setLastCase({ type: "benchmark", id: bmList[0].case_id });
              setVitals(bmList[0].vitals);
              runAnalyze(bmList[0].vitals);
              return;
            }
          }
        }
      } catch {
        // Fallback to default vitals
      }
      if (mounted) {
        runAnalyze(FALLBACK_VITALS);
      }
    })();
    return () => {
      mounted = false;
    };
  }, [runAnalyze]);

  const handleSelectPreset = (presetId: string) => {
    setActivePresetId(presetId);
    setLastCase({ type: "preset", id: presetId });
    const preset = presets[presetId];
    if (preset) {
      setVitals(preset.vitals);
      if (debounceRef.current) window.clearTimeout(debounceRef.current);
      runAnalyze(preset.vitals);
    }
  };

  const handleSelectBenchmark = (caseId: string) => {
    setActiveBenchmarkId(caseId);
    setLastCase({ type: "benchmark", id: caseId });
    const bm = benchmarks.find((b) => b.case_id === caseId);
    if (bm) {
      setVitals(bm.vitals);
      if (debounceRef.current) window.clearTimeout(debounceRef.current);
      runAnalyze(bm.vitals);
    }
  };

  const handleResetToCase = () => {
    if (debounceRef.current) window.clearTimeout(debounceRef.current);
    if (mode === "benchmark") {
      const targetId =
        activeBenchmarkId ??
        (lastCase.type === "benchmark" ? lastCase.id : benchmarks[0]?.case_id);
      const bm = benchmarks.find((b) => b.case_id === targetId) ?? benchmarks[0];
      if (bm) {
        setActiveBenchmarkId(bm.case_id);
        setVitals(bm.vitals);
        runAnalyze(bm.vitals);
        return;
      }
    }
    const targetPresetId =
      activePresetId ??
      (lastCase.type === "preset" ? lastCase.id : "septic_shock_ards");
    const preset = presets[targetPresetId];
    if (preset) {
      setActivePresetId(targetPresetId);
      setVitals(preset.vitals);
      runAnalyze(preset.vitals);
      return;
    }
    setVitals(FALLBACK_VITALS);
    runAnalyze(FALLBACK_VITALS);
  };

  const handleChangeVital = (key: keyof PatientVitals, value: number) => {
    setActivePresetId(null);
    setActiveBenchmarkId(null);
    const next = { ...vitals, [key]: value };
    setVitals(next);
    if (debounceRef.current) window.clearTimeout(debounceRef.current);
    debounceRef.current = window.setTimeout(() => {
      runAnalyze(next);
    }, 120);
  };

  const handleApplyVoiceResult = useCallback(
    (updatedState: PatientVitals, nextAnalysis: AnalyzeResponse) => {
      setActivePresetId(null);
      setActiveBenchmarkId(null);
      setVitals(updatedState);
      setAnalysis(nextAnalysis);
      setApiError(null);
    },
    []
  );

  const voice = useClinicalVoiceAssistant({
    apiBase: API_BASE,
    vitals,
    onSelectPreset: handleSelectPreset,
    onSelectTier: setStrategyTier,
    onApplyVoiceResult: handleApplyVoiceResult,
  });

  return (
    <div className="flex min-h-screen flex-col gap-2.5 bg-[#040812] p-2.5 text-slate-100 lg:h-screen lg:overflow-hidden">
      {/* Clean Single-Status Header Bar */}
      <header className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-800/80 bg-[#081020]/90 px-4 py-2 backdrop-blur-xl">
        <div className="flex items-center gap-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/15 text-cyan-300">
            <Cpu className="h-4 w-4" />
          </div>
          <div>
            <h1 className="font-mono text-sm font-bold tracking-wider text-slate-100">
              ORGANSYNC <span className="text-cyan-400">3D</span>
            </h1>
            <p className="text-[11px] text-slate-400">
              Second-Opinion CDSS for District Hospital Residents &amp; Tele-ICU • Decision Support Only
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          {apiError && (
            <span className="rounded-md border border-rose-500/40 bg-rose-500/10 px-2.5 py-1 text-rose-300">
              {apiError}
            </span>
          )}
          <span className="rounded-md border border-amber-500/35 bg-amber-500/10 px-2.5 py-1 text-amber-300">
            RESEARCH PROTOTYPE • NOT CLINICALLY VALIDATED
          </span>
          <button
            type="button"
            onClick={() => setValidationOpen(true)}
            className="flex items-center gap-1.5 rounded-md border border-cyan-500/45 bg-cyan-500/15 px-2.5 py-1 text-cyan-200 transition hover:bg-cyan-500/25"
          >
            <FlaskConical className="h-3.5 w-3.5 text-cyan-300" />
            <span>Architecture &amp; Validation</span>
          </button>
          <span className="flex items-center gap-1.5 rounded-md border border-slate-800 bg-slate-900/90 px-2.5 py-1 text-emerald-300">
            <span
              className={`h-2 w-2 rounded-full ${
                loading ? "animate-ping bg-amber-400" : "bg-emerald-400"
              }`}
            />
            {loading
              ? "ANALYZING..."
              : analysis
              ? `MODEL READY • ${analysis.inference_ms.toFixed(1)} ms`
              : "MODEL READY"}
          </span>
        </div>
      </header>

      {/* Top-Center Floating Voice Command HUD */}
      <VoiceAssistantBar
        isSupported={voice.isSupported}
        isListening={voice.isListening}
        isProcessing={voice.isProcessing}
        transcript={voice.transcript}
        matchedChanges={voice.matchedChanges}
        voiceReadbackEnabled={voice.voiceReadbackEnabled}
        onToggleListening={voice.toggleListening}
        onToggleReadback={() =>
          voice.setVoiceReadbackEnabled((prev) => !prev)
        }
        onSelectSampleCommand={voice.submitVoiceText}
      />

      {/* Main 3-Column Command Center */}
      <main className="grid min-h-0 flex-1 grid-cols-1 gap-2.5 lg:grid-cols-12">
        <div className="min-h-0 lg:col-span-3">
          <LeftControlDrawer
            mode={mode}
            onChangeMode={setMode}
            presets={presets}
            activePresetId={activePresetId}
            benchmarks={benchmarks}
            activeBenchmarkId={activeBenchmarkId}
            vitals={vitals}
            onSelectPreset={handleSelectPreset}
            onSelectBenchmark={handleSelectBenchmark}
            onResetToCase={handleResetToCase}
            onChangeVital={handleChangeVital}
          />
        </div>

        <div className="h-[420px] min-h-0 lg:col-span-5 lg:h-auto">
          <OrganDigitalTwin3D
            organStates={analysis?.organ_states ?? []}
            vitals={vitals}
            topProtocol={activeProtocol}
            vetoedInterventions={analysis?.vetoed_interventions ?? []}
            selectedOrgan={selectedOrgan}
            onSelectOrgan={setSelectedOrgan}
          />
        </div>

        <div className="min-h-0 lg:col-span-4">
          <RightDecisionPanel
            analysis={analysis}
            loading={loading}
            strategyTier={strategyTier}
            onSelectTier={setStrategyTier}
            activeProtocol={activeProtocol}
          />
        </div>
      </main>

      {/* Bottom 5-Organ Subagent Telemetry Dock */}
      <BottomTelemetryDock
        organStates={analysis?.organ_states ?? []}
        vitals={vitals}
        selectedOrgan={selectedOrgan}
        onSelectOrgan={(org) =>
          setSelectedOrgan((prev) => (prev === org ? null : org))
        }
      />

      <ArchitectureValidationModal
        open={validationOpen}
        onClose={() => setValidationOpen(false)}
      />
    </div>
  );
}

export default App;

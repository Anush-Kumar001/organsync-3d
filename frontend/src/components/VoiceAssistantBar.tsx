import React from "react";
import { Mic, MicOff, Volume2, VolumeX } from "lucide-react";
import type { VoiceMatchedChange } from "../hooks/useClinicalVoiceAssistant";

interface VoiceAssistantBarProps {
  isSupported: boolean;
  isListening: boolean;
  isProcessing: boolean;
  transcript: string;
  matchedChanges: VoiceMatchedChange[];
  voiceReadbackEnabled: boolean;
  onToggleListening: () => void;
  onToggleReadback: () => void;
  onSelectSampleCommand: (sample: string) => void;
}

const SAMPLE_COMMANDS = [
  "Set MAP to 70 and drop temp to 99",
  "Load septic shock",
  "Patient is hypotensive with severe fever and oliguric renal failure",
  "Show 2-organ synergy",
];

export const VoiceAssistantBar: React.FC<VoiceAssistantBarProps> = ({
  isSupported,
  isListening,
  isProcessing,
  transcript,
  matchedChanges,
  voiceReadbackEnabled,
  onToggleListening,
  onToggleReadback,
  onSelectSampleCommand,
}) => {
  return (
    <div className="flex flex-col gap-1.5 rounded-2xl border border-cyan-500/30 bg-[#081326]/90 px-3.5 py-2 shadow-[0_0_24px_rgba(6,182,212,0.12)] backdrop-blur-xl">
      <div className="flex flex-wrap items-center justify-between gap-2">
        {/* Pulsing Mic Button + Animated Waveform */}
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={onToggleListening}
            title={isSupported ? "Toggle hands-free voice control" : "Browser SpeechRecognition unavailable — use sample chips"}
            className={`flex items-center gap-2 rounded-xl border px-3 py-1.5 font-mono text-[11px] font-semibold transition ${
              isListening
                ? "border-rose-400 bg-rose-500/20 text-rose-200 shadow-[0_0_16px_rgba(244,63,94,0.35)]"
                : "border-cyan-400/50 bg-cyan-500/15 text-cyan-200 hover:bg-cyan-500/25"
            }`}
          >
            {isListening ? (
              <MicOff className="h-3.5 w-3.5 animate-pulse text-rose-300" />
            ) : (
              <Mic className="h-3.5 w-3.5 text-cyan-300" />
            )}
            <span>{isListening ? "Listening..." : "Start Voice Control"}</span>
          </button>

          {/* Animated Waveform Bars */}
          <div className="flex h-5 items-center gap-0.5 px-1">
            {[0.45, 0.9, 0.65, 1.0, 0.55].map((h, i) => (
              <span
                key={i}
                className={`w-1 rounded-full transition-all duration-150 ${
                  isListening
                    ? "animate-pulse bg-cyan-400"
                    : isProcessing
                    ? "animate-bounce bg-amber-400"
                    : "bg-slate-700"
                }`}
                style={{
                  height: isListening || isProcessing ? `${Math.round(h * 18)}px` : "5px",
                  animationDelay: `${i * 90}ms`,
                }}
              />
            ))}
          </div>
        </div>

        {/* Live Transcript Ticker + Green Adjusted Badges */}
        <div className="flex min-w-0 flex-1 flex-wrap items-center gap-1.5 px-2">
          <span className="truncate font-mono text-[11px] text-slate-300">
            {transcript
              ? `“${transcript}”`
              : "Say e.g. “Set MAP to 70 and drop temp to 99” or click a sample chip →"}
          </span>
          {matchedChanges.map((c, idx) => (
            <span
              key={`${c.parameter}-${idx}`}
              className="rounded-md border border-emerald-400/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-300"
            >
              {c.label} → {c.value}
              {c.unit ? ` ${c.unit}` : ""}
            </span>
          ))}
        </div>

        {/* Voice Readback Speaker Toggle */}
        <button
          type="button"
          onClick={onToggleReadback}
          className={`flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 font-mono text-[10px] font-semibold transition ${
            voiceReadbackEnabled
              ? "border-emerald-400/60 bg-emerald-500/15 text-emerald-200"
              : "border-slate-700 bg-slate-900/80 text-slate-400 hover:text-slate-200"
          }`}
        >
          {voiceReadbackEnabled ? (
            <Volume2 className="h-3.5 w-3.5 text-emerald-300" />
          ) : (
            <VolumeX className="h-3.5 w-3.5" />
          )}
          <span>Voice Readback</span>
        </button>
      </div>

      {/* Clickable Sample Voice Command Chips */}
      <div className="flex flex-wrap items-center gap-1.5 border-t border-slate-800/70 pt-1.5">
        <span className="font-mono text-[9px] uppercase tracking-wider text-slate-500">
          Sample Voice Commands:
        </span>
        {SAMPLE_COMMANDS.map((cmd) => (
          <button
            key={cmd}
            type="button"
            onClick={() => onSelectSampleCommand(cmd)}
            className="rounded-full border border-slate-700/80 bg-slate-900/80 px-2.5 py-0.5 font-mono text-[10px] text-cyan-200/90 transition hover:border-cyan-400/60 hover:bg-cyan-500/15"
          >
            “{cmd}”
          </button>
        ))}
      </div>
    </div>
  );
};

import { useCallback, useEffect, useRef, useState } from "react";
import type { AnalyzeResponse, PatientVitals, StrategyTier } from "../types/icu";

export interface VoiceMatchedChange {
  parameter: string;
  label: string;
  value: number | string;
  unit: string;
  source: string;
}

interface VoiceCommandApiResponse {
  updated_state: PatientVitals;
  matched_changes: VoiceMatchedChange[];
  analysis: AnalyzeResponse;
  voice_summary_text: string;
}

interface UseClinicalVoiceAssistantProps {
  apiBase: string;
  vitals: PatientVitals;
  onSelectPreset: (presetId: string) => void;
  onSelectTier: (tier: StrategyTier) => void;
  onApplyVoiceResult: (
    updatedState: PatientVitals,
    analysis: AnalyzeResponse
  ) => void;
}

interface SpeechRecognitionEventLike extends Event {
  resultIndex: number;
  results: {
    length: number;
    [index: number]: {
      isFinal: boolean;
      0: { transcript: string };
    };
  };
}

interface SpeechRecognitionLike extends EventTarget {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  start: () => void;
  stop: () => void;
  onresult: ((ev: SpeechRecognitionEventLike) => void) | null;
  onerror: ((ev: Event) => void) | null;
  onend: (() => void) | null;
}

function getSpeechRecognitionCtor(): (new () => SpeechRecognitionLike) | null {
  if (typeof window === "undefined") return null;
  const win = window as unknown as Record<string, unknown>;
  return (win.SpeechRecognition || win.webkitSpeechRecognition || null) as
    | (new () => SpeechRecognitionLike)
    | null;
}

export function useClinicalVoiceAssistant({
  apiBase,
  vitals,
  onSelectPreset,
  onSelectTier,
  onApplyVoiceResult,
}: UseClinicalVoiceAssistantProps) {
  const [isListening, setIsListening] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [transcript, setTranscript] = useState("");
  const [matchedChanges, setMatchedChanges] = useState<VoiceMatchedChange[]>([]);
  const [voiceReadbackEnabled, setVoiceReadbackEnabled] = useState(false);
  const [lastSummary, setLastSummary] = useState("");

  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const vitalsRef = useRef(vitals);
  vitalsRef.current = vitals;

  const isSupported = Boolean(getSpeechRecognitionCtor());

  const speakText = useCallback(
    (text: string) => {
      if (!voiceReadbackEnabled || typeof window === "undefined" || !("speechSynthesis" in window)) {
        return;
      }
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = 1.05;
      utterance.pitch = 1.0;
      window.speechSynthesis.speak(utterance);
    },
    [voiceReadbackEnabled]
  );

  const submitVoiceText = useCallback(
    async (spokenText: string) => {
      const cleaned = spokenText.trim();
      if (!cleaned) return;
      setTranscript(cleaned);
      const lower = cleaned.toLowerCase();

      // Instant local preset & strategy tier commands
      if (lower.includes("load septic") || lower === "septic shock") {
        onSelectPreset("septic_shock_ards");
        const msg = "Loaded Septic Shock and ARDS preset.";
        setMatchedChanges([
          { parameter: "preset", label: "Preset", value: "Septic Shock + ARDS", unit: "", source: "local" },
        ]);
        setLastSummary(msg);
        speakText(msg);
        return;
      }
      if (lower.includes("107") || lower.includes("alcohol crisis")) {
        onSelectPreset("hyperpyrexia_alcohol_crisis");
        const msg = "Loaded 107 degree multi-organ crisis preset.";
        setMatchedChanges([
          { parameter: "preset", label: "Preset", value: "107°F Crisis", unit: "", source: "local" },
        ]);
        setLastSummary(msg);
        speakText(msg);
        return;
      }
      if (lower.includes("hepatorenal")) {
        onSelectPreset("hepatorenal_decompensation");
        const msg = "Loaded Hepatorenal Decompensation preset.";
        setMatchedChanges([
          { parameter: "preset", label: "Preset", value: "Hepatorenal", unit: "", source: "local" },
        ]);
        setLastSummary(msg);
        speakText(msg);
        return;
      }
      if (lower.includes("stable baseline")) {
        onSelectPreset("stable_recovery_baseline");
        const msg = "Loaded Stable Recovery Baseline preset.";
        setMatchedChanges([
          { parameter: "preset", label: "Preset", value: "Stable Baseline", unit: "", source: "local" },
        ]);
        setLastSummary(msg);
        speakText(msg);
        return;
      }
      if (lower.includes("2-organ") || lower.includes("two organ") || lower.includes("two-organ")) {
        onSelectTier("two");
        const msg = "Switched to 2-Organ Synergy strategy.";
        setMatchedChanges([
          { parameter: "tier", label: "Strategy", value: "2-Organ Synergy", unit: "", source: "local" },
        ]);
        setLastSummary(msg);
        speakText(msg);
        return;
      }
      if (lower.includes("multi-organ") || lower.includes("supreme") || lower.includes("guideline sequence")) {
        onSelectTier("supreme");
        const msg = "Switched to Multi-Organ Guideline Sequence.";
        setMatchedChanges([
          { parameter: "tier", label: "Strategy", value: "Multi-Organ Sequence", unit: "", source: "local" },
        ]);
        setLastSummary(msg);
        speakText(msg);
        return;
      }
      if (lower.includes("1-organ") || lower.includes("one organ")) {
        onSelectTier("single");
        const msg = "Switched to 1-Organ Focus strategy.";
        setMatchedChanges([
          { parameter: "tier", label: "Strategy", value: "1-Organ Focus", unit: "", source: "local" },
        ]);
        setLastSummary(msg);
        speakText(msg);
        return;
      }

      // Route explicit parameter adjustments & complex clinical narratives to POST /api/voice-command
      setIsProcessing(true);
      try {
        const resp = await fetch(`${apiBase}/api/voice-command`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            transcript: cleaned,
            current_state: vitalsRef.current,
          }),
        });
        if (resp.ok) {
          const data: VoiceCommandApiResponse = await resp.json();
          setMatchedChanges(data.matched_changes);
          setLastSummary(data.voice_summary_text);
          onApplyVoiceResult(data.updated_state, data.analysis);
          speakText(data.voice_summary_text);
        }
      } catch {
        // Keep UI responsive on transient network errors
      } finally {
        setIsProcessing(false);
      }
    },
    [apiBase, onApplyVoiceResult, onSelectPreset, onSelectTier, speakText]
  );

  const toggleListening = useCallback(() => {
    if (isListening) {
      recognitionRef.current?.stop();
      setIsListening(false);
      return;
    }

    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) {
      setTranscript("SpeechRecognition unsupported in this browser — click a sample chip below.");
      return;
    }

    const recognition = new Ctor();
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.lang = "en-US";

    recognition.onresult = (event: SpeechRecognitionEventLike) => {
      let interim = "";
      let finalText = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const chunk = event.results[i][0].transcript;
        if (event.results[i].isFinal) {
          finalText += chunk + " ";
        } else {
          interim += chunk;
        }
      }
      if (interim) {
        setTranscript(interim.trim());
      }
      if (finalText.trim()) {
        submitVoiceText(finalText.trim());
      }
    };

    recognition.onerror = () => {
      setIsListening(false);
    };

    recognition.onend = () => {
      setIsListening(false);
    };

    recognitionRef.current = recognition;
    recognition.start();
    setIsListening(true);
  }, [isListening, submitVoiceText]);

  useEffect(() => {
    return () => {
      recognitionRef.current?.stop();
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  return {
    isSupported,
    isListening,
    isProcessing,
    transcript,
    matchedChanges,
    voiceReadbackEnabled,
    lastSummary,
    setVoiceReadbackEnabled,
    toggleListening,
    submitVoiceText,
  };
}

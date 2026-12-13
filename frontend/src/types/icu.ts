export type OrganName = "pulmonary" | "renal" | "hepatic" | "cardio" | "neuro";

export type ActionName =
  | "sepsis_resus_norepi_abx"
  | "lung_protective_vent"
  | "active_targeted_cooling"
  | "gated_bedside_crrt"
  | "intermittent_hd_disconnect";

export interface PatientVitals {
  pao2_fio2_ratio: number;
  ventilator_peep: number;
  serum_creatinine: number;
  urine_output_ml_hr: number;
  total_bilirubin: number;
  ast_level: number;
  mean_arterial_pressure: number;
  heart_rate: number;
  gcs_score: number;
  serum_sodium: number;
  core_temp_f: number;
  serum_lactate: number;
}

export interface PresetCase {
  id: string;
  label: string;
  description: string;
  vitals: PatientVitals;
}

export interface RealCohortBenchmark {
  case_id: string;
  source_cohort: string;
  patient_summary: string;
  recorded_clinician_actions: string[];
  model_guideline_sequence: string[];
  concordance_note: string;
  vitals: PatientVitals;
}

export interface OrganState {
  name: OrganName;
  failure_risk: number;
  status_level: "stable" | "warning" | "critical";
  predicted_deltas_by_action: Record<ActionName, number>;
}

export interface SynergyProtocol {
  actions: ActionName[];
  organs_saved: OrganName[];
  num_organs_saved: number;
  synergy_score: number;
  net_organ_deltas: Record<OrganName, number>;
  phased_steps: string[];
  survival_prob?: number;
  absolute_lift?: number;
  timeline_curve?: TimelinePoint[];
}

export interface VetoedIntervention {
  action: ActionName;
  vetoed_by_organ: string;
  clinical_reason: string;
}

export interface TimelinePoint {
  hour: number;
  baseline: number;
  synergy: number;
}

export interface SurvivalMetrics {
  baseline_prob: number;
  post_synergy_prob: number;
  absolute_lift: number;
  baseline_range: [number, number];
  synergy_range: [number, number];
  estimated_lift_range: [number, number];
  data_source: string;
  validation_status: string;
  timeline_curve: TimelinePoint[];
}

export type StrategyTier = "single" | "two" | "supreme";

export interface AnalyzeResponse {
  organ_states: OrganState[];
  top_synergy_protocol: SynergyProtocol | null;
  single_organ_best: SynergyProtocol | null;
  two_organ_synergy: SynergyProtocol | null;
  multi_organ_supreme: SynergyProtocol | null;
  alternative_protocols: SynergyProtocol[];
  vetoed_interventions: VetoedIntervention[];
  survival_metrics: SurvivalMetrics;
  inference_ms: number;
}

export const ACTION_LABELS: Record<ActionName, string> = {
  sepsis_resus_norepi_abx: "Sepsis Hour-1 Bundle (Norepi + Abx)",
  lung_protective_vent: "ARDSNet LPV / PEEP Titration",
  active_targeted_cooling: "Active Targeted Cooling",
  gated_bedside_crrt: "Gated Bedside CRRT",
  intermittent_hd_disconnect: "Intermittent HD Disconnect",
};

export const ORGAN_LABELS: Record<OrganName, string> = {
  pulmonary: "Pulmonary",
  renal: "Renal",
  hepatic: "Hepatic",
  cardio: "Cardiovascular",
  neuro: "Neurological",
};

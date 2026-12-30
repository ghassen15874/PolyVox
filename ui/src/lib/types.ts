export interface MemorySnapshot {
  mem_total_mib: number;
  mem_available_mib: number;
  swap_total_mib: number;
  swap_used_mib: number;
  pswpin_pages: number;
  pswpout_pages: number;
  pgmajfault_count: number;
  psi_available: boolean;
  psi_some_avg10: number;
  psi_some_avg60: number;
  psi_full_avg10: number;
  psi_full_avg60: number;
}

export interface WorkerHealth {
  initialized: boolean;
  model_id: string;
  model_dir: string | null;
  stage: string;
  active_job_id: string | null;
  cuda_available: boolean;
  gpu_name: string | null;
  cuda_allocated_mib: number;
  cuda_reserved_mib: number;
  cache_cap: number;
  jobs_completed: number;
  jobs_cancelled: number;
  jobs_failed: number;
  cuda_total_mib?: number;
}

export interface HostCapabilities {
  os: string;
  arch: string;
  cpu_cores: number;
  has_cuda: boolean;
  gpu_name: string | null;
  gpu_total_mib: number;
  repo_root: string;
  python_bin: string;
}

export interface HealthResponse {
  status: string;
  memory_pressure_ok: boolean;
  memory_pressure_reason: string | null;
  memory: MemorySnapshot;
  host?: HostCapabilities;
  gpu_live?: {
    used_mib: number;
    total_mib: number;
  } | null;
  data_dir?: string;
  worker_alive: boolean;
  worker_pid: number | null;
  active_model_id?: string | null;
  worker_health: WorkerHealth | null;
  gpu_scheduler: {
    max_concurrent_gpu_jobs: number;
    active_job_id: string | null;
    queued_jobs: number;
  };
}

export interface ModelInfo {
  id: string;
  display_name?: string;
  quantization?: string;
  runtime_config?: string;
  model_dir?: string;
  default_source_repo?: string;
  installed: boolean;
  active?: boolean;
  default?: boolean;
  license_tier?: string;
  license_name?: string;
  commercial_allowed?: boolean;
  voice_profile_format?: string;
  capabilities: {
    tts: boolean;
    voice_cloning: boolean;
    reference_conditioning: boolean;
    multi_speaker_tags: boolean;
    emotion_bracket_tags: boolean;
    streaming_granularity: string;
    supports_cooperative_cancel: boolean;
    notes: Record<string, string>;
  };
  memory: {
    min_vram_mib: number;
    peak_vram_mib: number;
    recommended_ram_mib: number;
    disk_gib: number;
  };
}

export interface VoiceRecordingSummary {
  id: string;
  transcript: string;
  audio_sha256: string;
  duration_s: number;
  sample_rate: number;
  codes_cached: boolean;
  is_primary: boolean;
  created_at: number;
}

export interface VoiceConsentRecord {
  id: string;
  voice_id: string;
  owner_type: "self" | "explicit_written_permission" | "public_domain" | string;
  rights_holder: string;
  attestation_ok: boolean;
  notes: string;
  attested_at: number;
}

export interface VoiceEngineProfile {
  id: string;
  voice_identity_id: string;
  recording_id: string | null;
  engine_id: string;
  profile_format: string;
  status: "ready" | "not_generated" | "generating" | "failed" | string;
  profile_cached: boolean;
  error_message: string | null;
  created_at: number;
  updated_at: number;
}

export interface VoiceProfile {
  id: string;
  voice_identity_id?: string;
  name: string;
  description: string;
  origin: string;
  model_id: string;
  available_engines?: string[];
  engine_profiles?: VoiceEngineProfile[];
  language: string;
  gender: string;
  age_group: string;
  style_tags: string[];
  speaker_tag: string | null;
  is_favorite: boolean;
  last_used_at: number | null;
  use_count: number;
  has_reference: boolean;
  preview_url: string | null;
  primary_recording: VoiceRecordingSummary | null;
  consent: VoiceConsentRecord | null;
  created_at: number;
  updated_at: number;
}

export interface CharacterSettings {
  temperature?: number;
  top_p?: number;
  top_k?: number;
  max_new_frames?: number;
}

export interface CharacterProfile {
  id: string;
  name: string;
  description: string;
  voice_profile_id: string | null;
  linked_voice: {
    id: string;
    voice_identity_id?: string;
    name: string;
    origin: string;
    model_id?: string;
    available_engines?: string[];
    has_reference: boolean;
  } | null;
  language: string;
  default_instructions: string;
  settings: CharacterSettings;
  avatar_color: string;
  avatar_url: string | null;
  created_at: number;
  updated_at: number;
}

export interface JobProgress {
  stage?: string;
  frame?: number;
  max_frames?: number;
  prompt_rows?: number;
  elapsed_s?: number;
}

export interface JobRecord {
  id: string;
  status: string;
  model_id: string;
  voice_id: string | null;
  character_id: string | null;
  language?: string;
  input_text: string;
  seed?: number | null;
  max_new_frames?: number;
  temperature?: number;
  top_p?: number;
  wav_path?: string | null;
  wav_sha256?: string | null;
  sample_rate?: number | null;
  duration_s?: number | null;
  generated_frames?: number | null;
  natural_eos?: boolean | null;
  total_e2e_s?: number | null;
  error_code?: string | null;
  error_message?: string | null;
  progress?: JobProgress | null;
  result?: Record<string, unknown> | null;
  error?: { code: string; message: string; retryable?: boolean } | null;
  created_at?: number;
  updated_at?: number;
}

export interface DesktopBackendStatus {
  mode: "embedded" | "external" | "browser";
  bind_url: string;
  owns_backend: boolean;
  startup_error: string | null;
}

export interface ModelDownloadState {
  model_id: string;
  source_repo: string;
  revision: string;
  target_dir: string;
  status: "idle" | "downloading" | "paused" | "completed" | "failed" | "cancelled" | string;
  installed: boolean;
  active: boolean;
  can_resume: boolean;
  has_partial_files: boolean;
  downloaded_bytes: number;
  total_bytes: number;
  progress_pct: number;
  files_done: number;
  files_total: number;
  current_file: string;
  speed_bps: number;
  eta_seconds: number | null;
  error_message: string | null;
  updated_at: number;
}

export interface ModelDownloadsResponse {
  downloads: ModelDownloadState[];
  disk_free_bytes: number;
}

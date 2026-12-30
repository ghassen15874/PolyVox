import type {
  CharacterProfile,
  CharacterSettings,
  DesktopBackendStatus,
  HealthResponse,
  JobRecord,
  ModelDownloadsResponse,
  ModelInfo,
  VoiceProfile,
} from "./types";

export const API_BASE = "http://127.0.0.1:8765";

export class ApiClientError extends Error {
  status: number;
  code: string;
  retryable: boolean;

  constructor(status: number, code: string, message: string, retryable = false) {
    super(message);
    this.status = status;
    this.code = code;
    this.retryable = retryable;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let resp: Response;
  try {
    resp = await fetch(`${API_BASE}${path}`, init);
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new ApiClientError(0, "network_unreachable", `API at ${API_BASE} is unreachable (${detail})`, true);
  }

  const text = await resp.text();
  let parsed: unknown = null;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    parsed = null;
  }

  if (!resp.ok) {
    const errObj =
      parsed && typeof parsed === "object" && "error" in parsed
        ? (parsed as { error: { code?: string; message?: string; retryable?: boolean } }).error
        : null;
    throw new ApiClientError(
      resp.status,
      errObj?.code ?? `http_${resp.status}`,
      errObj?.message ?? (text || `Request failed with HTTP ${resp.status}`),
      Boolean(errObj?.retryable),
    );
  }

  return parsed as T;
}

export async function getDesktopBackendStatus(): Promise<DesktopBackendStatus> {
  try {
    const tauriWindow = window as unknown as { __TAURI_INTERNALS__?: unknown };
    if (!tauriWindow.__TAURI_INTERNALS__) {
      return { mode: "browser", bind_url: API_BASE, owns_backend: false, startup_error: null };
    }
    const { invoke } = await import("@tauri-apps/api/core");
    return await invoke<DesktopBackendStatus>("get_backend_status");
  } catch {
    return { mode: "browser", bind_url: API_BASE, owns_backend: false, startup_error: null };
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export async function fetchModels(): Promise<ModelInfo[]> {
  const res = await requestJson<{ models: ModelInfo[] }>("/v1/models");
  return res.models ?? [];
}

export async function selectModel(model_id: string): Promise<{ active_model_id: string; worker_pid: number }> {
  return requestJson<{ active_model_id: string; worker_pid: number }>("/v1/models/select", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_id }),
  });
}

export async function fetchModelDownloads(): Promise<ModelDownloadsResponse> {
  return requestJson<ModelDownloadsResponse>("/v1/models/downloads");
}

export async function startModelDownload(
  modelId: string,
  opts?: { source_repo?: string; revision?: string; hf_token?: string },
): Promise<unknown> {
  return requestJson(`/v1/models/${encodeURIComponent(modelId)}/download`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(opts ?? {}),
  });
}

export async function pauseModelDownload(modelId: string): Promise<unknown> {
  return requestJson(`/v1/models/${encodeURIComponent(modelId)}/download/pause`, {
    method: "POST",
  });
}

export async function resumeModelDownload(
  modelId: string,
  opts?: { source_repo?: string; revision?: string; hf_token?: string },
): Promise<unknown> {
  return requestJson(`/v1/models/${encodeURIComponent(modelId)}/download/resume`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(opts ?? {}),
  });
}

export async function cancelModelDownload(modelId: string): Promise<unknown> {
  return requestJson(`/v1/models/${encodeURIComponent(modelId)}/download/cancel`, {
    method: "POST",
  });
}

export async function uninstallModelFiles(modelId: string): Promise<unknown> {
  return requestJson(`/v1/models/${encodeURIComponent(modelId)}/files`, {
    method: "DELETE",
  });
}

export async function fetchVoices(filters?: {
  model_id?: string;
  q?: string;
  origin?: string;
  language?: string;
  gender?: string;
  favorite?: boolean;
}): Promise<VoiceProfile[]> {
  const qs = new URLSearchParams();
  if (filters?.model_id) qs.set("model_id", filters.model_id);
  if (filters?.q) qs.set("q", filters.q);
  if (filters?.origin) qs.set("origin", filters.origin);
  if (filters?.language) qs.set("language", filters.language);
  if (filters?.gender) qs.set("gender", filters.gender);
  if (filters?.favorite !== undefined) qs.set("favorite", String(filters.favorite));
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  const res = await requestJson<{ voices: VoiceProfile[] }>(`/v1/voices${suffix}`);
  return res.voices ?? [];
}

export async function patchVoice(
  id: string,
  patch: Partial<{
    name: string;
    description: string;
    language: string;
    gender: string;
    age_group: string;
    style_tags: string[];
    is_favorite: boolean;
    speaker_tag: string | null;
  }>,
): Promise<VoiceProfile> {
  return requestJson<VoiceProfile>(`/v1/voices/${encodeURIComponent(id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export async function deleteVoice(id: string): Promise<void> {
  await requestJson(`/v1/voices/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export async function cloneVoice(formData: FormData): Promise<VoiceProfile> {
  return requestJson<VoiceProfile>("/v1/audio/voice-clone", {
    method: "POST",
    body: formData,
  });
}

export async function generateVoiceEngineProfile(
  voiceId: string,
  engineId: string,
  force = false,
): Promise<{ reused: boolean; voice: VoiceProfile; engine_profile: import("./types").VoiceEngineProfile | null }> {
  const qs = force ? "?force=true" : "";
  return requestJson(`/v1/voices/${encodeURIComponent(voiceId)}/engines/${encodeURIComponent(engineId)}/generate${qs}`, {
    method: "POST",
  });
}

export async function revokeVoiceConsent(voiceId: string): Promise<{ revoked: boolean; voice: VoiceProfile }> {
  return requestJson(`/v1/voices/${encodeURIComponent(voiceId)}/consent`, {
    method: "DELETE",
  });
}

export function voicePreviewUrl(id: string): string {
  return `${API_BASE}/v1/voices/${encodeURIComponent(id)}/preview`;
}

export async function fetchCharacters(filters?: { q?: string }): Promise<CharacterProfile[]> {
  const qs = new URLSearchParams();
  if (filters?.q) qs.set("q", filters.q);
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  const res = await requestJson<{ characters: CharacterProfile[] }>(`/v1/characters${suffix}`);
  return res.characters ?? [];
}

export async function createCharacter(payload: {
  name: string;
  description: string;
  voice_profile_id: string | null;
  language: string;
  default_instructions: string;
  settings: CharacterSettings;
  avatar_color: string;
}): Promise<CharacterProfile> {
  return requestJson<CharacterProfile>("/v1/characters", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function patchCharacter(
  id: string,
  payload: Partial<{
    name: string;
    description: string;
    voice_profile_id: string | null;
    language: string;
    default_instructions: string;
    settings: CharacterSettings;
    avatar_color: string;
  }>,
): Promise<CharacterProfile> {
  return requestJson<CharacterProfile>(`/v1/characters/${encodeURIComponent(id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function deleteCharacter(id: string): Promise<void> {
  await requestJson(`/v1/characters/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export async function uploadCharacterAvatar(id: string, file: File): Promise<CharacterProfile> {
  const fd = new FormData();
  fd.append("image_file", file);
  return requestJson<CharacterProfile>(`/v1/characters/${encodeURIComponent(id)}/avatar`, {
    method: "POST",
    body: fd,
  });
}

export async function deleteCharacterAvatar(id: string): Promise<CharacterProfile> {
  return requestJson<CharacterProfile>(`/v1/characters/${encodeURIComponent(id)}/avatar`, {
    method: "DELETE",
  });
}

export function characterAvatarUrl(character: { avatar_url?: string | null } | null | undefined): string | null {
  if (!character?.avatar_url) return null;
  if (character.avatar_url.startsWith("http")) return character.avatar_url;
  return `${API_BASE}${character.avatar_url}`;
}

export async function fetchRecentJobs(limit = 20): Promise<JobRecord[]> {
  const res = await requestJson<{ jobs: JobRecord[] }>(`/v1/jobs?limit=${limit}`);
  return res.jobs ?? [];
}

export async function submitSpeechAsync(payload: {
  model?: string;
  input: string;
  voice_id?: string | null;
  character_id?: string | null;
  apply_character_defaults?: boolean;
  language?: string | null;
  temperature?: number | null;
  top_k?: number | null;
  top_p?: number | null;
  max_new_frames?: number | null;
  seed?: number | null;
  auto_fallback?: boolean;
}): Promise<{ job_id: string; status: string }> {
  return requestJson<{ job_id: string; status: string }>("/v1/audio/speech", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      async: true,
      response_format: "wav",
      ...payload,
      model: payload.model ?? "moss-tts-v1.5",
    }),
  });
}

export async function fetchJob(id: string): Promise<JobRecord> {
  return requestJson<JobRecord>(`/v1/jobs/${encodeURIComponent(id)}`);
}

export async function cancelJob(id: string): Promise<{ cancelled: boolean; status: string }> {
  return requestJson<{ cancelled: boolean; status: string }>(`/v1/jobs/${encodeURIComponent(id)}/cancel`, {
    method: "POST",
  });
}

export function jobAudioUrl(id: string): string {
  return `${API_BASE}/v1/jobs/${encodeURIComponent(id)}/audio`;
}

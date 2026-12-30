<script lang="ts">
  import { SUPPORTED_UI_LOCALES, type TranslationKeys, type UiLocale } from "../lib/i18n";
  import type { DesktopBackendStatus, HealthResponse, ModelInfo } from "../lib/types";
  import StitchIcon from "./StitchIcon.svelte";

  let {
    t,
    locale,
    onChangeLocale,
    health,
    models,
    voicesCount = 0,
    backendStatus,
    onRunDiagnostics,
  }: {
    t: TranslationKeys;
    locale: UiLocale;
    onChangeLocale: (next: UiLocale) => void;
    health: HealthResponse | null;
    models: ModelInfo[];
    voicesCount?: number;
    backendStatus: DesktopBackendStatus | null;
    onRunDiagnostics: () => Promise<void>;
  } = $props();

  let runningDiag = $state(false);
  let diagLogs = $state<string[]>([]);

  let activeModel = $derived(models.find((m) => m.active) ?? null);
  let defaultModel = $derived(models.find((m) => m.default) ?? models[0] ?? null);
  let wh = $derived(health?.worker_health ?? null);
  let liveGpuUsed = $derived(health?.gpu_live?.used_mib ?? wh?.cuda_allocated_mib ?? 0);

  async function handleRunDiagnostics() {
    runningDiag = true;
    const stamp = new Date().toLocaleTimeString();
    try {
      await onRunDiagnostics();
      diagLogs = [
        `[${stamp}] /health -> status=${health?.status ?? "unknown"}, worker_alive=${health?.worker_alive ?? false}, mem_avail=${Math.round(health?.memory.mem_available_mib ?? 0)} MiB, pswpout=${health?.memory.pswpout_pages ?? 0}`,
        `[${stamp}] gpu -> name=${health?.host?.gpu_name ?? wh?.gpu_name ?? "none"}, live_used=${liveGpuUsed.toFixed(0)} MiB, worker_alloc=${(wh?.cuda_allocated_mib ?? 0).toFixed(1)} MiB, worker_reserved=${(wh?.cuda_reserved_mib ?? 0).toFixed(1)} MiB, cache_cap=${wh?.cache_cap ?? "N/A"}`,
        ...diagLogs.slice(0, 12),
      ];
    } finally {
      runningDiag = false;
    }
  }
</script>

<div class="flex flex-col gap-gutter-xl max-w-[1120px]">
  <!-- Local Inference API Card (Stitch settings/code.html) -->
  <section class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-xl">
    <div class="flex flex-wrap items-start justify-between gap-gutter-md mb-gutter-lg">
      <div>
        <h2 class="font-headline text-headline-md text-on-surface">Local Inference API</h2>
        <p class="font-body text-body-md text-on-surface-variant mt-1">
          Loopback-only Axum daemon + persistent Python JSONL worker (`127.0.0.1:8765`).
        </p>
      </div>
      <div class="flex items-center gap-gutter-sm">
        <span
          class={`inline-flex items-center gap-1.5 px-3 py-1 rounded-sm font-label text-label-md ${
            health
              ? "bg-success-container text-on-success-container"
              : "bg-error-container text-on-error-container"
          }`}
        >
          <span class="w-2 h-2 rounded-full bg-current"></span>
          {health ? t.engineReady : t.engineOffline}
        </span>
        <button
          type="button"
          onclick={handleRunDiagnostics}
          disabled={runningDiag}
          class="inline-flex items-center gap-gutter-xs px-4 py-1.5 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-lg transition-colors disabled:opacity-60"
        >
          <StitchIcon name="stethoscope" class="w-4 h-4" />
          <span>{runningDiag ? "Checking..." : "Run Diagnostics"}</span>
        </button>
      </div>
    </div>

    <div class="grid grid-cols-1 md:grid-cols-4 gap-gutter-md">
      <div class="bg-surface-container rounded p-gutter-md border border-outline-variant/60">
        <div class="font-label text-label-sm text-on-surface-variant uppercase">Bind Address</div>
        <div class="font-mono text-label-lg text-on-surface mt-1">
          {backendStatus?.bind_url ?? "http://127.0.0.1:8765"}
        </div>
      </div>
      <div class="bg-surface-container rounded p-gutter-md border border-outline-variant/60">
        <div class="font-label text-label-sm text-on-surface-variant uppercase">Lifecycle Mode</div>
        <div class="font-mono text-label-lg text-on-surface mt-1">
          {backendStatus?.mode ?? "external"} ({backendStatus?.owns_backend ? "owned" : "attached"})
        </div>
      </div>
      <div class="bg-surface-container rounded p-gutter-md border border-outline-variant/60">
        <div class="font-label text-label-sm text-on-surface-variant uppercase">Worker PID</div>
        <div class="font-mono text-label-lg text-on-surface mt-1">
          {health?.worker_pid ?? "—"} ({health?.worker_alive ? "alive" : "idle"})
        </div>
      </div>
      <div class="bg-surface-container rounded p-gutter-md border border-outline-variant/60">
        <div class="font-label text-label-sm text-on-surface-variant uppercase">Host RAM Free</div>
        <div class="font-mono text-label-lg text-on-surface mt-1">
          {health ? `${Math.round(health.memory.mem_available_mib)} / ${Math.round(health.memory.mem_total_mib)} MiB` : "—"}
        </div>
      </div>
    </div>
  </section>

  <!-- Installed Model Card -->
  <section class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-xl">
    <div class="flex flex-wrap items-center justify-between gap-gutter-md mb-gutter-md">
      <div>
        <h3 class="font-headline text-title-lg text-on-surface">Active Model</h3>
        <p class="font-body text-body-md text-on-surface-variant mt-0.5">
          {activeModel?.display_name ?? "No engine currently loaded on GPU (Default: drama-3)"}
        </p>
      </div>
      <span class="px-2.5 py-1 rounded-sm bg-secondary-container text-on-secondary-container font-mono text-label-md">
        {activeModel?.id ?? "Standby"}
      </span>
    </div>

    <div class="grid grid-cols-2 md:grid-cols-4 gap-gutter-md">
      <div class="bg-surface-container rounded p-gutter-md border border-outline-variant/60">
        <div class="font-label text-label-sm text-on-surface-variant">Quantization / Runtime</div>
        <div class="font-mono text-label-lg text-on-surface mt-1">
          {activeModel?.quantization ?? "Multi-Engine"} ({activeModel?.runtime_config ?? "Standby"})
        </div>
      </div>
      <div class="bg-surface-container rounded p-gutter-md border border-outline-variant/60">
        <div class="font-label text-label-sm text-on-surface-variant">Audio Output</div>
        <div class="font-mono text-label-lg text-on-surface mt-1">
          {activeModel?.id === "moss-tts-v1.5" ? "24 kHz Mono WAV" : activeModel ? "44.1 kHz Mono WAV" : "24 / 44.1 kHz Mono WAV"}
        </div>
      </div>
      <div class="bg-surface-container rounded p-gutter-md border border-outline-variant/60">
        <div class="font-label text-label-sm text-on-surface-variant">Disk Footprint</div>
        <div class="font-mono text-label-lg text-on-surface mt-1">
          {activeModel ? `${activeModel.memory.disk_gib} GiB` : defaultModel ? `${defaultModel.memory.disk_gib} GiB (default)` : "—"}
        </div>
      </div>
      <div class="bg-surface-container rounded p-gutter-md border border-outline-variant/60">
        <div class="font-label text-label-sm text-on-surface-variant">Host Compute</div>
        <div class="font-mono text-label-lg text-on-surface mt-1">
          {health?.host ? `${health.host.os}/${health.host.arch} · ${health.host.cpu_cores} cores` : "Local Host"}
        </div>
      </div>
    </div>
  </section>

  <!-- UI Localization & Hardware Preferences -->
  <section class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-xl">
    <h3 class="font-headline text-title-lg text-on-surface mb-gutter-md">Interface & Hardware Preferences</h3>
    <div class="grid grid-cols-1 md:grid-cols-3 gap-gutter-lg">
      <div>
        <label class="block font-label text-label-md text-on-surface mb-1.5" for="settings-ui-locale">
          {t.uiLanguage}
        </label>
        <select
          id="settings-ui-locale"
          value={locale}
          onchange={(e) => onChangeLocale((e.currentTarget as HTMLSelectElement).value as UiLocale)}
          class="w-full px-3 py-2 rounded bg-surface-container-lowest border border-outline-variant text-body-md text-on-surface focus:border-primary focus:ring-0"
        >
          {#each SUPPORTED_UI_LOCALES as item}
            <option value={item.code}>{item.nativeName} ({item.name} • {item.dir.toUpperCase()})</option>
          {/each}
        </select>
        <p class="font-body text-body-sm text-on-surface-variant mt-1.5">{t.uiLanguageNote}</p>
      </div>

      <div>
        <div class="block font-label text-label-md text-on-surface mb-1.5">GPU Device &amp; Runtime</div>
        <div class="px-3 py-2 rounded bg-surface-container border border-outline-variant/70 font-mono text-label-lg text-on-surface truncate">
          {health?.host?.has_cuda ? `${health.host.gpu_name ?? "CUDA GPU"} (${Math.round(liveGpuUsed)} / ${Math.round(health.host.gpu_total_mib)} MiB)` : (wh?.gpu_name ?? "No CUDA Device")}
        </div>
        <p class="font-body text-body-sm text-on-surface-variant mt-1.5">
          Single-GPU serialized queue with clean CUDA memory release between engine switches.
        </p>
      </div>

      <div>
        <div class="block font-label text-label-md text-on-surface mb-1.5">Managed Reference Vault</div>
        <div class="px-3 py-2 rounded bg-surface-container border border-outline-variant/70 font-mono text-label-lg text-on-surface truncate" title={health?.data_dir}>
          {voicesCount} Voices · {health?.data_dir ? `${health.data_dir}/voices` : "data/voices/"}
        </div>
        <p class="font-body text-body-sm text-on-surface-variant mt-1.5">
          Consent-gated reference audio storage; arbitrary paths rejected.
        </p>
      </div>
    </div>
  </section>

  <!-- Backend Diagnostics Log -->
  <section class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-xl">
    <div class="flex items-center justify-between mb-gutter-sm">
      <h3 class="font-headline text-title-md text-on-surface">Backend Diagnostics Log</h3>
      <span class="font-mono text-label-sm text-on-surface-variant">Loopback JSONL</span>
    </div>
    <div class="bg-surface-container-lowest border border-outline-variant rounded p-gutter-md font-mono text-code text-on-surface-variant space-y-1 max-h-48 overflow-y-auto" dir="ltr">
      <div>
        [live] api={backendStatus?.bind_url ?? "http://127.0.0.1:8765"} ({backendStatus?.mode ?? "attached"}) · installed_models={models.filter((m) => m.installed).length}/{models.length} · active={health?.active_model_id ?? "standby"}
      </div>
      {#each diagLogs as line}
        <div>{line}</div>
      {/each}
    </div>
  </section>
</div>

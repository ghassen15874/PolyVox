<script lang="ts">
  import { characterAvatarUrl } from "../lib/api";
  import type { TranslationKeys } from "../lib/i18n";
  import type {
    CharacterProfile,
    DesktopBackendStatus,
    HealthResponse,
    JobRecord,
    ModelInfo,
    VoiceProfile,
  } from "../lib/types";
  import StitchIcon from "./StitchIcon.svelte";

  let {
    t,
    health,
    models,
    voices,
    characters,
    jobs,
    backendStatus,
    apiError,
    onNavigate,
    onSelectVoice,
    onSelectCharacter,
  }: {
    t: TranslationKeys;
    health: HealthResponse | null;
    models: ModelInfo[];
    voices: VoiceProfile[];
    characters: CharacterProfile[];
    jobs: JobRecord[];
    backendStatus: DesktopBackendStatus | null;
    apiError: string | null;
    onNavigate: (tab: string) => void;
    onSelectVoice: (id: string) => void;
    onSelectCharacter: (id: string) => void;
  } = $props();

  let activeModel = $derived(models.find((m) => m.active) ?? null);
  let defaultModel = $derived(models.find((m) => m.default) ?? models[0] ?? null);
  let installedCount = $derived(models.filter((m) => m.installed).length);
  let recentJobs = $derived(jobs.slice(0, 3));

  let recentVoices = $derived.by(() => {
    const lastByVoice: Record<string, number> = {};
    for (const j of jobs) {
      if (j.voice_id && j.created_at) {
        if (!lastByVoice[j.voice_id] || j.created_at > lastByVoice[j.voice_id]) {
          lastByVoice[j.voice_id] = j.created_at;
        }
      }
    }
    return [...voices]
      .sort((a, b) => {
        const ta = Math.max(a.last_used_at ?? 0, lastByVoice[a.id] ?? 0);
        const tb = Math.max(b.last_used_at ?? 0, lastByVoice[b.id] ?? 0);
        if (tb !== ta) return tb - ta;
        if ((b.use_count ?? 0) !== (a.use_count ?? 0)) return (b.use_count ?? 0) - (a.use_count ?? 0);
        return (b.updated_at ?? b.created_at ?? 0) - (a.updated_at ?? a.created_at ?? 0);
      })
      .slice(0, 3);
  });

  let recentCharacters = $derived.by(() => {
    const lastByChar: Record<string, number> = {};
    for (const j of jobs) {
      if (j.character_id && j.created_at) {
        if (!lastByChar[j.character_id] || j.created_at > lastByChar[j.character_id]) {
          lastByChar[j.character_id] = j.created_at;
        }
      }
    }
    return [...characters]
      .sort((a, b) => {
        const ta = Math.max(lastByChar[a.id] ?? 0, a.updated_at ?? a.created_at ?? 0);
        const tb = Math.max(lastByChar[b.id] ?? 0, b.updated_at ?? b.created_at ?? 0);
        return tb - ta;
      })
      .slice(0, 3);
  });

  function resolveJobIdentity(job: JobRecord): string {
    if (job.character_id) {
      const ch = characters.find((c) => c.id === job.character_id);
      if (ch) return ch.name;
    }
    if (job.voice_id) {
      const v = voices.find((item) => item.id === job.voice_id);
      if (v) return v.name;
      return job.voice_id;
    }
    return "Default Speaker 0";
  }

  let liveGpuUsedMib = $derived(health?.gpu_live?.used_mib ?? 0);
  let workerAllocMib = $derived(health?.worker_health?.cuda_allocated_mib ?? 0);
  let reservedMib = $derived(health?.worker_health?.cuda_reserved_mib ?? 0);
  let hostHasCuda = $derived(health?.host?.has_cuda ?? health?.worker_health?.cuda_available ?? false);
  let totalVramMib = $derived(
    (health?.gpu_live?.total_mib ?? 0) > 0
      ? (health?.gpu_live?.total_mib ?? 0)
      : (health?.host?.gpu_total_mib ?? 0) > 0
        ? (health?.host?.gpu_total_mib ?? 0)
        : 0,
  );
  let displayUsedMib = $derived(liveGpuUsedMib > 0 ? liveGpuUsedMib : workerAllocMib);
  let vramPct = $derived(totalVramMib > 0 ? Math.min(100, Math.round((displayUsedMib / totalVramMib) * 100)) : 0);
  let workerExtraPct = $derived(
    totalVramMib > 0
      ? Math.min(Math.max(0, 100 - vramPct), Math.round((Math.max(0, reservedMib - displayUsedMib) / totalVramMib) * 100))
      : 0,
  );

  function statusClass(status: string): string {
    if (status === "completed") return "bg-success-container text-on-success-container";
    if (status === "running") return "bg-secondary-container text-on-secondary-container";
    if (status === "queued") return "bg-warning-container text-on-warning-container";
    if (status === "failed") return "bg-error-container text-on-error-container";
    return "bg-surface-container-highest text-on-surface-variant";
  }

  function statusText(status: string): string {
    if (status === "completed") return t.statusCompleted;
    if (status === "running") return t.statusRunning;
    if (status === "queued") return t.statusQueued;
    if (status === "cancelled") return t.statusCancelled;
    if (status === "failed") return t.statusFailed;
    return status;
  }
</script>

<div class="flex flex-col gap-gutter-xl max-w-[1440px]">
  {#if apiError}
    <div class="bg-error-container/40 border border-error/40 text-on-error-container rounded-md px-gutter-lg py-gutter-md font-body text-body-md">
      <strong>API:</strong> {apiError}
    </div>
  {/if}

  {#if health && !health.memory_pressure_ok}
    <div class="bg-warning-container/40 border border-warning/40 text-on-warning-container rounded-md px-gutter-lg py-gutter-md font-body text-body-md">
      <strong>{t.enginePressure}:</strong> {health.memory_pressure_reason}
    </div>
  {/if}

  <!-- Welcome & Quick Actions (Stitch dashboard/code.html) -->
  <section class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-xl flex flex-wrap items-center justify-between gap-gutter-lg">
    <div>
      <h2 class="font-headline text-headline-lg text-on-surface">{t.welcomeTitle}</h2>
      <p class="font-body text-body-md text-on-surface-variant mt-1">{t.welcomeSubtitle}</p>
    </div>
    <div class="flex flex-wrap items-center gap-gutter-sm">
      <button
        type="button"
        onclick={() => onNavigate("generate")}
        class="inline-flex items-center gap-gutter-xs px-4 py-2 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-lg transition-colors duration-state-change"
      >
        <StitchIcon name="bolt" class="w-[18px] h-[18px]" />
        <span>{t.btnGenerateSpeech}</span>
      </button>
      <button
        type="button"
        onclick={() => onNavigate("clone")}
        class="inline-flex items-center gap-gutter-xs px-4 py-2 rounded bg-surface-container-high text-on-surface border border-outline-variant hover:border-primary font-label text-label-lg transition-colors duration-state-change"
      >
        <StitchIcon name="mic" class="w-[18px] h-[18px]" />
        <span>{t.btnCloneVoice}</span>
      </button>
      <button
        type="button"
        onclick={() => onNavigate("characters")}
        class="inline-flex items-center gap-gutter-xs px-4 py-2 rounded bg-surface-container-high text-on-surface border border-outline-variant hover:border-primary font-label text-label-lg transition-colors duration-state-change"
      >
        <StitchIcon name="person_add" class="w-[18px] h-[18px]" />
        <span>{t.btnCreateCharacter}</span>
      </button>
    </div>
  </section>

  <!-- Engine & GPU Telemetry Row -->
  <section class="grid grid-cols-1 lg:grid-cols-3 gap-gutter-lg items-stretch">
    <article class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-lg flex flex-col justify-between gap-gutter-md">
      <div class="flex items-center justify-between">
        <span class="font-label text-label-md text-outline">{t.activeInferenceModel}</span>
        <StitchIcon name="deployed_code" class="w-5 h-5 text-primary" />
      </div>
      <div>
        <h3 class="font-headline text-headline-md text-on-surface">
          {activeModel?.display_name ?? "No Model Loaded (Standby)"}
        </h3>
        <p class="font-mono text-mono-sm text-on-surface-variant mt-1">
          {#if activeModel}
            {activeModel.quantization ?? "Ready"} · {activeModel.runtime_config ?? "Active"} · {backendStatus?.mode ?? "Local"}
          {:else}
            Default: {defaultModel?.id ?? "drama-3"} · {installedCount}/{models.length || 4} installed · {backendStatus?.mode ?? "Local"}
          {/if}
        </p>
      </div>
      <div class="pt-gutter-sm border-t border-outline-variant flex items-center justify-between">
        <span class="font-mono text-mono-sm {health ? 'text-success' : 'text-error'}">
          {health ? "127.0.0.1:8765 Connected" : "127.0.0.1:8765 Offline"}
        </span>
        <span class="font-mono text-mono-sm text-outline tabular-nums">
          {health?.worker_alive ? `PID ${health.worker_pid}` : "Standby"}
        </span>
      </div>
    </article>

    <article class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-lg flex flex-col justify-between gap-gutter-md lg:col-span-2">
      <div class="flex items-center justify-between">
        <div>
          <h3 class="font-title text-title-md text-on-surface">{t.gpuMemoryAndQueue}</h3>
          <p class="font-mono text-mono-sm text-outline">
            {#if hostHasCuda}
              {health?.host?.gpu_name ?? health?.worker_health?.gpu_name ?? "CUDA GPU"} · {health?.host?.cpu_cores ?? "--"} CPU threads
            {:else}
              No CUDA GPU Detected · {health?.host?.cpu_cores ?? "--"} CPU threads
            {/if}
          </p>
        </div>
        <span class="font-mono text-mono-md text-primary tabular-nums">
          {#if hostHasCuda}
            {displayUsedMib.toFixed(0)} MiB / {totalVramMib.toFixed(0)} MiB ({vramPct}%)
          {:else}
            CPU Mode (0 MiB VRAM)
          {/if}
        </span>
      </div>

      <div class="flex flex-col gap-gutter-sm">
        <div class="w-full h-3 rounded bg-surface-container-lowest border border-outline-variant overflow-hidden flex">
          <div class="h-full bg-accent transition-all" style="width: {hostHasCuda ? vramPct : 0}%;"></div>
          <div
            class="h-full bg-tertiary transition-all"
            style="width: {workerExtraPct}%;"
          ></div>
        </div>
        <div class="flex flex-wrap items-center justify-between gap-gutter-md">
          <div class="flex items-center gap-gutter-lg">
            <span class="inline-flex items-center gap-1.5 font-mono text-mono-sm text-on-surface-variant">
              <span class="w-2 h-2 rounded-xs bg-accent"></span>
              Live GPU Used: {displayUsedMib.toFixed(0)} MiB{#if health?.worker_alive} · Worker PyTorch: {workerAllocMib.toFixed(1)} MiB{/if}
            </span>
            <span class="inline-flex items-center gap-1.5 font-mono text-mono-sm text-on-surface-variant">
              <span class="w-2 h-2 rounded-xs bg-tertiary"></span>
              Host RAM Free: {health ? `${(health.memory.mem_available_mib / 1024).toFixed(2)} GiB` : "--"}
            </span>
          </div>
          <span class="font-mono text-mono-sm text-outline tabular-nums">
            Queue: {health?.gpu_scheduler.active_job_id ? "1 Processing" : "0 Processing"} · {health?.gpu_scheduler.queued_jobs ?? 0} Queued
          </span>
        </div>
      </div>
    </article>
  </section>

  <!-- Recent Activity Grid -->
  <section class="grid grid-cols-1 lg:grid-cols-12 gap-gutter-lg items-start">
    <!-- Recent Generations (6 cols) -->
    <div class="lg:col-span-6 bg-surface-container-low border border-outline-variant rounded-md p-gutter-lg flex flex-col gap-gutter-md">
      <div class="flex items-center justify-between">
        <h3 class="font-title text-title-md text-on-surface">{t.recentGenerations}</h3>
        <button type="button" onclick={() => onNavigate("history")} class="font-label text-label-md text-primary hover:underline">
          {t.viewAll}
        </button>
      </div>
      <div class="flex flex-col gap-gutter-sm">
        {#if recentJobs.length === 0}
          <div class="bg-surface-container-lowest border border-outline-variant rounded p-gutter-md font-body text-body-sm text-outline">
            No synthesis jobs recorded yet. Open Generate Audio to run one.
          </div>
        {:else}
          {#each recentJobs as job (job.id)}
            <div class="bg-surface-container-lowest border border-outline-variant rounded p-gutter-md flex items-center justify-between gap-gutter-md">
              <div class="min-w-0">
                <p dir="auto" class="font-body text-body-md text-on-surface truncate">"{job.input_text}"</p>
                <p class="font-mono text-mono-sm text-outline mt-0.5 tabular-nums truncate">
                  {resolveJobIdentity(job)} · {job.model_id} · {job.duration_s ? `${job.duration_s.toFixed(1)}s` : job.id.slice(0, 12)} · lang:{job.language ?? "auto"}
                </p>
              </div>
              <span class="px-2 py-0.5 rounded-sm font-label text-label-sm shrink-0 {statusClass(job.status)}">
                {statusText(job.status)}
              </span>
            </div>
          {/each}
        {/if}
      </div>
    </div>

    <!-- Recently Used Voices (3 cols) -->
    <div class="lg:col-span-3 bg-surface-container-low border border-outline-variant rounded-md p-gutter-lg flex flex-col gap-gutter-md">
      <div class="flex items-center justify-between">
        <h3 class="font-title text-title-md text-on-surface">{t.recentVoices}</h3>
        <button type="button" onclick={() => onNavigate("voices")} class="font-label text-label-md text-primary hover:underline">
          {t.library}
        </button>
      </div>
      <div class="flex flex-col gap-gutter-sm">
        {#each recentVoices as v (v.id)}
          <button
            type="button"
            onclick={() => onSelectVoice(v.id)}
            class="w-full text-start bg-surface-container-lowest border border-outline-variant hover:border-primary rounded p-gutter-md flex items-center justify-between transition-colors duration-state-change"
          >
            <div class="min-w-0">
              <span class="font-title text-title-sm text-on-surface block truncate">{v.name}</span>
              <span class="font-mono text-mono-sm text-outline">{v.origin} · {v.language}</span>
            </div>
            <StitchIcon name="graphic_eq" class="w-[18px] h-[18px] {v.has_reference ? 'text-tertiary' : 'text-primary'} shrink-0" />
          </button>
        {/each}
      </div>
    </div>

    <!-- Recently Used Characters (3 cols) -->
    <div class="lg:col-span-3 bg-surface-container-low border border-outline-variant rounded-md p-gutter-lg flex flex-col gap-gutter-md">
      <div class="flex items-center justify-between">
        <h3 class="font-title text-title-md text-on-surface">{t.recentCharacters}</h3>
        <button type="button" onclick={() => onNavigate("characters")} class="font-label text-label-md text-primary hover:underline">
          {t.manage}
        </button>
      </div>
      <div class="flex flex-col gap-gutter-sm">
        {#if recentCharacters.length === 0}
          <div class="bg-surface-container-lowest border border-outline-variant rounded p-gutter-md font-body text-body-sm text-outline">
            No characters created yet.
          </div>
        {:else}
          {#each recentCharacters as ch (ch.id)}
            <button
              type="button"
              onclick={() => onSelectCharacter(ch.id)}
              class="w-full text-start bg-surface-container-lowest border border-outline-variant hover:border-primary rounded p-gutter-sm flex items-center gap-gutter-md transition-colors duration-state-change"
            >
              {#if characterAvatarUrl(ch)}
                <img
                  src={characterAvatarUrl(ch)}
                  alt={ch.name}
                  class="w-9 h-9 rounded border border-outline-variant object-cover shrink-0 bg-surface-container-lowest"
                />
              {:else}
                <div
                  class="w-9 h-9 rounded border border-outline-variant flex items-center justify-center font-headline text-title-sm text-white shrink-0"
                  style="background-color: {ch.avatar_color};"
                >
                  {ch.name.slice(0, 2).toUpperCase()}
                </div>
              {/if}
              <div class="min-w-0">
                <span class="font-title text-title-sm text-on-surface block truncate">{ch.name}</span>
                <span class="font-mono text-mono-sm text-outline block truncate">
                  {ch.default_instructions || ch.linked_voice?.name || "Unlinked"}
                </span>
              </div>
            </button>
          {/each}
        {/if}
      </div>
    </div>
  </section>
</div>

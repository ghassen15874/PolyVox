<script lang="ts">
  import { jobAudioUrl } from "../lib/api";
  import type { TranslationKeys } from "../lib/i18n";
  import type { CharacterProfile, JobRecord, VoiceProfile } from "../lib/types";
  import StitchIcon from "./StitchIcon.svelte";

  let {
    t,
    jobs,
    voices,
    characters,
    onRefresh,
    onRegenerateJob,
  }: {
    t: TranslationKeys;
    jobs: JobRecord[];
    voices: VoiceProfile[];
    characters: CharacterProfile[];
    onRefresh: () => Promise<void>;
    onRegenerateJob: (job: JobRecord) => void;
  } = $props();

  let searchQuery = $state("");
  let statusFilter = $state<string>("all");
  let playingJobId = $state<string | null>(null);
  let audioEl: HTMLAudioElement | null = $state(null);

  function resolveIdentityLabel(job: JobRecord): string {
    if (job.character_id) {
      const c = characters.find((x) => x.id === job.character_id);
      if (c) return c.name;
    }
    if (job.voice_id) {
      const v = voices.find((x) => x.id === job.voice_id);
      if (v) return v.name;
    }
    return "Default Speaker 0";
  }

  let filteredJobs = $derived(
    jobs.filter((job) => {
      if (statusFilter !== "all" && job.status !== statusFilter) return false;
      const q = searchQuery.trim().toLowerCase();
      if (!q) return true;
      const identity = resolveIdentityLabel(job).toLowerCase();
      return (
        job.input_text.toLowerCase().includes(q) ||
        identity.includes(q) ||
        (job.language ?? "auto").toLowerCase().includes(q) ||
        job.id.toLowerCase().includes(q)
      );
    }),
  );

  function formatTimestamp(ts?: number): string {
    if (!ts) return "—";
    const ms = ts < 1_000_000_000_000 ? ts * 1000 : ts;
    try {
      return new Date(ms).toLocaleString(undefined, {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return String(ts);
    }
  }

  function statusBadgeClass(status: string): string {
    if (status === "completed") return "bg-success-container text-on-success-container";
    if (status === "running") return "bg-secondary-container text-on-secondary-container";
    if (status === "queued") return "bg-warning-container text-on-warning-container";
    if (status === "failed") return "bg-error-container text-on-error-container";
    return "bg-surface-container-highest text-on-surface-variant";
  }

  function statusLabel(status: string): string {
    if (status === "completed") return t.statusCompleted;
    if (status === "running") return t.statusRunning;
    if (status === "queued") return t.statusQueued;
    if (status === "cancelled") return t.statusCancelled;
    if (status === "failed") return t.statusFailed;
    return status;
  }

  function togglePlay(job: JobRecord) {
    if (job.status !== "completed") return;
    if (playingJobId === job.id && audioEl) {
      audioEl.pause();
      playingJobId = null;
      return;
    }
    playingJobId = job.id;
    if (audioEl) {
      audioEl.src = jobAudioUrl(job.id);
      audioEl.play().catch(() => {
        playingJobId = null;
      });
    }
  }
</script>

<audio bind:this={audioEl} onended={() => (playingJobId = null)} class="hidden"></audio>

<div class="flex flex-col gap-gutter-lg max-w-[1440px]">
  <!-- Search & Status Filter Toolbar (Stitch generation_history/code.html) -->
  <section class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-md flex flex-wrap items-center justify-between gap-gutter-md">
    <div class="flex flex-wrap items-center gap-gutter-sm flex-1 min-w-[260px]">
      <div class="relative flex-1 min-w-[220px] max-w-md">
        <span class="pointer-events-none absolute inset-y-0 start-3 flex items-center text-on-surface-variant">
          <StitchIcon name="search" class="w-4 h-4" />
        </span>
        <input
          type="text"
          bind:value={searchQuery}
          placeholder={t.searchHistoryPlaceholder}
          class="w-full ps-9 pe-3 py-2 rounded bg-surface-container-lowest border border-outline-variant text-body-md text-on-surface placeholder:text-on-surface-variant/60 focus:border-primary focus:ring-0"
        />
      </div>

      <select
        bind:value={statusFilter}
        class="px-3 py-2 rounded bg-surface-container-lowest border border-outline-variant text-label-lg text-on-surface focus:border-primary focus:ring-0"
      >
        <option value="all">All Statuses ({jobs.length})</option>
        <option value="completed">{t.statusCompleted}</option>
        <option value="running">{t.statusRunning}</option>
        <option value="queued">{t.statusQueued}</option>
        <option value="cancelled">{t.statusCancelled}</option>
        <option value="failed">{t.statusFailed}</option>
      </select>
    </div>

    <button
      type="button"
      onclick={onRefresh}
      class="inline-flex items-center gap-gutter-xs px-3 py-2 rounded bg-surface-container-high border border-outline-variant text-label-md text-on-surface hover:border-primary transition-colors duration-state-change"
    >
      <StitchIcon name="refresh" class="w-4 h-4" />
      <span>Refresh</span>
    </button>
  </section>

  <!-- History Table Card -->
  <section class="bg-surface-container-low border border-outline-variant rounded-md overflow-hidden">
    <div class="overflow-x-auto">
      <table class="w-full text-start border-collapse">
        <thead>
          <tr class="bg-surface-container border-b border-outline-variant text-label-sm text-on-surface-variant uppercase tracking-wider">
            <th class="px-gutter-lg py-gutter-sm text-start font-medium">Script Input</th>
            <th class="px-gutter-md py-gutter-sm text-start font-medium">Character / Voice</th>
            <th class="px-gutter-md py-gutter-sm text-start font-medium">Date</th>
            <th class="px-gutter-md py-gutter-sm text-start font-medium">Duration</th>
            <th class="px-gutter-md py-gutter-sm text-start font-medium">Status</th>
            <th class="px-gutter-lg py-gutter-sm text-end font-medium">Actions</th>
          </tr>
        </thead>
        <tbody class="divide-y divide-outline-variant/60">
          {#if filteredJobs.length === 0}
            <tr>
              <td colspan="6" class="px-gutter-lg py-gutter-2xl text-center text-body-md text-on-surface-variant">
                No generation jobs match the current filter.
              </td>
            </tr>
          {:else}
            {#each filteredJobs as job (job.id)}
              <tr class="hover:bg-surface-container/60 transition-colors duration-state-change">
                <td class="px-gutter-lg py-gutter-md max-w-md">
                  <div class="text-body-md text-on-surface line-clamp-2" dir="auto">
                    {job.input_text}
                  </div>
                  <div class="mt-1 flex items-center gap-2 font-mono text-label-sm text-on-surface-variant">
                    <span>{job.id.slice(0, 14)}</span>
                    <span>•</span>
                    <span>lang: {job.language ?? "auto"}</span>
                    {#if job.wav_sha256}
                      <span>•</span>
                      <span>sha256:{job.wav_sha256.slice(0, 8)}</span>
                    {/if}
                  </div>
                </td>
                <td class="px-gutter-md py-gutter-md whitespace-nowrap">
                  <div class="text-label-lg text-on-surface">{resolveIdentityLabel(job)}</div>
                  <div class="font-mono text-label-sm text-on-surface-variant">{job.model_id}</div>
                </td>
                <td class="px-gutter-md py-gutter-md whitespace-nowrap font-mono text-label-md text-on-surface-variant">
                  {formatTimestamp(job.created_at)}
                </td>
                <td class="px-gutter-md py-gutter-md whitespace-nowrap font-mono text-label-md text-on-surface">
                  {#if job.duration_s != null}
                    {job.duration_s.toFixed(2)}s
                    {#if job.total_e2e_s != null}
                      <span class="block text-label-sm text-on-surface-variant">e2e {job.total_e2e_s.toFixed(1)}s</span>
                    {/if}
                  {:else}
                    —
                  {/if}
                </td>
                <td class="px-gutter-md py-gutter-md whitespace-nowrap">
                  <span class={`inline-flex items-center px-2.5 py-0.5 rounded-sm font-label text-label-sm ${statusBadgeClass(job.status)}`}>
                    {statusLabel(job.status)}
                  </span>
                  {#if job.error_message}
                    <div class="text-label-sm text-error max-w-[180px] truncate mt-0.5" title={job.error_message}>
                      {job.error_message}
                    </div>
                  {/if}
                </td>
                <td class="px-gutter-lg py-gutter-md whitespace-nowrap text-end">
                  <div class="inline-flex items-center gap-1.5">
                    {#if job.status === "completed"}
                      <button
                        type="button"
                        onclick={() => togglePlay(job)}
                        title={playingJobId === job.id ? "Pause" : "Play"}
                        class="p-2 rounded bg-surface-container-high border border-outline-variant text-on-surface hover:border-primary transition-colors"
                      >
                        <StitchIcon name={playingJobId === job.id ? "pause" : "play_arrow"} class="w-4 h-4" />
                      </button>
                      <a
                        href={jobAudioUrl(job.id)}
                        download={`drama3_${job.id}.wav`}
                        title={t.downloadWav}
                        class="p-2 rounded bg-surface-container-high border border-outline-variant text-on-surface hover:border-primary transition-colors"
                      >
                        <StitchIcon name="download" class="w-4 h-4" />
                      </a>
                    {/if}
                    <button
                      type="button"
                      onclick={() => onRegenerateJob(job)}
                      title={t.regenerate}
                      class="p-2 rounded bg-surface-container-high border border-outline-variant text-on-surface hover:border-primary transition-colors"
                    >
                      <StitchIcon name="refresh" class="w-4 h-4" />
                    </button>
                  </div>
                </td>
              </tr>
            {/each}
          {/if}
        </tbody>
      </table>
    </div>
  </section>
</div>

<script lang="ts">
  import {
    ApiClientError,
    cancelModelDownload,
    pauseModelDownload,
    resumeModelDownload,
    selectModel,
    startModelDownload,
    uninstallModelFiles,
  } from "../lib/api";
  import type { TranslationKeys } from "../lib/i18n";
  import type { ModelDownloadState, ModelInfo } from "../lib/types";
  import StitchIcon from "./StitchIcon.svelte";

  let {
    t,
    models,
    downloads,
    diskFreeBytes,
    onRefresh,
    onUseModel,
  }: {
    t: TranslationKeys;
    models: ModelInfo[];
    downloads: ModelDownloadState[];
    diskFreeBytes: number;
    onRefresh: () => Promise<void>;
    onUseModel: (modelId: string) => void;
  } = $props();

  let busyId = $state<string | null>(null);
  let errorMsg = $state<string | null>(null);
  let advancedOpen = $state<Record<string, boolean>>({});
  let customRepo = $state<Record<string, string>>({});
  let customRev = $state<Record<string, string>>({});
  let hfToken = $state<string>("");
  let confirmRemoveId = $state<string | null>(null);

  let downloadById = $derived.by(() => {
    const map: Record<string, ModelDownloadState> = {};
    for (const d of downloads) map[d.model_id] = d;
    return map;
  });

  function formatBytes(bytes: number): string {
    if (!bytes || bytes <= 0) return "0 B";
    const gib = bytes / 1024 ** 3;
    if (gib >= 1) return `${gib.toFixed(2)} GiB`;
    const mib = bytes / 1024 ** 2;
    if (mib >= 1) return `${mib.toFixed(1)} MiB`;
    return `${Math.round(bytes / 1024)} KiB`;
  }

  function formatSpeed(bps: number): string {
    if (!bps || bps <= 0) return "—";
    const mb = bps / (1024 * 1024);
    if (mb >= 1) return `${mb.toFixed(1)} MB/s`;
    return `${Math.round(bps / 1024)} KB/s`;
  }

  function formatEta(secs: number | null): string {
    if (secs === null || !Number.isFinite(secs) || secs <= 0) return "—";
    const s = Math.round(secs);
    const m = Math.floor(s / 60);
    const h = Math.floor(m / 60);
    if (h > 0) return `${h}h ${m % 60}m`;
    if (m > 0) return `${m}m ${s % 60}s`;
    return `${s}s`;
  }

  async function runAction(modelId: string, fn: () => Promise<unknown>) {
    errorMsg = null;
    busyId = modelId;
    try {
      await fn();
      await onRefresh();
    } catch (e) {
      errorMsg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
    } finally {
      busyId = null;
    }
  }

  function statusBadge(m: ModelInfo, dl?: ModelDownloadState) {
    if (dl?.active || dl?.status === "downloading") {
      return {
        cls: "bg-secondary-container text-on-secondary-container",
        dot: "bg-primary animate-pulse",
        label: `Downloading ${dl.progress_pct.toFixed(1)}%`,
      };
    }
    if (dl?.status === "paused" || (!m.installed && dl?.has_partial_files)) {
      return {
        cls: "bg-warning-container text-on-warning-container",
        dot: "bg-warning",
        label: dl?.total_bytes ? `Paused (${dl.progress_pct.toFixed(1)}%)` : "Paused (Resumable)",
      };
    }
    if (dl?.status === "failed") {
      return {
        cls: "bg-error-container text-on-error-container",
        dot: "bg-error",
        label: dl.has_partial_files ? "Failed (Resumable)" : "Failed",
      };
    }
    if (m.installed) {
      return {
        cls: "bg-success-container text-on-success-container",
        dot: "bg-success",
        label: t.availableLocally,
      };
    }
    return {
      cls: "bg-surface-container-highest text-on-surface-variant",
      dot: "bg-outline",
      label: "Not Downloaded",
    };
  }
</script>

<div class="flex flex-col gap-gutter-xl max-w-[1280px] w-full mx-auto">
  {#if errorMsg}
    <div class="bg-error-container/40 border border-error/40 text-on-error-container rounded-md px-gutter-lg py-gutter-md font-body text-body-md">
      {errorMsg}
    </div>
  {/if}

  <!-- Summary Header & Optional Hugging Face Token -->
  <section class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-xl flex flex-wrap items-center justify-between gap-gutter-lg">
    <div>
      <h2 class="font-headline text-headline-md text-on-surface">Model Downloads & Storage</h2>
      <p class="font-body text-body-md text-on-surface-variant mt-1">
        Download any speech engine directly from Hugging Face with byte-level HTTP Range Pause, Stop & Resume across restarts.
      </p>
    </div>
    <div class="flex flex-wrap items-center gap-gutter-md">
      <div class="px-3 py-2 rounded bg-surface-container border border-outline-variant/70">
        <div class="font-label text-label-sm text-on-surface-variant">Installed Engines</div>
        <div class="font-mono text-label-lg text-on-surface tabular-nums">
          {models.filter((m) => m.installed).length} / {models.length}
        </div>
      </div>
      <div class="px-3 py-2 rounded bg-surface-container border border-outline-variant/70">
        <div class="font-label text-label-sm text-on-surface-variant">Free Disk Space</div>
        <div class="font-mono text-label-lg text-primary tabular-nums">
          {diskFreeBytes > 0 ? formatBytes(diskFreeBytes) : "—"}
        </div>
      </div>
      <div class="w-56">
        <label class="block font-label text-label-sm text-on-surface-variant mb-1" for="hf-token-input">
          HF Token (Optional)
        </label>
        <input
          id="hf-token-input"
          type="password"
          bind:value={hfToken}
          placeholder="hf_... (optional rate/auth)"
          class="w-full px-2.5 py-1.5 rounded bg-surface-container-lowest border border-outline-variant font-mono text-label-md text-on-surface focus:border-primary focus:outline-none"
        />
      </div>
    </div>
  </section>

  <!-- Per-Engine Model Cards -->
  <section class="grid grid-cols-1 lg:grid-cols-2 gap-gutter-lg">
    {#each models as m (m.id)}
      {@const dl = downloadById[m.id]}
      {@const badge = statusBadge(m, dl)}
      {@const isDownloading = Boolean(dl?.active || dl?.status === "downloading")}
      {@const canResume = Boolean(!isDownloading && !m.installed && (dl?.can_resume || dl?.has_partial_files || dl?.status === "paused" || dl?.status === "failed"))}
      {@const isBusy = busyId === m.id}

      <article class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-xl flex flex-col justify-between gap-gutter-md">
        <div>
          <div class="flex flex-wrap items-start justify-between gap-gutter-sm">
            <div class="min-w-0">
              <div class="flex items-center gap-2">
                <h3 class="font-headline text-title-lg text-on-surface truncate">
                  {m.display_name ?? m.id}
                </h3>
                {#if m.active}
                  <span class="px-2 py-0.5 rounded-sm bg-primary/15 text-primary font-label text-label-sm">
                    {t.activeOnGpu}
                  </span>
                {/if}
              </div>
              <div class="font-mono text-label-sm text-on-surface-variant mt-1">
                {m.id} · {m.quantization ?? "Standard"} · {m.runtime_config ?? ""}
              </div>
            </div>
            <span class={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-sm font-label text-label-sm shrink-0 ${badge.cls}`}>
              <span class={`w-1.5 h-1.5 rounded-full ${badge.dot}`}></span>
              <span>{badge.label}</span>
            </span>
          </div>

          <div class="grid grid-cols-3 gap-gutter-sm mt-gutter-md">
            <div class="bg-surface-container rounded px-3 py-2 border border-outline-variant/60">
              <div class="font-label text-label-sm text-on-surface-variant">Download Size</div>
              <div class="font-mono text-label-md text-on-surface tabular-nums">
                ~{m.memory.disk_gib} GiB
              </div>
            </div>
            <div class="bg-surface-container rounded px-3 py-2 border border-outline-variant/60">
              <div class="font-label text-label-sm text-on-surface-variant">Peak VRAM</div>
              <div class="font-mono text-label-md text-on-surface tabular-nums">
                {Math.round(m.memory.peak_vram_mib)} MiB
              </div>
            </div>
            <div class="bg-surface-container rounded px-3 py-2 border border-outline-variant/60">
              <div class="font-label text-label-sm text-on-surface-variant">License</div>
              <div class="font-mono text-label-sm text-on-surface truncate" title={m.license_name}>
                {m.commercial_allowed === false ? "Research Only" : (m.license_name ?? "Open")}
              </div>
            </div>
          </div>

          <div class="mt-gutter-md px-3 py-2 rounded bg-surface-container-lowest border border-outline-variant/60 font-mono text-label-sm text-on-surface-variant truncate">
            Source: {dl?.source_repo || m.default_source_repo || "Hugging Face"}
          </div>

          <!-- Progress Bar & Telemetry when Downloading / Paused / Failed -->
          {#if isDownloading || canResume || (dl?.downloaded_bytes ?? 0) > 0 && !m.installed}
            <div class="mt-gutter-md p-3 rounded bg-surface-container border border-outline-variant/80 flex flex-col gap-2">
              <div class="flex items-center justify-between font-mono text-label-sm text-on-surface">
                <span class="truncate max-w-[65%]" title={dl?.current_file}>
                  {dl?.current_file || (canResume ? "Paused on disk (HTTP Range ready)" : "Preparing...")}
                </span>
                <span class="tabular-nums text-primary font-medium">
                  {(dl?.progress_pct ?? 0).toFixed(1)}%
                </span>
              </div>
              <div class="w-full h-2 rounded-full bg-surface-container-highest overflow-hidden">
                <div
                  class={`h-full transition-all duration-300 ${isDownloading ? "bg-primary" : canResume ? "bg-warning" : "bg-error"}`}
                  style={`width: ${Math.min(100, Math.max(0, dl?.progress_pct ?? 0))}%`}
                ></div>
              </div>
              <div class="flex flex-wrap items-center justify-between gap-2 font-mono text-label-sm text-on-surface-variant tabular-nums">
                <span>
                  {formatBytes(dl?.downloaded_bytes ?? 0)} / {dl?.total_bytes ? formatBytes(dl.total_bytes) : `~${m.memory.disk_gib} GiB`}
                  {#if dl?.files_total}
                    · {dl.files_done}/{dl.files_total} files
                  {/if}
                </span>
                <span>
                  {#if isDownloading}
                    {formatSpeed(dl?.speed_bps ?? 0)} · ETA {formatEta(dl?.eta_seconds ?? null)}
                  {:else if canResume}
                    Partial data kept safely on disk
                  {/if}
                </span>
              </div>
              {#if dl?.error_message}
                <div class="font-body text-body-sm text-error mt-0.5">
                  {dl.error_message}
                </div>
              {/if}
            </div>
          {/if}

          <!-- Collapsible Custom Repo / Revision -->
          {#if advancedOpen[m.id]}
            <div class="mt-gutter-md p-3 rounded bg-surface-container-lowest border border-outline-variant flex flex-col gap-2">
              <div class="grid grid-cols-1 sm:grid-cols-3 gap-2">
                <div class="sm:col-span-2">
                  <label class="block font-label text-label-sm text-on-surface-variant mb-1" for={`repo-${m.id}`}>
                    Hugging Face Repo Override
                  </label>
                  <input
                    id={`repo-${m.id}`}
                    type="text"
                    bind:value={customRepo[m.id]}
                    placeholder={m.default_source_repo ?? "owner/repo"}
                    class="w-full px-2.5 py-1.5 rounded bg-surface-container border border-outline-variant font-mono text-label-sm text-on-surface focus:border-primary focus:outline-none"
                  />
                </div>
                <div>
                  <label class="block font-label text-label-sm text-on-surface-variant mb-1" for={`rev-${m.id}`}>
                    Revision
                  </label>
                  <input
                    id={`rev-${m.id}`}
                    type="text"
                    bind:value={customRev[m.id]}
                    placeholder="main"
                    class="w-full px-2.5 py-1.5 rounded bg-surface-container border border-outline-variant font-mono text-label-sm text-on-surface focus:border-primary focus:outline-none"
                  />
                </div>
              </div>
            </div>
          {/if}
        </div>

        <!-- Action Buttons Row -->
        <div class="flex flex-wrap items-center justify-between gap-gutter-sm pt-gutter-sm border-t border-outline-variant">
          <div class="flex flex-wrap items-center gap-gutter-sm">
            {#if isDownloading}
              <button
                type="button"
                disabled={isBusy}
                onclick={() => runAction(m.id, () => pauseModelDownload(m.id))}
                class="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded bg-warning-container text-on-warning-container hover:opacity-90 font-label text-label-md transition-opacity disabled:opacity-50"
              >
                <StitchIcon name="pause" class="w-4 h-4" />
                <span>Pause / Stop</span>
              </button>
              <button
                type="button"
                disabled={isBusy}
                onclick={() => runAction(m.id, () => cancelModelDownload(m.id))}
                class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-error hover:border-error font-label text-label-md transition-colors disabled:opacity-50"
              >
                <StitchIcon name="close" class="w-4 h-4" />
                <span>Cancel & Clean</span>
              </button>
            {:else if canResume}
              <button
                type="button"
                disabled={isBusy}
                onclick={() =>
                  runAction(m.id, () =>
                    resumeModelDownload(m.id, {
                      source_repo: customRepo[m.id] || undefined,
                      revision: customRev[m.id] || undefined,
                      hf_token: hfToken || undefined,
                    }),
                  )}
                class="inline-flex items-center gap-1.5 px-4 py-1.5 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-md transition-colors disabled:opacity-50"
              >
                <StitchIcon name="play_arrow" class="w-4 h-4" />
                <span>Resume Download</span>
              </button>
              <button
                type="button"
                disabled={isBusy}
                onclick={() => runAction(m.id, () => cancelModelDownload(m.id))}
                class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-on-surface-variant hover:text-error hover:border-error font-label text-label-md transition-colors disabled:opacity-50"
              >
                <StitchIcon name="delete" class="w-4 h-4" />
                <span>Discard Partial</span>
              </button>
            {:else if !m.installed}
              <button
                type="button"
                disabled={isBusy}
                onclick={() =>
                  runAction(m.id, () =>
                    startModelDownload(m.id, {
                      source_repo: customRepo[m.id] || undefined,
                      revision: customRev[m.id] || undefined,
                      hf_token: hfToken || undefined,
                    }),
                  )}
                class="inline-flex items-center gap-1.5 px-4 py-1.5 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-md transition-colors disabled:opacity-50"
              >
                <StitchIcon name="cloud_download" class="w-4 h-4" />
                <span>Download Model</span>
              </button>
            {:else}
              <button
                type="button"
                disabled={isBusy}
                onclick={() => {
                  onUseModel(m.id);
                }}
                class="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-md transition-colors disabled:opacity-50"
              >
                <StitchIcon name="bolt" class="w-4 h-4" />
                <span>Use in Studio</span>
              </button>
              {#if !m.active}
                <button
                  type="button"
                  disabled={isBusy}
                  onclick={() => runAction(m.id, () => selectModel(m.id))}
                  class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant hover:border-primary text-on-surface font-label text-label-md transition-colors disabled:opacity-50"
                >
                  <span>Load GPU</span>
                </button>
              {/if}
              {#if confirmRemoveId === m.id}
                <button
                  type="button"
                  disabled={isBusy}
                  onclick={() =>
                    runAction(m.id, async () => {
                      await uninstallModelFiles(m.id);
                      confirmRemoveId = null;
                    })}
                  class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-error-container text-on-error-container font-label text-label-md"
                >
                  <span>Confirm Remove</span>
                </button>
                <button
                  type="button"
                  onclick={() => (confirmRemoveId = null)}
                  class="px-2.5 py-1.5 rounded bg-surface-container-high text-on-surface-variant font-label text-label-sm"
                >
                  Keep
                </button>
              {:else}
                <button
                  type="button"
                  disabled={isBusy}
                  onclick={() => (confirmRemoveId = m.id)}
                  class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant hover:border-error text-on-surface-variant hover:text-error font-label text-label-md transition-colors disabled:opacity-50"
                >
                  <StitchIcon name="delete" class="w-4 h-4" />
                  <span>Remove</span>
                </button>
              {/if}
            {/if}
          </div>

          <button
            type="button"
            onclick={() => (advancedOpen = { ...advancedOpen, [m.id]: !advancedOpen[m.id] })}
            class="font-label text-label-sm text-on-surface-variant hover:text-primary px-2 py-1"
          >
            {advancedOpen[m.id] ? "Hide Source" : "Custom Source"}
          </button>
        </div>
      </article>
    {/each}
  </section>
</div>

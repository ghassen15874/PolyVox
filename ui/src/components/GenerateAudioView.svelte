<script lang="ts">
  import { onDestroy } from "svelte";
  import {
    ApiClientError,
    cancelJob,
    characterAvatarUrl,
    fetchJob,
    jobAudioUrl,
    pauseModelDownload,
    resumeModelDownload,
    selectModel,
    startModelDownload,
    submitSpeechAsync,
  } from "../lib/api";
  import type { TranslationKeys } from "../lib/i18n";
  import { detectScriptSummary } from "../lib/languages";
  import type {
    CharacterProfile,
    HealthResponse,
    JobRecord,
    ModelDownloadState,
    ModelInfo,
    VoiceProfile,
  } from "../lib/types";
  import LanguageSelector from "./LanguageSelector.svelte";
  import StitchIcon from "./StitchIcon.svelte";

  let {
    t,
    models = [],
    modelDownloads = [],
    voices,
    characters,
    health,
    preselectedTarget,
    onJobFinished,
    onViewHistory,
    onOpenModels,
  }: {
    t: TranslationKeys;
    models?: ModelInfo[];
    modelDownloads?: ModelDownloadState[];
    voices: VoiceProfile[];
    characters: CharacterProfile[];
    health: HealthResponse | null;
    preselectedTarget: {
      kind?: "voice" | "character";
      mode?: "voice" | "character";
      id: string;
      modelId?: string;
      seedText?: string;
      language?: string;
    } | null;
    onJobFinished: () => Promise<void>;
    onViewHistory: () => void;
    onOpenModels?: () => void;
  } = $props();

  let selectedModel = $state("moss-tts-v1.5");
  let identityMode = $state<"voice" | "character">("voice");
  let selectedVoiceId = $state("builtin_moss_default");
  let selectedCharacterId = $state("");
  let speechLanguage = $state("auto");
  let applyCharDefaults = $state(true);

  let promptText = $state("Hello world!");
  let temperature = $state(0.85);
  let topP = $state(0.9);
  let topK = $state(0);
  let maxNewFrames = $state(400);
  let seed = $state<number | "">(42);
  let autoFallback = $state(true);

  let submitting = $state(false);
  let switchingEngine = $state(false);
  let cancelling = $state(false);
  let errorMsg = $state<string | null>(null);
  let activeJob = $state<JobRecord | null>(null);
  let pollTimer: number | null = null;
  let audioEl = $state<HTMLAudioElement | null>(null);
  let isPlaying = $state(false);

  const TAG_GROUPS = [
    { tag: "[calm] ", accent: true },
    { tag: "[whisper] ", accent: true },
    { tag: "[suspicious] ", accent: true },
    { tag: "[urgent] ", accent: true },
    { tag: "[sigh] ", accent: false },
    { tag: "[هادئ] ", accent: false },
    { tag: "[doucement] ", accent: false },
    { tag: "<|speaker:0|> ", accent: false },
  ];

  $effect(() => {
    if (preselectedTarget) {
      if (
        preselectedTarget.modelId &&
        (preselectedTarget.modelId === "moss-tts-v1.5" ||
          preselectedTarget.modelId === "drama-3" ||
          preselectedTarget.modelId === "fish-s2-pro" ||
          preselectedTarget.modelId === "drama-3-q4" ||
          preselectedTarget.modelId === "fallback-tts")
      ) {
        selectedModel = preselectedTarget.modelId;
      }
      const targetKind = preselectedTarget.kind ?? preselectedTarget.mode;
      if (targetKind === "voice") {
        identityMode = "voice";
        selectedVoiceId = preselectedTarget.id;
      } else if (targetKind === "character") {
        identityMode = "character";
        selectedCharacterId = preselectedTarget.id;
      }
      if (preselectedTarget.seedText !== undefined) {
        promptText = preselectedTarget.seedText;
      }
      if (preselectedTarget.language) {
        speechLanguage = preselectedTarget.language;
      }
    }
  });

  let currentModelInfo = $derived(models.find((m) => m.id === selectedModel) ?? null);
  let currentDownload = $derived(modelDownloads.find((d) => d.model_id === selectedModel) ?? null);
  let hasCuda = $derived(health?.host?.has_cuda ?? health?.worker_health?.cuda_available ?? true);
  let fallbackInstalled = $derived(
    models.some((m) => m.id !== selectedModel && m.installed && (hasCuda || m.id === "fallback-tts")),
  );
  let compatibleVoices = $derived(
    voices.filter((v) =>
      v.available_engines && v.available_engines.length > 0
        ? v.available_engines.includes(selectedModel)
        : v.model_id === selectedModel || v.model_id === "unified",
    ),
  );
  let compatibleCharacters = $derived(
    characters.filter((c) => {
      if (!c.linked_voice) return true;
      if (c.linked_voice.available_engines && c.linked_voice.available_engines.length > 0) {
        return c.linked_voice.available_engines.includes(selectedModel);
      }
      return !c.linked_voice.model_id || c.linked_voice.model_id === selectedModel || c.linked_voice.model_id === "unified";
    }),
  );

  $effect(() => {
    if (compatibleVoices.length > 0 && !compatibleVoices.some((v) => v.id === selectedVoiceId)) {
      selectedVoiceId = compatibleVoices[0].id;
    }
  });

  $effect(() => {
    if (compatibleCharacters.length > 0 && !compatibleCharacters.some((c) => c.id === selectedCharacterId)) {
      selectedCharacterId = compatibleCharacters[0].id;
    }
  });

  let selectedVoice = $derived(compatibleVoices.find((v) => v.id === selectedVoiceId) ?? null);
  let selectedVoiceEngineStatus = $derived(
    selectedVoice?.engine_profiles?.find((ep) => ep.engine_id === selectedModel)?.status ?? null,
  );
  let selectedChar = $derived(compatibleCharacters.find((c) => c.id === selectedCharacterId) ?? null);

  let detectedScript = $derived(detectScriptSummary(promptText));
  let wordCount = $derived(promptText.trim() ? promptText.trim().split(/\s+/).length : 0);
  let tagCount = $derived((promptText.match(/\[[^\]]+\]|<\|speaker:\d+\|>/g) ?? []).length);

  function insertTag(tag: string) {
    if (tag.startsWith("<|speaker:")) {
      const cleaned = promptText.replace(/^<\|speaker:\d+\|>\s*/, "");
      promptText = `${tag}${cleaned}`;
    } else {
      promptText = promptText ? `${tag}${promptText}` : tag;
    }
  }

  function stopPolling() {
    if (pollTimer !== null) {
      window.clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  onDestroy(() => stopPolling());

  async function pollActiveJob(jobId: string) {
    try {
      const rec = await fetchJob(jobId);
      activeJob = rec;
      if (rec.status === "completed" || rec.status === "cancelled" || rec.status === "failed") {
        stopPolling();
        submitting = false;
        cancelling = false;
        if (rec.status === "failed") {
          errorMsg = `${rec.error_code ?? rec.error?.code ?? "error"}: ${rec.error_message ?? rec.error?.message ?? "Synthesis failed"}`;
        }
        await onJobFinished();
      }
    } catch (e) {
      stopPolling();
      submitting = false;
      cancelling = false;
      errorMsg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
    }
  }

  async function runGeneration(ev?: Event) {
    ev?.preventDefault();
    errorMsg = null;
    if (!promptText.trim()) {
      errorMsg = "Please enter speech text.";
      return;
    }
    if (currentModelInfo && !currentModelInfo.installed && !(autoFallback && fallbackInstalled)) {
      errorMsg = `${selectedModel} is not installed locally or its runtime library is missing. Download it from Models or enable Auto-Fallback.`;
      return;
    }
    if (identityMode === "voice" && compatibleVoices.length === 0) {
      errorMsg = t.noCompatibleVoices;
      return;
    }
    if (identityMode === "character" && !selectedChar) {
      errorMsg = "Please select a character compatible with the chosen engine.";
      return;
    }

    stopPolling();
    submitting = true;
    isPlaying = false;
    try {
      const resp = await submitSpeechAsync({
        model: selectedModel,
        input: promptText,
        voice_id: identityMode === "voice" ? selectedVoiceId : null,
        character_id: identityMode === "character" ? selectedCharacterId : null,
        apply_character_defaults: applyCharDefaults,
        language: speechLanguage,
        temperature: identityMode === "character" && applyCharDefaults ? null : Number(temperature),
        top_p: identityMode === "character" && applyCharDefaults ? null : Number(topP),
        top_k: identityMode === "character" && applyCharDefaults ? null : Number(topK),
        max_new_frames: identityMode === "character" && applyCharDefaults ? null : Number(maxNewFrames),
        seed: seed === "" ? null : Number(seed),
        auto_fallback: autoFallback,
      });
      activeJob = await fetchJob(resp.job_id);
      pollTimer = window.setInterval(() => {
        void pollActiveJob(resp.job_id);
      }, 650);
    } catch (e) {
      submitting = false;
      errorMsg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
    }
  }

  async function handleCancel() {
    if (!activeJob) return;
    cancelling = true;
    try {
      await cancelJob(activeJob.id);
      await pollActiveJob(activeJob.id);
    } catch (e) {
      cancelling = false;
      errorMsg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
    }
  }

  function togglePlay() {
    if (!audioEl) return;
    if (audioEl.paused) {
      void audioEl.play();
      isPlaying = true;
    } else {
      audioEl.pause();
      isPlaying = false;
    }
  }

  async function handleSwitchEngine() {
    errorMsg = null;
    switchingEngine = true;
    try {
      await selectModel(selectedModel);
      await onJobFinished();
    } catch (e) {
      errorMsg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
    } finally {
      switchingEngine = false;
    }
  }

  function badgeMeta(status?: string) {
    if (status === "completed") return { cls: "bg-success-container text-on-success-container", dot: "bg-success", label: t.statusCompleted };
    if (status === "running") return { cls: "bg-secondary-container text-on-secondary-container", dot: "bg-primary", label: t.statusRunning };
    if (status === "queued") return { cls: "bg-warning-container text-on-warning-container", dot: "bg-warning", label: t.statusQueued };
    if (status === "cancelled") return { cls: "bg-surface-container-highest text-on-surface-variant", dot: "bg-outline", label: t.statusCancelled };
    if (status === "failed") return { cls: "bg-error-container text-on-error-container", dot: "bg-error", label: t.statusFailed };
    return { cls: "bg-surface-container-high text-on-surface-variant", dot: "bg-outline", label: t.statusReady };
  }

  let badge = $derived(badgeMeta(activeJob?.status));
</script>

<div class="flex flex-col gap-gutter-lg max-w-[1280px] w-full mx-auto">
  {#if errorMsg}
    <div class="bg-error-container/40 border border-error/40 text-on-error-container rounded-md px-gutter-lg py-gutter-md font-body text-body-md">
      {errorMsg}
    </div>
  {/if}

  <!-- Top Control Strip: Model (4 cols) + Target Identity & Language (8 cols) matching Stitch generate_audio/code.html -->
  <section aria-label="Model and voice configuration" class="grid grid-cols-1 lg:grid-cols-12 gap-gutter-lg items-stretch">
    <div class="lg:col-span-4 bg-surface-container-low border border-outline-variant rounded-md p-gutter-lg flex flex-col justify-between gap-gutter-md">
      <div class="flex items-center justify-between gap-2">
        <span class="font-label text-label-md text-outline">{t.inferenceModel}</span>
        <div class="flex items-center gap-1.5">
          {#if switchingEngine}
            <span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-sm bg-warning-container text-on-warning-container font-label text-label-sm">
              Switching GPU...
            </span>
          {:else if health?.active_model_id === selectedModel}
            <span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-sm bg-primary/15 text-primary font-label text-label-sm">
              {t.activeOnGpu}
            </span>
          {:else}
            <button
              type="button"
              onclick={handleSwitchEngine}
              disabled={submitting || currentModelInfo?.installed === false}
              class="inline-flex items-center gap-1 px-2 py-0.5 rounded-sm bg-surface-container-high border border-outline-variant hover:border-primary text-on-surface-variant hover:text-primary font-label text-label-sm disabled:opacity-50"
            >
              Load GPU
            </button>
          {/if}
          {#if currentModelInfo?.installed !== false}
            <span class="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-sm bg-success-container text-on-success-container font-label text-label-sm">
              <span class="w-1.5 h-1.5 rounded-full bg-success" aria-hidden="true"></span>
              <span>{t.availableLocally}</span>
            </span>
          {:else}
            <span class="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-sm bg-error-container text-on-error-container font-label text-label-sm">
              <span class="w-1.5 h-1.5 rounded-full bg-error" aria-hidden="true"></span>
              <span>{t.engineUnavailable}</span>
            </span>
          {/if}
        </div>
      </div>

      <select
        aria-label="Select local speech model"
        bind:value={selectedModel}
        class="w-full rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-title text-title-sm text-on-surface focus:border-primary focus:outline-none"
      >
        {#if models.length === 0}
          <option value="drama-3">Fish Audio Drama 3 FP8 (Local · Comb17)</option>
          <option value="moss-tts-v1.5">MOSS-TTS v1.5 (8B Q4_K_M · GPU FP16 Tok)</option>
          <option value="fish-s2-pro">Fish Audio S2-Pro (Q4_K_M · Native CUDA)</option>
          <option value="drama-3-q4">Fish Audio Drama 3 Q4 (W4A16 G=128 · e6_safe_800)</option>
          <option value="fallback-tts">Universal CPU Fallback (MMS-TTS · VITS)</option>
        {:else}
          {#each models as m (m.id)}
            <option value={m.id}>
              {m.display_name ?? m.id}{m.installed ? "" : " (Not Downloaded)"}
            </option>
          {/each}
        {/if}
      </select>

      {#if currentModelInfo?.commercial_allowed === false || selectedModel === "fish-s2-pro"}
        <div class="px-2.5 py-1 rounded bg-warning-container/60 border border-warning/40 text-on-warning-container font-label text-label-sm">
          {t.nonCommercialBadge}
        </div>
      {/if}

      {#if currentModelInfo && !currentModelInfo.installed}
        <div class="p-2.5 rounded bg-surface-container border border-outline-variant flex flex-col gap-2">
          <div class="flex items-center justify-between gap-2 font-label text-label-sm">
            <span class="text-on-surface">
              {#if currentDownload?.active || currentDownload?.status === "downloading"}
                Downloading {currentDownload.progress_pct.toFixed(1)}%
              {:else if currentDownload?.can_resume || currentDownload?.has_partial_files}
                Paused ({currentDownload?.progress_pct.toFixed(1) ?? "0.0"}%)
              {:else}
                Model not downloaded (~{currentModelInfo.memory.disk_gib} GiB)
              {/if}
            </span>
            <div class="flex items-center gap-1.5">
              {#if currentDownload?.active || currentDownload?.status === "downloading"}
                <button
                  type="button"
                  onclick={async () => { await pauseModelDownload(selectedModel); await onJobFinished(); }}
                  class="px-2 py-0.5 rounded bg-warning-container text-on-warning-container font-label text-label-sm"
                >
                  Pause
                </button>
              {:else if currentDownload?.can_resume || currentDownload?.has_partial_files}
                <button
                  type="button"
                  onclick={async () => { await resumeModelDownload(selectedModel); await onJobFinished(); }}
                  class="px-2 py-0.5 rounded bg-accent text-on-accent font-label text-label-sm"
                >
                  Resume
                </button>
              {:else}
                <button
                  type="button"
                  onclick={async () => { await startModelDownload(selectedModel); await onJobFinished(); }}
                  class="px-2 py-0.5 rounded bg-accent text-on-accent font-label text-label-sm"
                >
                  Download
                </button>
              {/if}
              {#if onOpenModels}
                <button
                  type="button"
                  onclick={onOpenModels}
                  class="px-2 py-0.5 rounded bg-surface-container-high border border-outline-variant text-on-surface-variant hover:text-primary font-label text-label-sm"
                >
                  Models
                </button>
              {/if}
            </div>
          </div>
          {#if currentDownload?.active || currentDownload?.has_partial_files}
            <div class="w-full h-1.5 rounded-full bg-surface-container-highest overflow-hidden">
              <div class="h-full bg-primary transition-all" style={`width: ${currentDownload?.progress_pct ?? 0}%`}></div>
            </div>
          {/if}
        </div>
      {/if}

      <div class="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-outline-variant">
        <span class="font-mono text-mono-sm text-on-surface-variant">
          {currentModelInfo?.quantization ??
            (selectedModel === "drama-3-q4"
              ? "W4A16 (GPTQ G=128)"
              : selectedModel === "moss-tts-v1.5"
              ? "Q4_K_M + FP16 Tok"
              : selectedModel === "fish-s2-pro"
                ? "GGUF Q4_K_M"
                : selectedModel === "fallback-tts"
                  ? "FP32 VITS (CPU)"
                  : "FP8 E4M3 / BF16")} ·
          {currentModelInfo?.runtime_config ??
            (selectedModel === "drama-3-q4"
              ? "e6_safe_800"
              : selectedModel === "moss-tts-v1.5"
                ? "combo24"
                : selectedModel === "fish-s2-pro"
                  ? "36L CUDA"
                  : selectedModel === "fallback-tts"
                    ? "CPU Portable"
                    : "Comb17")} ·
          Peak {Math.round(currentModelInfo?.memory.peak_vram_mib ?? 0)} MiB
        </span>
        <span class="font-mono text-mono-sm text-primary">
          {models.filter((m) => m.installed).length || 1} installed
        </span>
      </div>
    </div>

    <div class="lg:col-span-8 bg-surface-container-low border border-outline-variant rounded-md p-gutter-lg flex flex-col justify-between gap-gutter-md">
      <div class="flex flex-wrap items-center justify-between gap-gutter-md">
        <div class="flex items-center gap-gutter-md">
          <span class="font-label text-label-md text-outline">{t.targetIdentity}</span>
          <div role="tablist" class="inline-flex items-center gap-1 p-1 rounded bg-surface-container-lowest border border-outline-variant">
            <button
              type="button"
              role="tab"
              aria-selected={identityMode === "voice"}
              onclick={() => { identityMode = "voice"; }}
              class="px-3 py-1 rounded-sm font-label text-label-md transition-colors duration-state-change {identityMode === 'voice' ? 'bg-surface-container-high text-on-surface' : 'text-outline hover:text-on-surface'}"
            >
              {t.voiceIdentity}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={identityMode === "character"}
              onclick={() => { identityMode = "character"; }}
              class="px-3 py-1 rounded-sm font-label text-label-md transition-colors duration-state-change {identityMode === 'character' ? 'bg-surface-container-high text-on-surface' : 'text-outline hover:text-on-surface'}"
            >
              {t.characterProfile}
            </button>
          </div>
        </div>

        <div class="w-64">
          <LanguageSelector
            bind:value={speechLanguage}
            detectedHint={`Detected: ${detectedScript}`}
            label={t.speechLanguage}
            searchPlaceholder={t.searchLanguages}
          />
        </div>
      </div>

      {#if identityMode === "voice"}
        <div class="flex items-center justify-between gap-gutter-lg bg-surface-container-lowest border border-outline-variant rounded p-gutter-md">
          <div class="flex items-center gap-gutter-md min-w-0">
            <div class="w-11 h-11 rounded bg-secondary-container text-on-secondary-container flex items-center justify-center shrink-0">
              <StitchIcon name="graphic_eq" class="w-[22px] h-[22px]" />
            </div>
            <div class="min-w-0">
              <div class="flex items-center gap-gutter-sm">
                <span class="font-title text-title-md text-on-surface truncate">{selectedVoice?.name ?? "Drama 3 Default"}</span>
                <span class="px-2 py-0.5 rounded-sm bg-secondary-container text-on-secondary-container font-label text-label-sm">
                  {selectedVoice?.origin ?? "builtin"}
                </span>
                {#if selectedVoice?.has_reference}
                  <span class="px-2 py-0.5 rounded-sm font-label text-label-sm {selectedVoice.consent?.attestation_ok ? 'bg-success-container text-on-success-container' : 'bg-error-container text-on-error-container'}">
                    {selectedVoice.consent?.attestation_ok ? `Consent: ${selectedVoice.consent.owner_type}` : "Unconsented"}
                  </span>
                {/if}
                {#if selectedVoice?.origin === "cloned" && selectedVoiceEngineStatus}
                  <span class="px-2 py-0.5 rounded-sm font-label text-label-sm {selectedVoiceEngineStatus === 'ready' ? 'bg-success-container text-on-success-container' : 'bg-surface-container-highest text-on-surface-variant'}">
                    {selectedModel}: {selectedVoiceEngineStatus === "ready" ? "Ready" : selectedVoiceEngineStatus === "generating" ? "Generating" : selectedVoiceEngineStatus === "failed" ? "Failed (will retry)" : "Auto-generate on synth"}
                  </span>
                {/if}
              </div>
              <p class="font-mono text-mono-sm text-outline mt-0.5 truncate">
                lang:{selectedVoice?.language ?? "auto"} · {selectedVoice?.style_tags.join(", ") || "multilingual"}
              </p>
            </div>
          </div>

          <select
            bind:value={selectedVoiceId}
            aria-label="Select voice identity"
            class="w-64 shrink-0 rounded bg-surface-container-high border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface focus:border-primary focus:outline-none"
          >
            {#if compatibleVoices.length === 0}
              <option value="">{t.noCompatibleVoices}</option>
            {:else}
              {#each compatibleVoices as v (v.id)}
                <option value={v.id}>{v.name} ({v.origin})</option>
              {/each}
            {/if}
          </select>
        </div>
      {:else}
        <div class="flex items-center justify-between gap-gutter-lg bg-surface-container-lowest border border-outline-variant rounded p-gutter-md">
          <div class="flex items-center gap-gutter-md min-w-0">
            {#if characterAvatarUrl(selectedChar)}
              <img
                src={characterAvatarUrl(selectedChar)}
                alt={selectedChar?.name ?? "Character"}
                class="w-11 h-11 rounded border border-outline-variant object-cover shrink-0 bg-surface-container-lowest"
              />
            {:else}
              <div
                class="w-11 h-11 rounded border border-outline-variant flex items-center justify-center font-headline text-title-md text-white shrink-0"
                style="background-color: {selectedChar?.avatar_color ?? '#603CE2'};"
              >
                {(selectedChar?.name ?? "CH").slice(0, 2).toUpperCase()}
              </div>
            {/if}
            <div class="min-w-0">
              <div class="flex items-center gap-gutter-sm">
                <span class="font-title text-title-md text-on-surface truncate">{selectedChar?.name ?? "No Character"}</span>
                {#if selectedChar?.default_instructions}
                  <span class="px-2 py-0.5 rounded-sm bg-surface-container-high text-on-surface-variant font-label text-label-sm">
                    {selectedChar.default_instructions}
                  </span>
                {/if}
              </div>
              <p class="font-mono text-mono-sm text-primary mt-0.5 truncate">
                Linked Voice: {selectedChar?.linked_voice?.name ?? "Unlinked"}
              </p>
            </div>
          </div>

          <select
            bind:value={selectedCharacterId}
            aria-label="Select character profile"
            class="w-64 shrink-0 rounded bg-surface-container-high border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface focus:border-primary focus:outline-none"
          >
            {#if compatibleCharacters.length === 0}
              <option value="">No compatible characters for {selectedModel}</option>
            {:else}
              {#each compatibleCharacters as c (c.id)}
                <option value={c.id}>{c.name} ({c.linked_voice?.name ?? "unlinked"})</option>
              {/each}
            {/if}
          </select>
        </div>
      {/if}
    </div>
  </section>

  <!-- Main Workspace Grid: 8 cols Text Editor + 4 cols Job & Settings -->
  <div class="grid grid-cols-1 lg:grid-cols-12 gap-gutter-lg items-start">
    <section aria-label="Speech text editor" class="lg:col-span-8 bg-surface-container-low border border-outline-variant rounded-md flex flex-col">
      <div class="px-gutter-lg py-gutter-md border-b border-outline-variant flex flex-wrap items-center justify-between gap-gutter-sm bg-surface-container rounded-t-md">
        <div class="flex flex-wrap items-center gap-1.5">
          <span class="font-label text-label-sm text-outline me-1">{t.insertTag}</span>
          {#each TAG_GROUPS as item}
            <button
              type="button"
              onclick={() => insertTag(item.tag)}
              class="px-2 py-1 rounded-sm bg-surface-container-high border border-outline-variant font-mono text-mono-sm transition-colors duration-state-change {item.accent ? 'text-primary hover:border-primary' : 'text-tertiary hover:border-tertiary'}"
            >
              {item.tag.trim()}
            </button>
          {/each}
        </div>
        <button type="button" onclick={() => { promptText = ""; }} class="font-label text-label-sm text-outline hover:text-on-surface">
          {t.clear}
        </button>
      </div>

      <div class="p-gutter-lg">
        <textarea
          id="tts-input"
          rows="10"
          dir="auto"
          bind:value={promptText}
          onkeydown={(e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !submitting) {
              e.preventDefault();
              void runGeneration();
            }
          }}
          placeholder="Enter Unicode text in Arabic, English, French, Chinese, Japanese, Korean, Spanish, or mixed languages with optional [emotion] cues..."
          class="w-full rounded bg-surface-container-lowest border border-outline-variant p-gutter-lg font-body text-body-lg text-on-surface leading-relaxed placeholder:text-outline focus:border-primary focus:outline-none"
        ></textarea>
      </div>

      <div class="px-gutter-lg py-gutter-md border-t border-outline-variant bg-surface-container-lowest flex flex-wrap items-center justify-between gap-gutter-md rounded-b-md">
        <div class="flex items-center gap-gutter-lg">
          <span class="font-mono text-mono-sm text-on-surface-variant tabular-nums">{promptText.length} chars</span>
          <span class="font-mono text-mono-sm text-outline tabular-nums">{wordCount} words</span>
          <span class="font-mono text-mono-sm text-primary tabular-nums">{tagCount} inline tags</span>
        </div>
        <span class="font-mono text-mono-sm text-outline">
          Script: <span class="text-tertiary">{detectedScript}</span> · Prompt preserved verbatim
        </span>
      </div>
    </section>

    <aside class="lg:col-span-4 flex flex-col gap-gutter-lg">
      <div class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-lg flex flex-col gap-gutter-md">
        <div class="flex items-center justify-between">
          <span class="font-title text-title-sm text-on-surface">{t.synthesisJob}</span>
          <span role="status" class="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-sm font-label text-label-sm {badge.cls}">
            <span class="w-1.5 h-1.5 rounded-full {badge.dot}" aria-hidden="true"></span>
            <span>{badge.label}</span>
          </span>
        </div>

        <button
          type="button"
          onclick={() => runGeneration()}
          disabled={submitting}
          class="w-full inline-flex items-center justify-center gap-gutter-sm px-4 py-2.5 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-lg transition-colors duration-state-change disabled:opacity-50"
        >
          <StitchIcon name="bolt" class="w-5 h-5" />
          <span>{submitting ? t.statusRunning : t.generateAudio}</span>
        </button>

        {#if activeJob && (activeJob.status === "queued" || activeJob.status === "running")}
          <button
            type="button"
            onclick={handleCancel}
            disabled={cancelling}
            class="w-full inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded bg-error-container text-on-error-container border border-error/40 font-label text-label-md"
          >
            <StitchIcon name="close" class="w-4 h-4" />
            <span>{cancelling ? "Cancelling..." : t.cancelJob}</span>
          </button>
          <div class="font-mono text-mono-sm text-outline">
            Stage: {activeJob.progress?.stage ?? activeJob.status}
            {#if activeJob.progress?.runtime_config}
              · {activeJob.progress.runtime_config}
            {/if}
            {#if activeJob.progress?.frame}
              · Frame {activeJob.progress.frame} / {activeJob.progress.max_frames ?? "--"}
            {/if}
          </div>
        {/if}

        <div class="pt-gutter-sm border-t border-outline-variant flex flex-col gap-2">
          <label class="flex items-center gap-2 font-body text-body-sm text-on-surface cursor-pointer">
            <input type="checkbox" bind:checked={autoFallback} class="rounded bg-surface-container-lowest border-outline-variant text-accent" />
            <span>Auto-fallback to installed lighter/default engine if unavailable or OOM</span>
          </label>
          {#if activeJob?.result && activeJob.result.fallback_used}
            <div class="px-2.5 py-1.5 rounded bg-warning-container/60 border border-warning/40 text-on-warning-container font-mono text-label-sm">
              Engine fallback used ({String(activeJob.result.requested_model_id ?? selectedModel)} -&gt; {String(activeJob.result.actual_model_id ?? "default")}): {String(activeJob.result.fallback_reason ?? "GPU unavailable")}
            </div>
          {/if}
          <div class="font-mono text-mono-sm text-outline">
            Queue: {health?.gpu_scheduler.active_job_id ? "1 Active" : "Idle"} · Inline prompt tags are pass-through (quality depends on model weights).
          </div>
        </div>
      </div>

      <details open class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-lg">
        <summary class="flex items-center justify-between cursor-pointer list-none">
          <div>
            <span class="font-title text-title-sm text-on-surface block">{t.generationSettings}</span>
            <span class="font-mono text-mono-sm text-outline">{t.samplingParams}</span>
          </div>
          <StitchIcon name="expand_more" class="w-5 h-5 text-outline" />
        </summary>

        <div class="mt-gutter-lg pt-gutter-md border-t border-outline-variant flex flex-col gap-gutter-md">
          {#if identityMode === "character"}
            <label class="flex items-center gap-2 font-body text-body-sm text-on-surface-variant cursor-pointer">
              <input type="checkbox" bind:checked={applyCharDefaults} class="rounded bg-surface-container-lowest border-outline-variant text-accent" />
              <span>Use character defaults ({selectedChar?.settings?.max_new_frames ?? 400}f · ~{(((selectedChar?.settings?.max_new_frames ?? 400) * 2048) / 44100).toFixed(1)}s max)</span>
            </label>
          {/if}

          <div class="flex flex-col gap-1.5">
            <div class="flex items-center justify-between">
              <label for="ga-temp" class="font-label text-label-md text-on-surface-variant">Temperature</label>
              <span class="font-mono text-mono-md text-on-surface tabular-nums">{temperature}</span>
            </div>
            <input id="ga-temp" type="range" min="0.0" max="1.5" step="0.05" bind:value={temperature} class="w-full accent-primary-container h-1.5" />
          </div>

          <div class="flex flex-col gap-1.5">
            <div class="flex items-center justify-between">
              <label for="ga-topp" class="font-label text-label-md text-on-surface-variant">Top P</label>
              <span class="font-mono text-mono-md text-on-surface tabular-nums">{topP}</span>
            </div>
            <input id="ga-topp" type="range" min="0.1" max="1.0" step="0.05" bind:value={topP} class="w-full accent-primary-container h-1.5" />
          </div>

          <div class="grid grid-cols-2 gap-gutter-sm">
            <label class="flex flex-col gap-1">
              <span class="font-label text-label-sm text-outline">Top K</span>
              <input type="number" min="0" bind:value={topK} class="w-full rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-1.5 font-mono text-mono-sm text-on-surface tabular-nums" />
            </label>
            <label class="flex flex-col gap-1">
              <span class="font-label text-label-sm text-outline">Max Frames (~{((Number(maxNewFrames || 0) * 2048) / 44100).toFixed(1)}s)</span>
              <input type="number" min="1" max="2000" bind:value={maxNewFrames} class="w-full rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-1.5 font-mono text-mono-sm text-on-surface tabular-nums" />
            </label>
          </div>

          <label class="flex flex-col gap-1">
            <span class="font-label text-label-sm text-outline">Deterministic Seed</span>
            <input type="number" bind:value={seed} class="w-full rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-1.5 font-mono text-mono-sm text-on-surface tabular-nums" />
          </label>
        </div>
      </details>
    </aside>
  </div>

  <!-- Generated Audio Result (Stitch generate_audio/code.html) -->
  {#if activeJob && activeJob.status === "completed"}
    <section aria-label="Generated audio result" class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-lg flex flex-col gap-gutter-md">
      <div class="flex flex-wrap items-center justify-between gap-gutter-md">
        <div class="flex items-center gap-gutter-md">
          <h2 class="font-title text-title-md text-on-surface">{t.generatedAudioResult}</h2>
          <span class="font-mono text-mono-sm text-primary tabular-nums">
            {activeJob.id.slice(0, 14)} · {activeJob.sample_rate ?? 44100} Hz WAV
          </span>
        </div>

        <div class="flex items-center gap-gutter-sm">
          <button type="button" onclick={onViewHistory} class="px-3 py-1.5 rounded bg-surface-container-high text-on-surface-variant border border-outline-variant hover:text-on-surface font-label text-label-md">
            {t.viewHistory}
          </button>
          <button
            type="button"
            onclick={() => runGeneration()}
            class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high text-on-surface border border-outline-variant hover:border-primary font-label text-label-md"
          >
            <StitchIcon name="refresh" class="w-4 h-4" />
            <span>{t.regenerate}</span>
          </button>
          <a
            href={jobAudioUrl(activeJob.id)}
            download="{activeJob.id}.wav"
            class="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-md"
          >
            <StitchIcon name="download" class="w-4 h-4" />
            <span>{t.downloadWav}</span>
          </a>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-12 gap-gutter-lg items-center bg-surface-container-lowest border border-outline-variant rounded p-gutter-md">
        <div class="lg:col-span-8 flex items-center gap-gutter-md">
          <button
            type="button"
            onclick={togglePlay}
            aria-label="Play generated audio"
            class="inline-flex items-center justify-center w-10 h-10 rounded-full bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container shrink-0"
          >
            <StitchIcon name={isPlaying ? "pause" : "play_arrow"} class="w-[22px] h-[22px]" />
          </button>
          <div class="flex-1">
            <audio
              bind:this={audioEl}
              controls
              autoplay
              src={jobAudioUrl(activeJob.id)}
              onplay={() => { isPlaying = true; }}
              onpause={() => { isPlaying = false; }}
              onended={() => { isPlaying = false; }}
              class="w-full h-10"
            ></audio>
          </div>
        </div>

        <div class="lg:col-span-4 border-s border-outline-variant ps-gutter-md flex flex-col gap-1">
          <div class="flex items-center justify-between">
            <span class="font-label text-label-sm text-outline">Language</span>
            <span class="font-mono text-mono-sm text-tertiary">{activeJob.language ?? speechLanguage}</span>
          </div>
          <div class="flex items-center justify-between">
            <span class="font-label text-label-sm text-outline">Frames / Dur</span>
            <span class="font-mono text-mono-sm text-on-surface tabular-nums">
              {activeJob.result?.generated_frames ?? activeJob.generated_frames ?? "--"}f · {Number(activeJob.result?.duration_s ?? activeJob.duration_s ?? 0).toFixed(2)}s
            </span>
          </div>
          <div class="flex items-center justify-between">
            <span class="font-label text-label-sm text-outline">Prompt Sent</span>
            <span dir="auto" class="font-mono text-mono-sm text-primary truncate max-w-[190px]">{activeJob.input_text}</span>
          </div>
        </div>
      </div>
    </section>
  {/if}
</div>

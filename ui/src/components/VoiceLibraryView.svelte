<script lang="ts">
  import {
    ApiClientError,
    deleteVoice,
    generateVoiceEngineProfile,
    patchVoice,
    voicePreviewUrl,
  } from "../lib/api";
  import type { TranslationKeys } from "../lib/i18n";
  import type { VoiceEngineProfile, VoiceProfile } from "../lib/types";
  import StitchIcon from "./StitchIcon.svelte";

  let {
    t,
    voices,
    onRefresh,
    onOpenCloneWizard,
    onSelectForStudio,
  }: {
    t: TranslationKeys;
    voices: VoiceProfile[];
    onRefresh: () => Promise<void>;
    onOpenCloneWizard: () => void;
    onSelectForStudio: (voiceId: string) => void;
  } = $props();

  let searchQuery = $state("");
  let modelFilter = $state("all");
  let originFilter = $state("all");
  let langFilter = $state("all");
  let genderFilter = $state("all");
  let viewMode = $state<"grid" | "list">("grid");
  let errorMsg = $state<string | null>(null);
  let infoMsg = $state<string | null>(null);
  let playingVoiceId = $state<string | null>(null);
  let previewAudio = $state<HTMLAudioElement | null>(null);
  let generatingKey = $state<string | null>(null);

  let languages = $derived(Array.from(new Set(voices.map((v) => v.language))).sort());

  function voiceSupportsEngine(v: VoiceProfile, engineId: string): boolean {
    if (v.available_engines && v.available_engines.length > 0) {
      return v.available_engines.includes(engineId);
    }
    return v.model_id === engineId || v.model_id === "unified";
  }

  let filteredVoices = $derived(
    voices.filter((v) => {
      if (modelFilter !== "all" && !voiceSupportsEngine(v, modelFilter)) return false;
      if (originFilter !== "all" && v.origin !== originFilter) return false;
      if (langFilter !== "all" && v.language !== langFilter) return false;
      if (genderFilter !== "all" && v.gender !== genderFilter) return false;
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        const hay = `${v.name} ${v.description} ${v.language} ${v.style_tags.join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    }),
  );

  function engineStatusLabel(status: string): string {
    if (status === "ready") return "Ready";
    if (status === "generating") return "Generating";
    if (status === "failed") return "Failed";
    return "Not generated";
  }

  function engineStatusBadgeClass(status: string): string {
    if (status === "ready") return "bg-success-container text-on-success-container border-success/30";
    if (status === "generating") return "bg-secondary-container text-on-secondary-container border-primary/40";
    if (status === "failed") return "bg-error-container text-on-error-container border-error/40";
    return "bg-surface-container-highest text-on-surface-variant border-outline-variant";
  }

  async function handleGenerateEngineProfile(v: VoiceProfile, ep: VoiceEngineProfile) {
    errorMsg = null;
    infoMsg = null;
    generatingKey = `${v.id}:${ep.engine_id}`;
    try {
      const res = await generateVoiceEngineProfile(v.id, ep.engine_id);
      infoMsg = res.reused
        ? `Reused existing ${ep.engine_id} profile for "${v.name}".`
        : `Generated ${ep.engine_id} (${ep.profile_format}) profile for "${v.name}".`;
      await onRefresh();
    } catch (e) {
      errorMsg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
    } finally {
      generatingKey = null;
    }
  }

  async function toggleFavorite(v: VoiceProfile) {
    errorMsg = null;
    try {
      await patchVoice(v.id, { is_favorite: !v.is_favorite });
      await onRefresh();
    } catch (e) {
      errorMsg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
    }
  }

  async function handleDelete(v: VoiceProfile) {
    errorMsg = null;
    infoMsg = null;
    try {
      await deleteVoice(v.id);
      infoMsg = `Deleted "${v.name}". Linked characters unlinked cleanly.`;
      await onRefresh();
    } catch (e) {
      errorMsg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
    }
  }

  function togglePreview(v: VoiceProfile) {
    if (!v.has_reference || !previewAudio) return;
    if (playingVoiceId === v.id && !previewAudio.paused) {
      previewAudio.pause();
      playingVoiceId = null;
    } else {
      previewAudio.src = voicePreviewUrl(v.id);
      void previewAudio.play();
      playingVoiceId = v.id;
    }
  }

  function originLabel(origin: string): string {
    if (origin === "builtin_prompt") return "Built-in";
    if (origin === "cloned") return "Cloned";
    return "Custom";
  }
</script>

<audio bind:this={previewAudio} onended={() => { playingVoiceId = null; }} class="hidden"></audio>

<div class="flex flex-col gap-gutter-xl max-w-[1440px]">
  {#if errorMsg}
    <div class="bg-error-container/40 border border-error/40 text-on-error-container rounded-md px-gutter-lg py-gutter-md font-body text-body-md">{errorMsg}</div>
  {/if}
  {#if infoMsg}
    <div class="bg-success-container/40 border border-success/40 text-on-success-container rounded-md px-gutter-lg py-gutter-md font-body text-body-md">{infoMsg}</div>
  {/if}

  <!-- Filter & Action Toolbar (Stitch voice_library/code.html) -->
  <div class="flex flex-wrap items-center justify-between gap-gutter-md bg-surface-container-low border border-outline-variant rounded-md p-gutter-md">
    <div class="flex flex-wrap items-center gap-gutter-sm flex-1 min-w-0">
      <div class="relative w-72">
        <span class="absolute start-3 top-1/2 -translate-y-1/2 text-outline pointer-events-none">
          <StitchIcon name="search" class="w-[18px] h-[18px]" />
        </span>
        <input
          type="search"
          bind:value={searchQuery}
          placeholder={t.searchVoicesPlaceholder}
          class="w-full rounded bg-surface-container-lowest border border-outline-variant ps-9 pe-3 py-1.5 font-body text-body-md text-on-surface placeholder:text-outline focus:border-primary focus:outline-none"
        />
      </div>

      <select bind:value={modelFilter} aria-label="Filter by engine" class="rounded bg-surface-container-lowest border border-outline-variant px-3 py-1.5 font-label text-label-md text-on-surface-variant focus:border-primary">
        <option value="all">All Engines</option>
        <option value="drama-3">drama-3</option>
        <option value="moss-tts-v1.5">moss-tts-v1.5</option>
        <option value="fish-s2-pro">fish-s2-pro</option>
        <option value="drama-3-q4">drama-3-q4</option>
      </select>

      <select bind:value={originFilter} class="rounded bg-surface-container-lowest border border-outline-variant px-3 py-1.5 font-label text-label-md text-on-surface-variant focus:border-primary">
        <option value="all">All Types</option>
        <option value="builtin_prompt">Built-in</option>
        <option value="cloned">Cloned</option>
        <option value="custom_preset">Custom</option>
      </select>

      <select bind:value={langFilter} class="rounded bg-surface-container-lowest border border-outline-variant px-3 py-1.5 font-label text-label-md text-on-surface-variant focus:border-primary">
        <option value="all">All Languages</option>
        {#each languages as lang}
          <option value={lang}>{lang}</option>
        {/each}
      </select>

      <select bind:value={genderFilter} class="rounded bg-surface-container-lowest border border-outline-variant px-3 py-1.5 font-label text-label-md text-on-surface-variant focus:border-primary">
        <option value="all">All Registers</option>
        <option value="female">female</option>
        <option value="male">male</option>
        <option value="neutral">neutral</option>
        <option value="unspecified">unspecified</option>
      </select>
    </div>

    <div class="flex items-center gap-gutter-md shrink-0">
      <div role="tablist" class="inline-flex items-center gap-1 p-1 rounded bg-surface-container-lowest border border-outline-variant">
        <button
          type="button"
          onclick={() => { viewMode = "grid"; }}
          class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-sm font-label text-label-md {viewMode === 'grid' ? 'bg-surface-container-high text-on-surface' : 'text-outline hover:text-on-surface'}"
        >
          <StitchIcon name="grid_view" class="w-4 h-4" />
          <span>Grid</span>
        </button>
        <button
          type="button"
          onclick={() => { viewMode = "list"; }}
          class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-sm font-label text-label-md {viewMode === 'list' ? 'bg-surface-container-high text-on-surface' : 'text-outline hover:text-on-surface'}"
        >
          <StitchIcon name="view_list" class="w-4 h-4" />
          <span>List</span>
        </button>
      </div>

      <button
        type="button"
        onclick={onOpenCloneWizard}
        class="inline-flex items-center justify-center gap-gutter-sm px-4 py-2 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container transition-colors duration-state-change font-label text-label-lg"
      >
        <StitchIcon name="graphic_eq" class="w-[18px] h-[18px]" />
        <span>{t.cloneNewVoice}</span>
      </button>
    </div>
  </div>

  <!-- Voice Asset Grid / List -->
  <div class={viewMode === "grid" ? "grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-gutter-lg items-stretch" : "flex flex-col gap-gutter-md"}>
    {#each filteredVoices as v (v.id)}
      <article class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-lg flex flex-col justify-between gap-gutter-md hover:border-surface-variant transition-colors duration-state-change">
        <div class="flex flex-col gap-gutter-md">
          <div class="flex items-start justify-between gap-gutter-sm">
            <div>
              <div class="flex flex-wrap items-center gap-gutter-sm">
                <h2 class="font-title text-title-md text-on-surface">{v.name}</h2>
                <span class="px-2 py-0.5 rounded-sm bg-surface-container-high border border-outline-variant font-mono text-label-sm text-primary">
                  {v.model_id === "unified" ? "Unified (4 Engines)" : v.model_id}
                </span>
                <span class="px-2 py-0.5 rounded-sm font-label text-label-sm {v.origin === 'cloned' ? 'bg-tertiary-container text-on-tertiary-container' : 'bg-secondary-container text-on-secondary-container'}">
                  {originLabel(v.origin)}
                </span>
                {#if v.has_reference}
                  <span class="px-2 py-0.5 rounded-sm font-label text-label-sm {v.consent?.attestation_ok ? 'bg-success-container text-on-success-container' : 'bg-error-container text-on-error-container'}">
                    {v.consent?.attestation_ok ? `Consent: ${v.consent.owner_type}` : "Consent Revoked / Missing"}
                  </span>
                {/if}
              </div>
              <p class="font-mono text-mono-sm text-outline mt-0.5">
                {v.language} · {v.primary_recording ? `${v.primary_recording.duration_s.toFixed(1)}s DAC · ${v.primary_recording.sample_rate}Hz` : v.speaker_tag ?? "zero-shot"}
              </p>
            </div>
            <button type="button" onclick={() => toggleFavorite(v)} aria-label="Toggle favorite" class="{v.is_favorite ? 'text-primary' : 'text-outline hover:text-primary'}">
              <StitchIcon name="star" class="w-5 h-5" />
            </button>
          </div>

          <p class="font-body text-body-md text-on-surface-variant">{v.description || (v.primary_recording ? `"${v.primary_recording.transcript}"` : "Multilingual Drama 3 identity.")}</p>

          {#if v.style_tags.length > 0}
            <div class="flex flex-wrap gap-1.5">
              {#each v.style_tags as tag}
                <span class="px-2 py-0.5 rounded-sm bg-surface-container-high text-on-surface-variant font-label text-label-sm">{tag}</span>
              {/each}
            </div>
          {/if}

          {#if v.engine_profiles && v.engine_profiles.length > 0 && v.origin === "cloned"}
            <div class="flex flex-col gap-1.5 pt-1">
              <span class="font-label text-label-sm text-outline">Engine Availability</span>
              <div class="flex flex-wrap gap-2">
                {#each v.engine_profiles as ep (ep.id)}
                  {@const busy = generatingKey === `${v.id}:${ep.engine_id}`}
                  {@const effStatus = busy ? "generating" : ep.status}
                  <div class="inline-flex items-center gap-1.5 px-2 py-1 rounded border text-label-sm {engineStatusBadgeClass(effStatus)}">
                    <span class="font-mono font-medium">{ep.engine_id === "moss-tts-v1.5" ? "MOSS v1.5" : ep.engine_id === "fish-s2-pro" ? "S2-Pro" : ep.engine_id === "drama-3-q4" ? "DRAMA3 Q4" : "DRAMA3 FP8"}:</span>
                    <span>{engineStatusLabel(effStatus)}</span>
                    {#if !busy && (effStatus === "not_generated" || effStatus === "failed") && v.consent?.attestation_ok}
                      <button
                        type="button"
                        onclick={() => handleGenerateEngineProfile(v, ep)}
                        class="ms-1 px-1.5 py-0.5 rounded bg-surface-container-lowest/80 text-on-surface hover:text-primary border border-outline-variant font-label text-label-sm"
                      >
                        {effStatus === "failed" ? "Retry" : "Generate"}
                      </button>
                    {/if}
                  </div>
                {/each}
              </div>
            </div>
          {/if}
        </div>

        <div class="pt-gutter-md border-t border-outline-variant flex items-center justify-between gap-gutter-sm">
          <div class="flex items-center gap-gutter-sm">
            {#if v.has_reference}
              <button
                type="button"
                onclick={() => togglePreview(v)}
                aria-label="Preview reference audio"
                class="inline-flex items-center justify-center w-8 h-8 rounded bg-surface-container-high text-primary border border-outline-variant hover:bg-surface-container-highest"
              >
                <StitchIcon name={playingVoiceId === v.id ? "pause" : "play_arrow"} class="w-[18px] h-[18px]" />
              </button>
              <span class="font-mono text-mono-sm text-outline">{v.consent?.rights_holder ?? ""}</span>
            {:else}
              <span class="font-mono text-mono-sm text-outline">Used {v.use_count}×</span>
            {/if}
          </div>

          <div class="flex items-center gap-gutter-sm">
            {#if v.id !== "builtin_speaker_0" && v.id !== "builtin_s2_default" && v.id !== "builtin_moss_default" && v.id !== "builtin_drama3_q4_default"}
              <button
                type="button"
                onclick={() => handleDelete(v)}
                aria-label="Delete voice"
                class="p-1.5 rounded bg-error-container/40 text-on-error-container border border-error/30 hover:bg-error hover:text-on-error"
              >
                <StitchIcon name="delete" class="w-4 h-4" />
              </button>
            {/if}
            <button
              type="button"
              onclick={() => onSelectForStudio(v.id)}
              class="px-3 py-1.5 rounded bg-surface-container-high text-on-surface border border-outline-variant hover:border-primary font-label text-label-md"
            >
              {t.useInStudio}
            </button>
          </div>
        </div>
      </article>
    {/each}
  </div>
</div>

<script lang="ts">
  import { characterAvatarUrl, voicePreviewUrl } from "../lib/api";
  import type { CharacterProfile, VoiceProfile } from "../lib/types";
  import StitchIcon from "./StitchIcon.svelte";

  let {
    character,
    voices,
    onClose,
    onEdit,
    onSpeak,
  }: {
    character: CharacterProfile;
    voices: VoiceProfile[];
    onClose: () => void;
    onEdit: (ch: CharacterProfile) => void;
    onSpeak: (charId: string) => void;
  } = $props();

  let fitMode = $state<"cover" | "contain">("cover");
  let lightboxOpen = $state(false);
  let isPlayingVoice = $state(false);
  let audioEl = $state<HTMLAudioElement | null>(null);

  let avatarSrc = $derived(characterAvatarUrl(character));
  let linkedVoice = $derived(
    voices.find((v) => v.id === character.voice_profile_id) ?? null,
  );
  let maxFrames = $derived(character.settings?.max_new_frames ?? 400);
  let maxSeconds = $derived(((maxFrames * 2048) / 44100).toFixed(1));

  function toggleVoicePreview() {
    if (!audioEl || !linkedVoice?.has_reference) return;
    if (isPlayingVoice) {
      audioEl.pause();
      isPlayingVoice = false;
      return;
    }
    audioEl.src = voicePreviewUrl(linkedVoice.id);
    audioEl
      .play()
      .then(() => {
        isPlayingVoice = true;
      })
      .catch(() => {
        isPlayingVoice = false;
      });
  }

  function handleKeydown(ev: KeyboardEvent) {
    if (ev.key === "Escape") {
      if (lightboxOpen) {
        lightboxOpen = false;
      } else {
        onClose();
      }
    }
  }
</script>

<svelte:window onkeydown={handleKeydown} />
<audio bind:this={audioEl} onended={() => (isPlayingVoice = false)} class="hidden"></audio>

<!-- Backdrop -->
<div
  class="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-gutter-xl"
  role="dialog"
  aria-modal="true"
  aria-label={character.name}
  tabindex="-1"
  onkeydown={handleKeydown}
  onclick={(e) => {
    if (e.target === e.currentTarget) onClose();
  }}
>
  <div class="w-full max-w-4xl max-h-[90vh] bg-surface-container-low border border-outline-variant rounded-md overflow-hidden flex flex-col shadow-2xl">
    <!-- Modal Header -->
    <div class="px-gutter-xl py-gutter-md bg-surface-container-lowest border-b border-outline-variant flex items-center justify-between gap-gutter-md">
      <div class="flex items-center gap-gutter-md min-w-0">
        <span
          class="w-3 h-3 rounded-full shrink-0"
          style="background-color: {character.avatar_color};"
        ></span>
        <h2 class="font-headline text-title-lg text-on-surface truncate" dir="auto">{character.name}</h2>
        <span class="font-mono text-mono-sm text-outline hidden sm:inline">{character.id}</span>
      </div>
      <button
        type="button"
        onclick={onClose}
        aria-label="Close"
        class="p-1.5 rounded bg-surface-container-high border border-outline-variant text-on-surface-variant hover:text-on-surface hover:border-primary transition-colors"
      >
        <StitchIcon name="close" class="w-4 h-4" />
      </button>
    </div>

    <!-- Body Grid: Large Portrait (5 cols) + Full Profile (7 cols) -->
    <div class="grid grid-cols-1 md:grid-cols-12 flex-1 overflow-y-auto">
      <!-- Grand Portrait Showcase -->
      <div class="md:col-span-5 bg-surface-container-lowest border-b md:border-b-0 md:border-e border-outline-variant p-gutter-xl flex flex-col items-center justify-center gap-gutter-md">
        {#if avatarSrc}
          <button
            type="button"
            onclick={() => (lightboxOpen = true)}
            title="View full original size"
            class="w-full max-w-[340px] aspect-square rounded-md border border-outline-variant overflow-hidden bg-surface-container relative group focus:outline-none focus:border-primary"
          >
            <img
              src={avatarSrc}
              alt={character.name}
              class="w-full h-full {fitMode === 'cover' ? 'object-cover' : 'object-contain'} transition-transform duration-200 group-hover:scale-[1.02]"
            />
            <span class="absolute bottom-2.5 end-2.5 inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-surface-container-lowest/90 border border-outline-variant font-label text-label-sm text-on-surface opacity-90 group-hover:border-primary">
              <StitchIcon name="zoom_in" class="w-3.5 h-3.5 text-primary" />
              <span>Full Size</span>
            </span>
          </button>

          <div class="flex items-center gap-2">
            <button
              type="button"
              onclick={() => (fitMode = fitMode === "cover" ? "contain" : "cover")}
              class="px-3 py-1 rounded bg-surface-container-high border border-outline-variant font-label text-label-sm text-on-surface-variant hover:text-on-surface hover:border-primary"
            >
              {fitMode === "cover" ? "Fit Full Photo" : "Fill Frame"}
            </button>
            <button
              type="button"
              onclick={() => (lightboxOpen = true)}
              class="inline-flex items-center gap-1 px-3 py-1 rounded bg-surface-container-high border border-outline-variant font-label text-label-sm text-primary hover:border-primary"
            >
              <StitchIcon name="zoom_in" class="w-3.5 h-3.5" />
              <span>Expand Photo</span>
            </button>
          </div>
        {:else}
          <div
            class="w-full max-w-[300px] aspect-square rounded-md border border-outline-variant flex flex-col items-center justify-center gap-2 text-white"
            style="background-color: {character.avatar_color};"
          >
            <span class="font-headline text-5xl font-semibold">
              {character.name.slice(0, 2).toUpperCase()}
            </span>
            <span class="font-label text-label-sm opacity-80">No Portrait Uploaded</span>
          </div>
        {/if}
      </div>

      <!-- Full Character Profile Details -->
      <div class="md:col-span-7 p-gutter-xl flex flex-col justify-between gap-gutter-lg">
        <div class="flex flex-col gap-gutter-lg">
          <div class="flex flex-wrap items-center justify-between gap-gutter-sm">
            <div>
              <h3 class="font-headline text-headline-lg text-on-surface" dir="auto">{character.name}</h3>
              <div class="flex flex-wrap items-center gap-2 mt-1">
                <span class="px-2 py-0.5 rounded-sm bg-secondary-container text-on-secondary-container font-mono text-label-sm">
                  lang: {character.language || "auto"}
                </span>
                {#if character.default_instructions}
                  <span class="px-2 py-0.5 rounded-sm bg-surface-container-high border border-outline-variant font-mono text-label-sm text-primary" dir="auto">
                    {character.default_instructions}
                  </span>
                {/if}
              </div>
            </div>
          </div>

          <div>
            <div class="font-label text-label-sm text-outline uppercase tracking-wider mb-1.5">
              Description &amp; Role
            </div>
            <div class="bg-surface-container border border-outline-variant rounded p-gutter-md font-body text-body-md text-on-surface leading-relaxed max-h-48 overflow-y-auto whitespace-pre-wrap" dir="auto">
              {character.description || "No character description provided."}
            </div>
          </div>

          <!-- Linked Voice Card -->
          <div class="bg-surface-container border border-outline-variant rounded p-gutter-md flex flex-wrap items-center justify-between gap-gutter-md">
            <div class="min-w-0">
              <div class="font-label text-label-sm text-outline uppercase tracking-wider">Linked Voice</div>
              <div class="font-title text-title-md text-on-surface mt-0.5 truncate" dir="auto">
                {linkedVoice?.name ?? character.linked_voice?.name ?? "Unlinked"}
              </div>
              {#if linkedVoice}
                <div class="font-mono text-mono-sm text-on-surface-variant">
                  {linkedVoice.origin} · {linkedVoice.language}
                  {#if linkedVoice.primary_recording}
                    · {linkedVoice.primary_recording.duration_s.toFixed(1)}s ref
                  {/if}
                </div>
              {/if}
            </div>
            {#if linkedVoice?.has_reference}
              <button
                type="button"
                onclick={toggleVoicePreview}
                class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant hover:border-primary font-label text-label-md text-primary"
              >
                <StitchIcon name={isPlayingVoice ? "pause" : "play_arrow"} class="w-4 h-4" />
                <span>{isPlayingVoice ? "Pause Voice" : "Preview Voice"}</span>
              </button>
            {/if}
          </div>

          <!-- Saved Generation Parameters -->
          <div class="grid grid-cols-3 gap-gutter-sm">
            <div class="bg-surface-container border border-outline-variant rounded p-gutter-sm">
              <div class="font-label text-label-sm text-outline">Temperature</div>
              <div class="font-mono text-title-sm text-on-surface mt-0.5 tabular-nums">
                {character.settings?.temperature ?? 0.85}
              </div>
            </div>
            <div class="bg-surface-container border border-outline-variant rounded p-gutter-sm">
              <div class="font-label text-label-sm text-outline">Top P</div>
              <div class="font-mono text-title-sm text-on-surface mt-0.5 tabular-nums">
                {character.settings?.top_p ?? 0.9}
              </div>
            </div>
            <div class="bg-surface-container border border-outline-variant rounded p-gutter-sm">
              <div class="font-label text-label-sm text-outline">Max Frames</div>
              <div class="font-mono text-title-sm text-on-surface mt-0.5 tabular-nums">
                {maxFrames}f <span class="text-label-sm text-primary">(~{maxSeconds}s)</span>
              </div>
            </div>
          </div>
        </div>

        <!-- Action Footer -->
        <div class="pt-gutter-md border-t border-outline-variant flex flex-wrap items-center justify-between gap-gutter-sm">
          <button
            type="button"
            onclick={() => onEdit(character)}
            class="inline-flex items-center gap-1.5 px-3.5 py-2 rounded bg-surface-container-high border border-outline-variant hover:border-primary font-label text-label-md text-on-surface"
          >
            <StitchIcon name="edit" class="w-4 h-4" />
            <span>Edit Character</span>
          </button>

          <div class="flex items-center gap-gutter-sm">
            <button
              type="button"
              onclick={onClose}
              class="px-3.5 py-2 rounded bg-surface-container-high border border-outline-variant font-label text-label-md text-on-surface-variant hover:text-on-surface"
            >
              Close
            </button>
            {#if character.voice_profile_id}
              <button
                type="button"
                onclick={() => {
                  onClose();
                  onSpeak(character.id);
                }}
                class="inline-flex items-center gap-1.5 px-4 py-2 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-lg"
              >
                <StitchIcon name="bolt" class="w-4 h-4" />
                <span>Generate Audio</span>
              </button>
            {/if}
          </div>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- Fullscreen Grand Photo Lightbox -->
{#if lightboxOpen && avatarSrc}
  <div
    class="fixed inset-0 z-[60] bg-black/90 flex items-center justify-center p-gutter-xl"
    role="dialog"
    aria-modal="true"
    aria-label="{character.name} full photo"
    tabindex="-1"
    onkeydown={handleKeydown}
    onclick={(e) => {
      if (e.target === e.currentTarget) lightboxOpen = false;
    }}
  >
    <button
      type="button"
      onclick={() => (lightboxOpen = false)}
      aria-label="Close full photo"
      class="absolute top-5 end-5 p-2.5 rounded-full bg-surface-container-high border border-outline-variant text-on-surface hover:border-primary"
    >
      <StitchIcon name="close" class="w-5 h-5" />
    </button>
    <img
      src={avatarSrc}
      alt={character.name}
      class="max-w-[92vw] max-h-[88vh] object-contain rounded-md border border-outline-variant shadow-2xl"
    />
  </div>
{/if}

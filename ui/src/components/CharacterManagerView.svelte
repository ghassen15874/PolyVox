<script lang="ts">
  import {
    ApiClientError,
    characterAvatarUrl,
    createCharacter,
    deleteCharacter,
    deleteCharacterAvatar,
    patchCharacter,
    uploadCharacterAvatar,
    voicePreviewUrl,
  } from "../lib/api";
  import type { TranslationKeys } from "../lib/i18n";
  import type { CharacterProfile, VoiceProfile } from "../lib/types";
  import CharacterProfileModal from "./CharacterProfileModal.svelte";
  import LanguageSelector from "./LanguageSelector.svelte";
  import StitchIcon from "./StitchIcon.svelte";

  let {
    t,
    characters,
    voices,
    onRefresh,
    onSpeakCharacter,
  }: {
    t: TranslationKeys;
    characters: CharacterProfile[];
    voices: VoiceProfile[];
    onRefresh: () => Promise<void>;
    onSpeakCharacter: (charId: string) => void;
  } = $props();

  let selectedId = $state<string | null>(null);
  let creatingNew = $state(false);
  let name = $state("");
  let description = $state("");
  let voiceProfileId = $state("");
  let language = $state("auto");
  let defaultInstructions = $state("");
  let temperature = $state(0.85);
  let topP = $state(0.9);
  let maxNewFrames = $state(400);
  let avatarColor = $state("#603CE2");
  let avatarUrl = $state<string | null>(null);
  let pendingAvatarFile = $state<File | null>(null);
  let pendingAvatarPreview = $state<string | null>(null);
  let uploadingAvatar = $state(false);
  let avatarInputEl = $state<HTMLInputElement | null>(null);
  let consultedCharacter = $state<CharacterProfile | null>(null);

  let currentEditingChar = $derived(
    selectedId ? characters.find((c) => c.id === selectedId) ?? null : null,
  );

  let saving = $state(false);
  let errorMsg = $state<string | null>(null);
  let infoMsg = $state<string | null>(null);
  let previewAudio = $state<HTMLAudioElement | null>(null);

  function clearPendingAvatar() {
    if (pendingAvatarPreview) {
      URL.revokeObjectURL(pendingAvatarPreview);
    }
    pendingAvatarPreview = null;
    pendingAvatarFile = null;
    if (avatarInputEl) avatarInputEl.value = "";
  }

  $effect(() => {
    if (!creatingNew && !selectedId && characters.length > 0) {
      loadCharacter(characters[0]);
    }
  });

  function loadCharacter(c: CharacterProfile) {
    creatingNew = false;
    selectedId = c.id;
    name = c.name;
    description = c.description;
    voiceProfileId = c.voice_profile_id ?? "";
    language = c.language || "auto";
    defaultInstructions = c.default_instructions;
    temperature = c.settings?.temperature ?? 0.85;
    topP = c.settings?.top_p ?? 0.9;
    maxNewFrames = c.settings?.max_new_frames ?? 400;
    avatarColor = c.avatar_color || "#603CE2";
    avatarUrl = characterAvatarUrl(c);
    clearPendingAvatar();
    errorMsg = null;
  }

  function startCreate() {
    creatingNew = true;
    selectedId = null;
    name = "";
    description = "";
    voiceProfileId = voices[0]?.id ?? "";
    language = "auto";
    defaultInstructions = "";
    temperature = 0.85;
    topP = 0.9;
    maxNewFrames = 400;
    avatarColor = "#603CE2";
    avatarUrl = null;
    clearPendingAvatar();
    errorMsg = null;
    infoMsg = null;
  }

  async function handleAvatarPicked(ev: Event) {
    const input = ev.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    errorMsg = null;
    infoMsg = null;
    if (file.size > 8 * 1024 * 1024) {
      errorMsg = "Character image exceeds maximum size of 8 MiB (PNG, JPEG, or WebP).";
      input.value = "";
      return;
    }

    if (creatingNew || !selectedId) {
      clearPendingAvatar();
      pendingAvatarFile = file;
      pendingAvatarPreview = URL.createObjectURL(file);
      return;
    }

    uploadingAvatar = true;
    try {
      const updated = await uploadCharacterAvatar(selectedId, file);
      await onRefresh();
      loadCharacter(updated);
      infoMsg = `Updated portrait image for "${updated.name}".`;
    } catch (e) {
      errorMsg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
    } finally {
      uploadingAvatar = false;
      if (avatarInputEl) avatarInputEl.value = "";
    }
  }

  async function handleRemoveAvatar() {
    errorMsg = null;
    infoMsg = null;
    if (pendingAvatarFile) {
      clearPendingAvatar();
      return;
    }
    if (!selectedId || !avatarUrl) return;
    uploadingAvatar = true;
    try {
      const updated = await deleteCharacterAvatar(selectedId);
      await onRefresh();
      loadCharacter(updated);
      infoMsg = `Removed portrait image from "${updated.name}".`;
    } catch (e) {
      errorMsg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
    } finally {
      uploadingAvatar = false;
    }
  }

  async function saveProfile(ev: Event) {
    ev.preventDefault();
    errorMsg = null;
    infoMsg = null;
    saving = true;

    const payload = {
      name: name.trim(),
      description: description.trim(),
      voice_profile_id: voiceProfileId ? voiceProfileId : null,
      language,
      default_instructions: defaultInstructions.trim(),
      settings: {
        temperature: Number(temperature),
        top_p: Number(topP),
        max_new_frames: Number(maxNewFrames),
      },
      avatar_color: avatarColor,
    };

    try {
      if (creatingNew || !selectedId) {
        let created = await createCharacter(payload);
        if (pendingAvatarFile) {
          created = await uploadCharacterAvatar(created.id, pendingAvatarFile);
        }
        await onRefresh();
        loadCharacter(created);
        infoMsg = `Created character "${created.name}".`;
      } else {
        const updated = await patchCharacter(selectedId, payload);
        await onRefresh();
        loadCharacter(updated);
        infoMsg = `Saved "${updated.name}".`;
      }
    } catch (e) {
      errorMsg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
    } finally {
      saving = false;
    }
  }

  async function handleDelete() {
    if (!selectedId) return;
    errorMsg = null;
    infoMsg = null;
    try {
      const deadName = name;
      await deleteCharacter(selectedId);
      selectedId = null;
      await onRefresh();
      infoMsg = `Deleted character "${deadName}". Linked voice preserved.`;
      if (characters.length > 0) loadCharacter(characters[0]);
      else startCreate();
    } catch (e) {
      errorMsg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
    }
  }

  let linkedVoiceObj = $derived(voices.find((v) => v.id === voiceProfileId) ?? null);
</script>

<audio bind:this={previewAudio} class="hidden"></audio>

<div class="grid grid-cols-1 lg:grid-cols-12 min-h-[calc(100vh-52px)] -m-gutter-xl">
  <!-- Left Roster Cards (7 cols matching Stitch character_manager/code.html) -->
  <section aria-label="Character roster" class="lg:col-span-7 p-gutter-xl flex flex-col gap-gutter-lg border-e border-outline-variant">
    <div class="flex items-center justify-between gap-gutter-md">
      <div>
        <h2 class="font-headline text-headline-md text-on-surface">{t.charactersTitle} ({characters.length})</h2>
        <p class="font-body text-body-sm text-outline">Characters hold narrative persona and default instructions independently of Voice Identities.</p>
      </div>
      <button
        type="button"
        onclick={startCreate}
        class="shrink-0 inline-flex items-center gap-gutter-xs px-3.5 py-2 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-lg transition-colors duration-state-change"
      >
        <StitchIcon name="person_add" class="w-[18px] h-[18px]" />
        <span>{t.btnCreateCharacter}</span>
      </button>
    </div>

    {#if errorMsg}
      <div class="bg-error-container/40 border border-error/40 text-on-error-container rounded-md px-gutter-md py-gutter-sm font-body text-body-sm">{errorMsg}</div>
    {/if}
    {#if infoMsg}
      <div class="bg-success-container/40 border border-success/40 text-on-success-container rounded-md px-gutter-md py-gutter-sm font-body text-body-sm">{infoMsg}</div>
    {/if}

    {#if characters.length === 0}
      <div class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-xl text-center">
        <p class="font-body text-body-md text-on-surface-variant">No characters yet. Use the right editor to create your first character.</p>
      </div>
    {:else}
      <div class="grid grid-cols-1 sm:grid-cols-2 gap-gutter-lg items-stretch">
        {#each characters as ch (ch.id)}
          <div
            class="text-start rounded-md p-gutter-lg flex flex-col justify-between gap-gutter-md border transition-colors duration-state-change {selectedId === ch.id && !creatingNew ? 'bg-surface-container border-primary/50' : 'bg-surface-container-low border-outline-variant hover:bg-surface-container-high'}"
          >
            <button
              type="button"
              onclick={() => loadCharacter(ch)}
              class="text-start flex flex-col gap-gutter-md w-full focus:outline-none"
            >
              <div class="flex items-center gap-gutter-md">
                {#if characterAvatarUrl(ch)}
                  <img
                    src={characterAvatarUrl(ch)}
                    alt={ch.name}
                    class="w-16 h-16 rounded border border-outline-variant object-cover shrink-0 bg-surface-container-lowest"
                  />
                {:else}
                  <div
                    class="w-16 h-16 rounded border border-outline-variant flex items-center justify-center font-headline text-title-lg text-white shrink-0"
                    style="background-color: {ch.avatar_color};"
                  >
                    {ch.name.slice(0, 2).toUpperCase()}
                  </div>
                {/if}
                <div class="min-w-0">
                  <h3 class="font-title text-title-md text-on-surface truncate" dir="auto">{ch.name}</h3>
                  <span class="font-mono text-mono-sm text-primary block truncate">
                    Voice: {ch.linked_voice?.name ?? "Unlinked"}
                  </span>
                </div>
              </div>
              <p dir="auto" class="font-body text-body-md text-on-surface-variant line-clamp-2">{ch.description || "Character profile"}</p>
            </button>

            <div class="pt-gutter-sm border-t border-outline-variant flex items-center justify-between gap-2 w-full">
              <span class="font-label text-label-sm text-outline truncate">
                {ch.default_instructions ? `Default: ${ch.default_instructions}` : "No default cue"} · {ch.language}
              </span>
              <div class="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onclick={() => { consultedCharacter = ch; }}
                  title="View character profile & full photo"
                  class="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-surface-container-high border border-outline-variant hover:border-primary font-label text-label-sm text-primary"
                >
                  <StitchIcon name="visibility" class="w-3.5 h-3.5" />
                  <span>View</span>
                </button>
                <button
                  type="button"
                  onclick={() => loadCharacter(ch)}
                  title="Edit character"
                  class="p-1 rounded bg-surface-container-high border border-outline-variant hover:border-primary text-on-surface-variant hover:text-on-surface"
                >
                  <StitchIcon name="edit" class="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          </div>
        {/each}
      </div>
    {/if}
  </section>

  <!-- Right Details Editor (5 cols) -->
  <aside aria-label="Character details editor" class="lg:col-span-5 bg-surface-container-low p-gutter-xl flex flex-col justify-between gap-gutter-lg">
    <form onsubmit={saveProfile} class="flex flex-col gap-gutter-lg">
      <div class="flex items-center justify-between border-b border-outline-variant pb-gutter-md">
        <div class="flex items-center gap-gutter-md">
          {#if pendingAvatarPreview ?? avatarUrl}
            <img
              src={pendingAvatarPreview ?? avatarUrl}
              alt={name || "Character avatar"}
              class="w-12 h-12 rounded border border-outline-variant object-cover shrink-0 bg-surface-container-lowest"
            />
          {:else}
            <div
              class="w-12 h-12 rounded border border-outline-variant flex items-center justify-center font-headline text-title-md text-white shrink-0"
              style="background-color: {avatarColor};"
            >
              {(name || "NEW").slice(0, 2).toUpperCase()}
            </div>
          {/if}
          <div>
            <h2 class="font-headline text-headline-md text-on-surface">{creatingNew || !selectedId ? "New Character" : name}</h2>
            <span class="font-mono text-mono-sm text-outline">Character Profile Editor</span>
          </div>
        </div>
        {#if selectedId && !creatingNew}
          <div class="flex items-center gap-2">
            {#if currentEditingChar}
              <button
                type="button"
                onclick={() => { consultedCharacter = currentEditingChar; }}
                title="Consult profile & large photo"
                class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high text-primary border border-outline-variant hover:border-primary font-label text-label-md"
              >
                <StitchIcon name="visibility" class="w-4 h-4" />
                <span>View</span>
              </button>
            {/if}
            <button
              type="button"
              onclick={handleDelete}
              class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-error-container text-on-error-container border border-error/30 hover:bg-error hover:text-on-error font-label text-label-md"
            >
              <StitchIcon name="delete" class="w-4 h-4" />
              <span>{t.deleteLabel}</span>
            </button>
          </div>
        {/if}
      </div>

      <div class="flex flex-col gap-gutter-md">
        <div class="flex items-end gap-gutter-md">
          <label class="flex-1 flex flex-col gap-gutter-xs">
            <span class="font-label text-label-md text-on-surface-variant">Character Name *</span>
            <input type="text" required dir="auto" bind:value={name} placeholder="e.g. Narrator / الراوي" class="w-full rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface" />
          </label>
          <label class="flex flex-col gap-gutter-xs">
            <span class="font-label text-label-md text-on-surface-variant">Color</span>
            <input type="color" bind:value={avatarColor} class="w-12 h-9 rounded bg-surface-container-lowest border border-outline-variant p-0.5 cursor-pointer" />
          </label>
        </div>

        <div class="flex flex-wrap items-center justify-between gap-gutter-md rounded bg-surface-container border border-outline-variant px-3 py-2.5">
          <div class="flex items-center gap-gutter-md min-w-0">
            {#if pendingAvatarPreview ?? avatarUrl}
              <img
                src={pendingAvatarPreview ?? avatarUrl}
                alt="Character preview"
                class="w-10 h-10 rounded border border-outline-variant object-cover shrink-0 bg-surface-container-lowest"
              />
            {:else}
              <div
                class="w-10 h-10 rounded border border-outline-variant flex items-center justify-center font-headline text-title-sm text-white shrink-0"
                style="background-color: {avatarColor};"
              >
                {(name || "CH").slice(0, 2).toUpperCase()}
              </div>
            {/if}
            <div class="min-w-0">
              <div class="font-label text-label-md text-on-surface">Character Portrait Image</div>
              <div class="font-mono text-mono-sm text-outline">PNG, JPEG, WebP · Max 8 MiB</div>
            </div>
          </div>

          <div class="flex items-center gap-gutter-sm shrink-0">
            <input
              bind:this={avatarInputEl}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              onchange={handleAvatarPicked}
              class="hidden"
            />
            <button
              type="button"
              disabled={uploadingAvatar}
              onclick={() => avatarInputEl?.click()}
              class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant hover:border-primary font-label text-label-md text-on-surface disabled:opacity-50"
            >
              <StitchIcon name="upload_file" class="w-4 h-4 text-primary" />
              <span>{uploadingAvatar ? "Uploading..." : (pendingAvatarPreview ?? avatarUrl) ? "Change Image" : "Add Image"}</span>
            </button>
            {#if pendingAvatarPreview ?? avatarUrl}
              <button
                type="button"
                disabled={uploadingAvatar}
                onclick={handleRemoveAvatar}
                class="px-2.5 py-1.5 rounded bg-error-container/60 border border-error/30 text-on-error-container hover:bg-error hover:text-on-error font-label text-label-sm disabled:opacity-50"
              >
                Remove
              </button>
            {/if}
          </div>
        </div>

        <label class="flex flex-col gap-gutter-xs">
          <span class="font-label text-label-md text-on-surface-variant">Description &amp; Role</span>
          <textarea rows="2" dir="auto" bind:value={description} class="w-full rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface"></textarea>
        </label>

        <label class="flex flex-col gap-gutter-xs">
          <span class="font-label text-label-md text-on-surface-variant">Linked Voice Identity</span>
          <select bind:value={voiceProfileId} class="w-full rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface">
            <option value="">-- Unlinked --</option>
            {#each voices as v (v.id)}
              <option value={v.id}>{v.name} ({v.origin} · {v.language})</option>
            {/each}
          </select>
        </label>

        <div class="grid grid-cols-1 md:grid-cols-2 gap-gutter-md">
          <LanguageSelector bind:value={language} label="Default Language" />
          <label class="flex flex-col gap-gutter-xs">
            <span class="font-label text-label-sm text-outline">Default Instructions / Cue</span>
            <input type="text" dir="auto" bind:value={defaultInstructions} placeholder="[calm] or [هادئ]" class="w-full rounded bg-surface-container-lowest border border-outline-variant px-3 py-1.5 font-body text-body-md text-on-surface" />
          </label>
        </div>

        <div class="grid grid-cols-3 gap-gutter-sm">
          <label class="flex flex-col gap-1">
            <span class="font-label text-label-sm text-outline">Temp</span>
            <input type="number" step="0.05" min="0" max="2" bind:value={temperature} class="w-full rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-1.5 font-mono text-mono-sm text-on-surface tabular-nums" />
          </label>
          <label class="flex flex-col gap-1">
            <span class="font-label text-label-sm text-outline">Top P</span>
            <input type="number" step="0.05" min="0.05" max="1" bind:value={topP} class="w-full rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-1.5 font-mono text-mono-sm text-on-surface tabular-nums" />
          </label>
          <label class="flex flex-col gap-1">
            <span class="font-label text-label-sm text-outline">Max Frames (~{((Number(maxNewFrames || 0) * 2048) / 44100).toFixed(1)}s)</span>
            <input type="number" min="1" max="2000" bind:value={maxNewFrames} class="w-full rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-1.5 font-mono text-mono-sm text-on-surface tabular-nums" />
          </label>
        </div>

        {#if linkedVoiceObj?.has_reference}
          <div class="bg-surface-container-lowest border border-outline-variant rounded p-gutter-md flex items-center justify-between gap-gutter-md">
            <button
              type="button"
              onclick={() => { if (previewAudio) { previewAudio.src = voicePreviewUrl(linkedVoiceObj!.id); void previewAudio.play(); } }}
              class="inline-flex items-center gap-2 font-label text-label-md text-primary hover:underline"
            >
              <StitchIcon name="play_arrow" class="w-4 h-4" />
              <span>Preview "{linkedVoiceObj.name}"</span>
            </button>
            <span class="font-mono text-mono-sm text-outline">{linkedVoiceObj.primary_recording?.duration_s.toFixed(1)}s WAV</span>
          </div>
        {/if}
      </div>

      <div class="flex items-center justify-between pt-2 border-t border-outline-variant">
        {#if selectedId && !creatingNew && voiceProfileId}
          <button
            type="button"
            onclick={() => onSpeakCharacter(selectedId!)}
            class="px-3.5 py-2 rounded bg-surface-container-high text-on-surface border border-outline-variant hover:border-primary font-label text-label-md"
          >
            Generate Audio
          </button>
        {:else}
          <span></span>
        {/if}
        <button
          type="submit"
          disabled={saving || !name.trim()}
          class="px-4 py-2 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-lg disabled:opacity-50"
        >
          {saving ? "Saving..." : t.saveCharacter}
        </button>
      </div>
    </form>
  </aside>
</div>

{#if consultedCharacter}
  <CharacterProfileModal
    character={consultedCharacter}
    {voices}
    onClose={() => { consultedCharacter = null; }}
    onEdit={(ch) => {
      consultedCharacter = null;
      loadCharacter(ch);
    }}
    onSpeak={onSpeakCharacter}
  />
{/if}

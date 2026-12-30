<script lang="ts">
  import { ApiClientError, cloneVoice } from "../lib/api";
  import type { ModelInfo, VoiceProfile } from "../lib/types";
  import LanguageSelector from "./LanguageSelector.svelte";
  import StitchIcon from "./StitchIcon.svelte";

  let {
    models = [],
    onVoiceCreated,
    onViewLibrary,
    onOpenStudio,
  }: {
    models?: ModelInfo[];
    onVoiceCreated: () => Promise<void>;
    onViewLibrary: () => void;
    onOpenStudio: (voiceId: string) => void;
  } = $props();

  let step = $state<1 | 2 | 3 | 4>(1);
  let targetModelId = $state("moss-tts-v1.5");
  let audioFile = $state<File | null>(null);
  let previewObjectUrl = $state<string | null>(null);
  let voiceName = $state("");
  let language = $state("auto");
  let gender = $state("unspecified");
  let transcript = $state("");
  let description = $state("");
  let styleTags = $state("");
  let ownerType = $state<"self" | "explicit_written_permission" | "public_domain">("self");
  let rightsHolder = $state("");
  let consentNotes = $state("");
  let consentAttested = $state(false);

  let encoding = $state(false);
  let errorMsg = $state<string | null>(null);
  let createdVoice = $state<VoiceProfile | null>(null);

  function selectFile(file: File | null) {
    errorMsg = null;
    if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
    audioFile = file;
    previewObjectUrl = file ? URL.createObjectURL(file) : null;
  }

  function handleFileInput(ev: Event) {
    const inp = ev.currentTarget as HTMLInputElement;
    selectFile(inp.files?.[0] ?? null);
  }

  function handleDrop(ev: DragEvent) {
    ev.preventDefault();
    const f = ev.dataTransfer?.files?.[0] ?? null;
    if (f) selectFile(f);
  }

  async function encodeAndSave() {
    errorMsg = null;
    if (!audioFile) {
      errorMsg = "Select a reference WAV, FLAC, or OGG audio file.";
      return;
    }
    if (!voiceName.trim() || !transcript.trim() || !rightsHolder.trim() || !consentAttested) {
      errorMsg = "Voice name, verbatim transcript, rights holder, and consent attestation are required.";
      return;
    }

    const fd = new FormData();
    fd.append("audio_file", audioFile);
    fd.append("model_id", targetModelId);
    fd.append("voice_name", voiceName.trim());
    fd.append("ref_text", transcript.trim());
    fd.append("consent_attested", "true");
    fd.append("owner_type", ownerType);
    fd.append("rights_holder", rightsHolder.trim());
    fd.append("consent_notes", consentNotes.trim());
    fd.append("language", language);
    fd.append("gender", gender);
    fd.append("style_tags", styleTags.trim());
    fd.append("description", description.trim());

    encoding = true;
    try {
      createdVoice = await cloneVoice(fd);
      await onVoiceCreated();
      step = 4;
    } catch (e) {
      errorMsg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
    } finally {
      encoding = false;
    }
  }

  function resetWizard() {
    selectFile(null);
    voiceName = "";
    language = "auto";
    gender = "unspecified";
    transcript = "";
    description = "";
    styleTags = "";
    ownerType = "self";
    rightsHolder = "";
    consentNotes = "";
    consentAttested = false;
    createdVoice = null;
    errorMsg = null;
    step = 1;
  }
</script>

<div class="w-full max-w-4xl mx-auto flex flex-col gap-gutter-xl">
  {#if errorMsg}
    <div class="bg-error-container/40 border border-error/40 text-on-error-container rounded-md px-gutter-lg py-gutter-md font-body text-body-md">
      {errorMsg}
    </div>
  {/if}

  <!-- 4-Step Indicator (Stitch voice_cloning_wizard/code.html) -->
  <div class="grid grid-cols-2 md:grid-cols-4 gap-gutter-md">
    {#each [
      { n: 1, label: "Step 1 of 4", title: "Upload Reference Audio" },
      { n: 2, label: "Step 2 of 4", title: "Voice Information" },
      { n: 3, label: "Step 3 of 4", title: "Authorization & Consent" },
      { n: 4, label: "Step 4 of 4", title: "DAC Encode & Save" },
    ] as item}
      <button
        type="button"
        onclick={() => { if (item.n < 4 || createdVoice) step = item.n as 1 | 2 | 3 | 4; }}
        class="text-start p-gutter-md rounded-md border flex flex-col gap-1 transition-colors duration-state-change {step === item.n ? 'bg-surface-container border-primary/50' : 'bg-surface-container-low border-outline-variant hover:border-surface-variant'}"
      >
        <span class="font-mono text-mono-sm {step === item.n ? 'text-primary' : 'text-outline'}">{item.label}</span>
        <span class="font-title text-title-sm {step === item.n ? 'text-on-surface' : 'text-on-surface-variant'}">{item.title}</span>
      </button>
    {/each}
  </div>

  {#if step === 1}
    <section class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-xl flex flex-col gap-gutter-lg">
      <div>
        <h2 class="font-headline text-headline-md text-on-surface">1. Upload Reference Audio</h2>
        <p class="font-body text-body-md text-on-surface-variant mt-1">Provide a clean recording (0.2–60 seconds) with a single speaker. Stored in application-managed paths only.</p>
      </div>

      <div
        role="region"
        ondragover={(e) => e.preventDefault()}
        ondrop={handleDrop}
        class="border border-dashed border-surface-variant rounded-md bg-surface-container-lowest p-gutter-xl flex flex-col items-center justify-center text-center gap-gutter-sm"
      >
        <StitchIcon name="upload_file" class="w-8 h-8 text-primary" />
        <p class="font-title text-title-md text-on-surface">Drop reference audio file here, or browse local disk</p>
        <p class="font-mono text-mono-sm text-outline">Supported: WAV, FLAC, OGG · 44.1 kHz / 48 kHz · Max 32 MiB</p>
        <label class="mt-2 px-4 py-1.5 rounded bg-surface-container-high text-on-surface border border-outline-variant hover:border-primary font-label text-label-md cursor-pointer">
          <span>Select Audio File</span>
          <input type="file" accept=".wav,.flac,.ogg,audio/wav,audio/flac,audio/ogg" onchange={handleFileInput} class="sr-only" />
        </label>
      </div>

      {#if audioFile}
        <div class="bg-surface-container-lowest border border-outline-variant rounded-md p-gutter-md flex flex-col gap-gutter-md">
          <div class="flex items-center justify-between">
            <div class="flex items-center gap-gutter-sm">
              <StitchIcon name="check_circle" class="w-[18px] h-[18px] text-success" />
              <span class="font-mono text-mono-md text-on-surface">{audioFile.name}</span>
            </div>
            <span class="font-mono text-mono-sm text-outline tabular-nums">{(audioFile.size / 1024).toFixed(1)} KiB</span>
          </div>
          {#if previewObjectUrl}
            <audio controls src={previewObjectUrl} class="w-full h-10"></audio>
          {/if}
        </div>
      {/if}

      <div class="flex items-center justify-end gap-gutter-sm pt-2">
        <button
          type="button"
          disabled={!audioFile}
          onclick={() => { step = 2; }}
          class="px-4 py-2 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-lg disabled:opacity-50"
        >
          Continue to Voice Info
        </button>
      </div>
    </section>
  {:else if step === 2}
    <section class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-xl flex flex-col gap-gutter-lg">
      <div>
        <h2 class="font-headline text-headline-md text-on-surface">2. Voice Information</h2>
        <p class="font-body text-body-md text-on-surface-variant mt-1">Upload once to create a unified voice identity usable across DRAMA 3 FP8, MOSS-TTS v1.5, S2-Pro, and DRAMA 3 Q4. The selected initial engine is encoded immediately.</p>
      </div>

      <div class="grid grid-cols-1 md:grid-cols-3 gap-gutter-lg">
        <label class="flex flex-col gap-gutter-xs">
          <span class="font-label text-label-md text-on-surface-variant">Initial Engine to Encode *</span>
          <select bind:value={targetModelId} class="rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface">
            {#if models.length === 0}
              <option value="drama-3">drama-3 (.codes.pt)</option>
              <option value="moss-tts-v1.5">moss-tts-v1.5 (.moss.npy)</option>
              <option value="fish-s2-pro">fish-s2-pro (.s2voice · Research Only)</option>
              <option value="drama-3-q4">drama-3-q4 (.q4.codes.pt)</option>
            {:else}
              {#each models as m (m.id)}
                <option value={m.id} disabled={!m.installed}>
                  {m.id} ({m.voice_profile_format ?? (m.id === "moss-tts-v1.5" ? ".moss.npy" : m.id === "fish-s2-pro" ? ".s2voice" : m.id === "drama-3-q4" ? ".q4.codes.pt" : ".codes.pt")}){m.commercial_allowed === false ? " · Research Only" : ""}
                </option>
              {/each}
            {/if}
          </select>
        </label>
        <label class="flex flex-col gap-gutter-xs">
          <span class="font-label text-label-md text-on-surface-variant">Voice Name *</span>
          <input type="text" bind:value={voiceName} placeholder="e.g. Arabic Studio Lead" class="rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface" />
        </label>

        <div>
          <LanguageSelector bind:value={language} label="Primary Language" />
        </div>
      </div>

      <label class="flex flex-col gap-gutter-xs">
        <span class="font-label text-label-md text-on-surface-variant">Verbatim Reference Transcript *</span>
        <textarea rows="3" dir="auto" bind:value={transcript} placeholder="Exact words spoken in the reference recording (any Unicode language)" class="rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface"></textarea>
      </label>

      <div class="grid grid-cols-1 md:grid-cols-2 gap-gutter-lg">
        <label class="flex flex-col gap-gutter-xs">
          <span class="font-label text-label-md text-on-surface-variant">Vocal Characteristic Tags</span>
          <input type="text" bind:value={styleTags} placeholder="warm, narration, bilingual" class="rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface" />
        </label>
        <label class="flex flex-col gap-gutter-xs">
          <span class="font-label text-label-md text-on-surface-variant">Vocal Register / Gender</span>
          <select bind:value={gender} class="rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface">
            <option value="unspecified">unspecified</option>
            <option value="female">female</option>
            <option value="male">male</option>
            <option value="neutral">neutral</option>
          </select>
        </label>
      </div>

      <label class="flex flex-col gap-gutter-xs">
        <span class="font-label text-label-md text-on-surface-variant">Acoustic Description</span>
        <textarea rows="2" dir="auto" bind:value={description} class="rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface"></textarea>
      </label>

      <div class="flex items-center justify-between pt-2">
        <button type="button" onclick={() => { step = 1; }} class="px-4 py-2 rounded bg-surface-container-high text-on-surface border border-outline-variant font-label text-label-lg">Back</button>
        <button
          type="button"
          disabled={!voiceName.trim() || !transcript.trim()}
          onclick={() => { step = 3; }}
          class="px-4 py-2 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-lg disabled:opacity-50"
        >
          Continue to Consent
        </button>
      </div>
    </section>
  {:else if step === 3}
    <section class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-xl flex flex-col gap-gutter-lg">
      <div>
        <h2 class="font-headline text-headline-md text-on-surface">3. Authorization &amp; Consent</h2>
        <p class="font-body text-body-md text-on-surface-variant mt-1">Voice cloning requires documented authorization stored locally in SQLite with the voice profile.</p>
      </div>

      <div class="bg-surface-container-lowest border border-warning/40 rounded-md p-gutter-lg flex items-start gap-gutter-md">
        <StitchIcon name="gavel" class="w-[22px] h-[22px] text-warning shrink-0" />
        <p class="font-body text-body-md text-on-surface-variant">You must own the submitted recording or hold documented permission from the speaker to synthesize their voice locally in PolyVox Studio.</p>
      </div>

      <div class="grid grid-cols-1 md:grid-cols-2 gap-gutter-lg">
        <label class="flex flex-col gap-gutter-xs">
          <span class="font-label text-label-md text-on-surface-variant">Authorization Basis</span>
          <select bind:value={ownerType} class="rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface">
            <option value="self">My Own Voice (self)</option>
            <option value="explicit_written_permission">Explicit Written Permission</option>
            <option value="public_domain">Public Domain / Open License</option>
          </select>
        </label>
        <label class="flex flex-col gap-gutter-xs">
          <span class="font-label text-label-md text-on-surface-variant">Rights Holder Full Name *</span>
          <input type="text" bind:value={rightsHolder} placeholder="Speaker or license holder" class="rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface" />
        </label>
      </div>

      <label class="flex flex-col gap-gutter-xs">
        <span class="font-label text-label-md text-on-surface-variant">Authorization Reference / Notes</span>
        <input type="text" bind:value={consentNotes} placeholder="e.g. Talent Release #2026-08" class="rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-mono text-mono-md text-on-surface" />
      </label>

      <label class="flex items-start gap-gutter-md p-gutter-md rounded bg-surface-container border border-outline-variant cursor-pointer">
        <input type="checkbox" bind:checked={consentAttested} class="mt-0.5 rounded bg-surface-container-lowest border-outline-variant text-accent" />
        <span class="font-body text-body-md text-on-surface">I confirm that I am the rights holder or hold documented permission from the speaker to clone this voice locally in PolyVox Studio.</span>
      </label>

      <div class="flex items-center justify-between pt-2">
        <button type="button" onclick={() => { step = 2; }} disabled={encoding} class="px-4 py-2 rounded bg-surface-container-high text-on-surface border border-outline-variant font-label text-label-lg">Back</button>
        <button
          type="button"
          disabled={encoding || !consentAttested || !rightsHolder.trim()}
          onclick={encodeAndSave}
          class="px-4 py-2 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-lg disabled:opacity-50"
        >
          {encoding ? "Encoding via DAC Codec..." : "Encode & Create Voice"}
        </button>
      </div>
    </section>
  {:else if step === 4 && createdVoice}
    <section class="bg-surface-container-low border border-outline-variant rounded-md p-gutter-xl flex flex-col gap-gutter-lg">
      <div class="flex items-center justify-between">
        <div>
          <h2 class="font-headline text-headline-md text-on-surface">4. Unified Voice Identity Created</h2>
          <p class="font-body text-body-md text-on-surface-variant mt-1">Voice "{createdVoice.name}" is now available in both DRAMA3 and S2-Pro with verified consent.</p>
        </div>
        <span class="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-sm bg-success-container text-on-success-container font-label text-label-sm">
          <span class="w-1.5 h-1.5 rounded-full bg-success" aria-hidden="true"></span>
          <span>Completed</span>
        </span>
      </div>

      <div class="bg-surface-container-lowest border border-outline-variant rounded-md p-gutter-lg flex flex-col gap-gutter-md">
        <div class="flex items-center justify-between">
          <span class="font-label text-label-md text-on-surface">DAC Codec Reference Tokens</span>
          <span class="font-mono text-mono-sm text-success tabular-nums">
            {createdVoice.primary_recording?.duration_s.toFixed(2) ?? "--"}s · {createdVoice.primary_recording?.sample_rate ?? 44100} Hz
          </span>
        </div>
        <div class="w-full h-2 rounded-full bg-surface-container-high overflow-hidden">
          <div class="h-full w-full bg-success rounded-full"></div>
        </div>
        <p class="font-mono text-mono-sm text-outline">
          Voice ID: {createdVoice.id} · SHA256: {createdVoice.primary_recording?.audio_sha256.slice(0, 16) ?? "--"}
        </p>
      </div>

      <div class="flex items-center justify-between pt-2">
        <button type="button" onclick={resetWizard} class="px-4 py-2 rounded bg-surface-container-high text-on-surface border border-outline-variant font-label text-label-lg">Clone Another Voice</button>
        <div class="flex items-center gap-gutter-sm">
          <button type="button" onclick={onViewLibrary} class="px-4 py-2 rounded bg-surface-container-high text-on-surface border border-outline-variant font-label text-label-lg">View in Library</button>
          <button type="button" onclick={() => onOpenStudio(createdVoice!.id)} class="px-4 py-2 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-lg">Open in Studio</button>
        </div>
      </div>
    </section>
  {/if}
</div>

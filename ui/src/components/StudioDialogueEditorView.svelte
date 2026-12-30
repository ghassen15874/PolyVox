<script lang="ts">
  import { onDestroy } from "svelte";
  import {
    ApiClientError,
    cancelJob,
    characterAvatarUrl,
    fetchJob,
    jobAudioUrl,
    submitSpeechAsync,
  } from "../lib/api";
  import type { TranslationKeys } from "../lib/i18n";
  import type { CharacterProfile, HealthResponse, ModelInfo, VoiceProfile } from "../lib/types";
  import StitchIcon from "./StitchIcon.svelte";

  interface DialogueSegment {
    uid: string;
    characterId: string;
    voiceId: string;
    cue: string;
    text: string;
    status: "draft" | "queued" | "running" | "completed" | "cancelled" | "failed";
    jobId: string | null;
    durationS: number | null;
    sampleRate: number | null;
    error: string | null;
  }

  let {
    t,
    models = [],
    health = null,
    voices,
    characters,
    onJobFinished,
    onAddCharacter,
  }: {
    t: TranslationKeys;
    models?: ModelInfo[];
    health?: HealthResponse | null;
    voices: VoiceProfile[];
    characters: CharacterProfile[];
    onJobFinished: () => Promise<void>;
    onAddCharacter: () => void;
  } = $props();

  let selectedModel = $state("drama-3");
  let modelManuallyPicked = $state(false);

  $effect(() => {
    if (!modelManuallyPicked && health?.active_model_id) {
      selectedModel = health.active_model_id;
    }
  });

  let segments = $state<DialogueSegment[]>([
    {
      uid: "seg-1",
      characterId: "",
      voiceId: "builtin_speaker_0",
      cue: "[calm]",
      text: "Hello! Welcome to the PolyVox dialogue studio.",
      status: "draft",
      jobId: null,
      durationS: null,
      sampleRate: null,
      error: null,
    },
  ]);

  let activeSegIdx = $state(0);
  let selectedVoiceId = $state("builtin_speaker_0");
  let temperature = $state(0.85);
  let topP = $state(0.9);
  let topK = $state(0);
  let maxNewFrames = $state(400);
  let seed = $state<number | "">(42);
  let errorMsg = $state<string | null>(null);
  let activeDockSegUid = $state<string | null>(null);
  let dockAudio = $state<HTMLAudioElement | null>(null);
  let pollHandle: number | null = null;
  let runningBatch = $state(false);

  $effect(() => {
    if (segments[0] && !segments[0].characterId && characters.length > 0) {
      segments[0].characterId = characters[0].id;
      segments[0].voiceId = characters[0].voice_profile_id ?? "builtin_speaker_0";
      selectedVoiceId = segments[0].voiceId;
    }
  });

  function addSegment() {
    const defChar = characters[0] ?? null;
    segments = [
      ...segments,
      {
        uid: `seg-${Date.now()}`,
        characterId: defChar?.id ?? "",
        voiceId: defChar?.voice_profile_id ?? selectedVoiceId,
        cue: defChar?.default_instructions ?? "",
        text: "",
        status: "draft",
        jobId: null,
        durationS: null,
        sampleRate: null,
        error: null,
      },
    ];
    activeSegIdx = segments.length - 1;
  }

  function updateSegment(uid: string, patch: Partial<DialogueSegment>) {
    segments = segments.map((s) => (s.uid === uid ? { ...s, ...patch } : s));
  }

  onDestroy(() => {
    if (pollHandle !== null) window.clearTimeout(pollHandle);
  });

  async function waitJobCompletion(segUid: string, jobId: string): Promise<void> {
    while (true) {
      const rec = await fetchJob(jobId);
      if (rec.status === "completed") {
        updateSegment(segUid, {
          status: "completed",
          durationS: rec.duration_s ?? Number(rec.result?.duration_s ?? 0),
          sampleRate: (rec.sample_rate ?? Number(rec.result?.sample_rate ?? 0)) || null,
          error: null,
        });
        activeDockSegUid = segUid;
        await onJobFinished();
        return;
      }
      if (rec.status === "cancelled" || rec.status === "failed") {
        updateSegment(segUid, {
          status: rec.status as "cancelled" | "failed",
          error: rec.error_message ?? rec.error?.message ?? rec.status,
        });
        await onJobFinished();
        return;
      }
      updateSegment(segUid, { status: rec.status === "running" ? "running" : "queued" });
      await new Promise<void>((resolve) => {
        pollHandle = window.setTimeout(() => resolve(), 700);
      });
    }
  }

  async function generateSingle(seg: DialogueSegment) {
    errorMsg = null;
    if (!seg.text.trim()) {
      errorMsg = "Segment text cannot be empty.";
      return;
    }
    const prompt = seg.cue.trim() && !seg.text.trim().startsWith(seg.cue.trim())
      ? `${seg.cue.trim()} ${seg.text}`
      : seg.text;

    try {
      updateSegment(seg.uid, { status: "queued", error: null });
      const res = await submitSpeechAsync({
        model: selectedModel,
        input: prompt,
        character_id: seg.characterId || null,
        voice_id: seg.characterId ? null : seg.voiceId,
        apply_character_defaults: false,
        temperature: Number(temperature),
        top_p: Number(topP),
        top_k: Number(topK),
        max_new_frames: Number(maxNewFrames),
        seed: seed === "" ? null : Number(seed),
      });
      updateSegment(seg.uid, { jobId: res.job_id });
      await waitJobCompletion(seg.uid, res.job_id);
    } catch (e) {
      const msg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
      errorMsg = msg;
      updateSegment(seg.uid, { status: "failed", error: msg });
    }
  }

  async function generateAll() {
    if (runningBatch) return;
    runningBatch = true;
    for (const seg of segments) {
      if (seg.text.trim() && seg.status !== "completed") {
        await generateSingle(seg);
      }
    }
    runningBatch = false;
  }

  async function cancelSegment(seg: DialogueSegment) {
    if (!seg.jobId) return;
    try {
      await cancelJob(seg.jobId);
    } catch (e) {
      errorMsg = e instanceof ApiClientError ? `${e.code}: ${e.message}` : String(e);
    }
  }

  let readySegments = $derived(segments.filter((s) => s.status === "completed" && s.jobId));
  let dockSeg = $derived(
    readySegments.find((s) => s.uid === activeDockSegUid) ?? readySegments[0] ?? null,
  );
</script>

<div class="flex flex-col -m-gutter-xl min-h-[calc(100vh-52px)]">
  <div class="flex-1 grid grid-cols-1 lg:grid-cols-12 min-w-0 border-b border-outline-variant">
    <!-- Left Panel: Scene Characters (3 cols matching Stitch studio_dialogue_editor/code.html) -->
    <section aria-label="Scene characters" class="lg:col-span-3 bg-surface-container-low border-e border-outline-variant flex flex-col justify-between p-gutter-lg">
      <div class="flex flex-col gap-gutter-md">
        <div class="flex items-center justify-between">
          <h2 class="font-title text-title-sm text-on-surface uppercase tracking-wider">{t.charactersTitle}</h2>
          <button type="button" onclick={onAddCharacter} class="inline-flex items-center gap-1 text-primary hover:text-on-surface font-label text-label-md">
            <StitchIcon name="add" class="w-4 h-4" />
            <span>Add</span>
          </button>
        </div>

        <div class="flex flex-col gap-gutter-sm">
          {#each characters as ch (ch.id)}
            <div class="bg-surface-container border border-outline-variant rounded-md p-gutter-md flex items-center gap-gutter-md">
              {#if characterAvatarUrl(ch)}
                <img
                  src={characterAvatarUrl(ch)}
                  alt={ch.name}
                  class="w-10 h-10 rounded shrink-0 border border-outline-variant object-cover bg-surface-container-lowest"
                />
              {:else}
                <div
                  class="w-10 h-10 rounded shrink-0 border border-outline-variant flex items-center justify-center font-headline text-title-sm text-white"
                  style="background-color: {ch.avatar_color};"
                >
                  {ch.name.slice(0, 2).toUpperCase()}
                </div>
              {/if}
              <div class="min-w-0 flex-1">
                <span class="font-title text-title-sm text-on-surface block truncate">{ch.name}</span>
                <p class="font-body text-body-sm text-on-surface-variant truncate">
                  Voice: {ch.linked_voice?.name ?? "Unlinked"}
                </p>
              </div>
            </div>
          {/each}
          {#if characters.length === 0}
            <p class="font-body text-body-sm text-outline">Add characters in Character Manager to assign lines.</p>
          {/if}
        </div>
      </div>

      <div class="pt-gutter-md border-t border-outline-variant flex flex-col gap-gutter-xs">
        <span class="font-label text-label-sm text-outline">Voice / Character Separation</span>
        <p class="font-body text-body-sm text-on-surface-variant">Characters bind persona defaults to any Voice ID in your local library.</p>
      </div>
    </section>

    <!-- Center Panel: Dialogue Script Segments (6 cols) -->
    <section aria-label="Dialogue script editor" class="lg:col-span-6 bg-surface p-gutter-xl flex flex-col gap-gutter-lg">
      <div class="flex items-center justify-between gap-gutter-md">
        <div class="min-w-0">
          <h2 class="font-headline text-headline-md text-on-surface">{t.studioDialogueTitle}</h2>
          <p class="font-body text-body-sm text-outline">{segments.length} segments · FIFO GPU queue via {selectedModel}</p>
        </div>
        <div class="flex items-center gap-gutter-sm shrink-0">
          <button
            type="button"
            onclick={addSegment}
            class="inline-flex items-center gap-gutter-xs px-3 py-1.5 rounded bg-surface-container-high text-on-surface border border-outline-variant hover:bg-surface-container-highest font-label text-label-md"
          >
            <StitchIcon name="add" class="w-4 h-4" />
            <span>{t.addSegment}</span>
          </button>
          <button
            type="button"
            disabled={runningBatch}
            onclick={generateAll}
            class="inline-flex items-center gap-gutter-xs px-3.5 py-1.5 rounded bg-accent text-on-accent hover:bg-primary-container hover:text-on-primary-container font-label text-label-md disabled:opacity-50"
          >
            <StitchIcon name="bolt" class="w-4 h-4" />
            <span>{t.generateAll}</span>
          </button>
        </div>
      </div>

      {#if errorMsg}
        <div class="bg-error-container/40 border border-error/40 text-on-error-container rounded px-gutter-md py-gutter-sm font-body text-body-sm">{errorMsg}</div>
      {/if}

      <div class="flex flex-col gap-gutter-md">
        {#each segments as seg, idx (seg.uid)}
          <article
            onclick={() => { activeSegIdx = idx; }}
            class="bg-surface-container-low border rounded-md p-gutter-lg flex flex-col gap-gutter-md {activeSegIdx === idx ? 'border-primary/50' : 'border-outline-variant'}"
          >
            <div class="flex flex-wrap items-center justify-between gap-gutter-sm">
              <div class="flex flex-wrap items-center gap-gutter-sm">
                <span class="font-mono text-mono-sm text-outline tabular-nums">#{String(idx + 1).padStart(2, "0")}</span>
                <select
                  value={seg.characterId}
                  onchange={(e) => {
                    const cid = (e.currentTarget as HTMLSelectElement).value;
                    const ch = characters.find((c) => c.id === cid);
                    updateSegment(seg.uid, {
                      characterId: cid,
                      voiceId: ch?.voice_profile_id ?? seg.voiceId,
                      cue: ch?.default_instructions ?? seg.cue,
                    });
                  }}
                  class="rounded bg-surface-container-high border border-outline-variant px-2.5 py-1 font-title text-title-sm text-on-surface"
                >
                  <option value="">Direct Voice ({voices.find((v) => v.id === seg.voiceId)?.name ?? "Default"})</option>
                  {#each characters as ch (ch.id)}
                    <option value={ch.id}>{ch.name}</option>
                  {/each}
                </select>
                <input
                  type="text"
                  dir="auto"
                  value={seg.cue}
                  oninput={(e) => updateSegment(seg.uid, { cue: (e.currentTarget as HTMLInputElement).value })}
                  placeholder="[calm] / [هادئ]"
                  class="w-32 rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-1 font-label text-label-md text-on-surface-variant"
                />
              </div>

              <span class="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-sm font-label text-label-sm {seg.status === 'completed' ? 'bg-success-container text-on-success-container' : seg.status === 'running' ? 'bg-secondary-container text-on-secondary-container' : seg.status === 'queued' ? 'bg-warning-container text-on-warning-container' : seg.status === 'failed' ? 'bg-error-container text-on-error-container' : 'bg-surface-container-high text-on-surface-variant'}">
                {seg.status}
              </span>
            </div>

            <textarea
              rows="2"
              dir="auto"
              value={seg.text}
              oninput={(e) => updateSegment(seg.uid, { text: (e.currentTarget as HTMLTextAreaElement).value })}
              placeholder="Dialogue line in any Unicode language..."
              class="w-full rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-body text-body-lg text-on-surface focus:border-primary"
            ></textarea>

            <div class="flex items-center justify-between">
              <span class="font-mono text-mono-sm text-outline tabular-nums">
                {#if seg.durationS}
                  {seg.durationS.toFixed(2)}s WAV
                {:else if seg.error}
                  <span class="text-error">{seg.error}</span>
                {:else}
                  Ready
                {/if}
              </span>
              {#if seg.status === "running" || seg.status === "queued"}
                <button
                  type="button"
                  onclick={() => cancelSegment(seg)}
                  class="inline-flex items-center gap-1.5 px-3 py-1 rounded bg-surface-container-high text-on-surface border border-outline-variant hover:border-error font-label text-label-md"
                >
                  <StitchIcon name="close" class="w-4 h-4" />
                  <span>{t.cancelJob}</span>
                </button>
              {:else}
                <button
                  type="button"
                  onclick={() => generateSingle(seg)}
                  class="inline-flex items-center gap-1.5 px-3 py-1 rounded bg-surface-container-high text-on-surface border border-outline-variant hover:border-primary font-label text-label-md"
                >
                  <StitchIcon name={seg.status === "completed" ? "refresh" : "play_arrow"} class="w-4 h-4" />
                  <span>{t.generateSegment}</span>
                </button>
              {/if}
            </div>
          </article>
        {/each}
      </div>
    </section>

    <!-- Right Panel: Generation Settings (3 cols) -->
    <aside class="lg:col-span-3 bg-surface-container-low border-s border-outline-variant p-gutter-lg flex flex-col gap-gutter-lg">
      <div class="flex items-center justify-between">
        <h2 class="font-title text-title-sm text-on-surface uppercase tracking-wider">{t.generationSettings}</h2>
        <span class="font-mono text-mono-sm text-primary">{selectedModel}</span>
      </div>

      <div class="flex flex-col gap-gutter-md">
        <label class="flex flex-col gap-gutter-xs">
          <span class="font-label text-label-md text-on-surface-variant">{t.inferenceModel}</span>
          <select
            value={selectedModel}
            onchange={(e) => {
              selectedModel = (e.currentTarget as HTMLSelectElement).value;
              modelManuallyPicked = true;
            }}
            class="w-full rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface"
          >
            {#if models.length === 0}
              <option value="drama-3">drama-3</option>
              <option value="drama-3-q4">drama-3-q4</option>
              <option value="moss-tts-v1.5">moss-tts-v1.5</option>
              <option value="fish-s2-pro">fish-s2-pro</option>
            {:else}
              {#each models as m (m.id)}
                <option value={m.id}>{m.display_name ?? m.id}{m.installed ? "" : " (Not Downloaded)"}</option>
              {/each}
            {/if}
          </select>
        </label>
        <label class="flex flex-col gap-gutter-xs">
          <span class="font-label text-label-md text-on-surface-variant">Fallback Voice</span>
          <select bind:value={selectedVoiceId} class="w-full rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 font-body text-body-md text-on-surface">
            {#each voices as v (v.id)}
              <option value={v.id}>{v.name}</option>
            {/each}
          </select>
        </label>

        <div class="flex flex-col gap-1.5">
          <div class="flex items-center justify-between">
            <label for="st-temp" class="font-label text-label-md text-on-surface-variant">Temperature</label>
            <span class="font-mono text-mono-md text-on-surface tabular-nums">{temperature}</span>
          </div>
          <input id="st-temp" type="range" min="0.0" max="1.5" step="0.05" bind:value={temperature} class="w-full accent-primary-container h-1.5" />
        </div>

        <div class="flex flex-col gap-1.5">
          <div class="flex items-center justify-between">
            <label for="st-topp" class="font-label text-label-md text-on-surface-variant">Top P</label>
            <span class="font-mono text-mono-md text-on-surface tabular-nums">{topP}</span>
          </div>
          <input id="st-topp" type="range" min="0.1" max="1.0" step="0.05" bind:value={topP} class="w-full accent-primary-container h-1.5" />
        </div>

        <label class="flex flex-col gap-1">
          <span class="font-label text-label-sm text-outline">Max Frames ({maxNewFrames} max)</span>
          <input type="number" min="1" max="2000" bind:value={maxNewFrames} class="w-full rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-1.5 font-mono text-mono-sm text-on-surface tabular-nums" />
        </label>

        <label class="flex flex-col gap-1">
          <span class="font-label text-label-sm text-outline">Deterministic Seed</span>
          <input type="number" bind:value={seed} class="w-full rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-1.5 font-mono text-mono-sm text-on-surface tabular-nums" />
        </label>
      </div>
    </aside>
  </div>

  <!-- Bottom Panel: Audio Output Dock (Stitch studio_dialogue_editor/code.html) -->
  <section aria-label="Audio output dock" class="bg-surface-container-lowest p-gutter-lg flex flex-col gap-gutter-md">
    <div class="flex flex-wrap items-center justify-between gap-gutter-md">
      <div class="flex items-center gap-gutter-md">
        <h2 class="font-title text-title-md text-on-surface">{t.audioOutput}</h2>
        <span class="font-mono text-mono-sm text-outline tabular-nums">
          {readySegments.length} / {segments.length} segments ready · {dockSeg?.sampleRate ? `${(dockSeg.sampleRate / 1000).toFixed(1)} kHz WAV` : "Native WAV"}
        </span>
      </div>
      {#if dockSeg && dockSeg.jobId}
        <a
          href={jobAudioUrl(dockSeg.jobId)}
          download="{dockSeg.jobId}.wav"
          class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-accent text-on-accent font-label text-label-md"
        >
          <StitchIcon name="download" class="w-4 h-4" />
          <span>{t.downloadWav}</span>
        </a>
      {/if}
    </div>

    {#if dockSeg && dockSeg.jobId}
      <div class="grid grid-cols-1 md:grid-cols-12 gap-gutter-lg items-center bg-surface-container-low border border-outline-variant rounded-md p-gutter-md">
        <div class="md:col-span-4 flex flex-col gap-1.5 border-e border-outline-variant pe-gutter-md">
          {#each readySegments as rs (rs.uid)}
            <button
              type="button"
              onclick={() => { activeDockSegUid = rs.uid; }}
              class="flex items-center justify-between px-2 py-1.5 rounded text-start {dockSeg.uid === rs.uid ? 'bg-surface-container border border-primary/40' : 'bg-surface-container-lowest'}"
            >
              <span class="font-label text-label-md text-on-surface truncate">{rs.text.slice(0, 28)}</span>
              <span class="font-mono text-mono-sm text-primary tabular-nums">{rs.durationS?.toFixed(1) ?? "--"}s</span>
            </button>
          {/each}
        </div>
        <div class="md:col-span-8">
          <audio bind:this={dockAudio} controls src={jobAudioUrl(dockSeg.jobId)} class="w-full h-10"></audio>
        </div>
      </div>
    {/if}
  </section>
</div>

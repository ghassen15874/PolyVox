<script lang="ts">
  import { onMount } from "svelte";
  import CharacterManagerView from "./components/CharacterManagerView.svelte";
  import DashboardView from "./components/DashboardView.svelte";
  import GenerateAudioView from "./components/GenerateAudioView.svelte";
  import GenerationHistoryView from "./components/GenerationHistoryView.svelte";
  import ModelManagerView from "./components/ModelManagerView.svelte";
  import SettingsView from "./components/SettingsView.svelte";
  import StitchIcon from "./components/StitchIcon.svelte";
  import StudioDialogueEditorView from "./components/StudioDialogueEditorView.svelte";
  import VoiceCloningWizardView from "./components/VoiceCloningWizardView.svelte";
  import VoiceLibraryView from "./components/VoiceLibraryView.svelte";
  import {
    fetchCharacters,
    fetchHealth,
    fetchModelDownloads,
    fetchModels,
    fetchRecentJobs,
    fetchVoices,
    getDesktopBackendStatus,
  } from "./lib/api";
  import {
    applyDocumentLocale,
    loadInitialLocale,
    SUPPORTED_UI_LOCALES,
    TRANSLATIONS,
    type UiLocale,
  } from "./lib/i18n";
  import type {
    CharacterProfile,
    DesktopBackendStatus,
    HealthResponse,
    JobRecord,
    ModelDownloadState,
    ModelInfo,
    VoiceProfile,
  } from "./lib/types";

  type NavTab =
    | "dashboard"
    | "generate"
    | "voices"
    | "clone"
    | "characters"
    | "studio"
    | "history"
    | "models"
    | "settings";

  let activeTab = $state<NavTab>("dashboard");
  let locale = $state<UiLocale>("en");
  let t = $derived(TRANSLATIONS[locale]);

  let health = $state<HealthResponse | null>(null);
  let models = $state<ModelInfo[]>([]);
  let voices = $state<VoiceProfile[]>([]);
  let characters = $state<CharacterProfile[]>([]);
  let jobs = $state<JobRecord[]>([]);
  let modelDownloads = $state<ModelDownloadState[]>([]);
  let diskFreeBytes = $state<number>(0);
  let backendStatus = $state<DesktopBackendStatus | null>(null);
  let apiError = $state<string | null>(null);

  let preselectedTarget = $state<{
    kind: "voice" | "character";
    id: string;
    modelId?: string;
    seedText?: string;
    language?: string;
  } | null>(null);

  const navItems: { id: NavTab; icon: string; label: () => string }[] = [
    { id: "dashboard", icon: "dashboard", label: () => t.navDashboard },
    { id: "generate", icon: "graphic_eq", label: () => t.navGenerateAudio },
    { id: "voices", icon: "record_voice_over", label: () => t.navVoiceLibrary },
    { id: "clone", icon: "mic", label: () => t.navVoiceCloning },
    { id: "characters", icon: "groups", label: () => t.navCharacters },
    { id: "studio", icon: "view_timeline", label: () => t.navStudioDialogue },
    { id: "history", icon: "history", label: () => t.navHistory },
    { id: "models", icon: "cloud_download", label: () => t.navModels },
    { id: "settings", icon: "settings", label: () => t.navSettings },
  ];

  let activePageTitle = $derived.by(() => {
    const item = navItems.find((n) => n.id === activeTab);
    return item ? item.label() : t.navDashboard;
  });

  let activePageSubtitle = $derived.by(() => {
    if (activeTab === "dashboard") return t.subDashboard;
    if (activeTab === "generate") return t.subGenerateAudio;
    if (activeTab === "voices") return t.subVoiceLibrary;
    if (activeTab === "clone") return t.subVoiceCloning;
    if (activeTab === "characters") return t.subCharacters;
    if (activeTab === "studio") return t.subStudioDialogue;
    if (activeTab === "history") return t.subHistory;
    if (activeTab === "models") return t.subModels;
    return t.subSettings;
  });

  function setLocale(next: UiLocale) {
    locale = next;
    applyDocumentLocale(next);
  }

  async function refreshDownloadsOnly() {
    try {
      const dlResp = await fetchModelDownloads();
      modelDownloads = dlResp.downloads ?? [];
      diskFreeBytes = dlResp.disk_free_bytes ?? 0;
    } catch {
      // ignore background poll errors if main poll handles apiError
    }
  }

  async function refreshAll() {
    try {
      const [h, m, v, c, j, dl] = await Promise.all([
        fetchHealth(),
        fetchModels(),
        fetchVoices(),
        fetchCharacters(),
        fetchRecentJobs(30),
        fetchModelDownloads().catch(() => ({ downloads: [], disk_free_bytes: 0 })),
      ]);
      health = h;
      models = m;
      voices = v;
      characters = c;
      jobs = j;
      modelDownloads = dl.downloads ?? [];
      diskFreeBytes = dl.disk_free_bytes ?? 0;
      apiError = null;
    } catch (e) {
      apiError = e instanceof Error ? e.message : "Local backend unreachable on 127.0.0.1:8765";
    }
  }

  function handleNavigate(tab: string) {
    activeTab = (tab as NavTab) ?? "dashboard";
  }

  function handleSelectVoiceForGenerate(voiceId: string) {
    const v = voices.find((item) => item.id === voiceId);
    const engines = v?.available_engines ?? (v?.model_id && v.model_id !== "unified" ? [v.model_id] : ["drama-3"]);
    const preferredModel = activeModelId && engines.includes(activeModelId) ? activeModelId : engines[0];
    preselectedTarget = { kind: "voice", id: voiceId, modelId: preferredModel };
    activeTab = "generate";
  }

  function handleSelectCharacterForGenerate(characterId: string) {
    const c = characters.find((item) => item.id === characterId);
    const engines = c?.linked_voice?.available_engines ?? (c?.linked_voice?.model_id && c.linked_voice.model_id !== "unified" ? [c.linked_voice.model_id] : undefined);
    const preferredModel = engines ? (activeModelId && engines.includes(activeModelId) ? activeModelId : engines[0]) : undefined;
    preselectedTarget = { kind: "character", id: characterId, modelId: preferredModel };
    activeTab = "generate";
  }

  function handleRegenerateJob(job: JobRecord) {
    preselectedTarget = {
      kind: job.character_id ? "character" : "voice",
      id: job.character_id ?? job.voice_id ?? voices[0]?.id ?? "builtin_speaker_0",
      modelId: job.model_id,
      seedText: job.input_text,
      language: job.language ?? "auto",
    };
    activeTab = "generate";
  }

  onMount(() => {
    const initial = loadInitialLocale();
    locale = initial;
    applyDocumentLocale(initial);

    getDesktopBackendStatus().then((status) => {
      backendStatus = status;
      if (status.startup_error && !apiError) {
        apiError = status.startup_error;
      }
    });

    refreshAll();
    const timer = window.setInterval(refreshAll, 5000);
    const dlTimer = window.setInterval(() => {
      if (activeTab === "models" || modelDownloads.some((d) => d.active || d.status === "downloading")) {
        void refreshDownloadsOnly();
      }
    }, 1200);
    return () => {
      window.clearInterval(timer);
      window.clearInterval(dlTimer);
    };
  });

  let liveGpuUsedMib = $derived(health?.gpu_live?.used_mib ?? 0);
  let workerAllocMib = $derived(health?.worker_health?.cuda_allocated_mib ?? 0);
  let allocMib = $derived(liveGpuUsedMib > 0 ? liveGpuUsedMib : workerAllocMib);
  let totalGpuMib = $derived(
    (health?.gpu_live?.total_mib ?? 0) > 0
      ? (health?.gpu_live?.total_mib ?? 0)
      : (health?.host?.gpu_total_mib ?? 0),
  );
  let hasCuda = $derived(health?.host?.has_cuda ?? health?.worker_health?.cuda_available ?? false);
  let activeModelId = $derived(
    health?.active_model_id ?? health?.worker_health?.model_id ?? models.find((m) => m.active)?.id ?? null,
  );
</script>

<div class="flex h-screen w-screen overflow-hidden bg-surface text-on-surface font-body antialiased selection:bg-primary selection:text-on-primary">
  <!-- Stitch 240px Fixed Sidebar (Logical border-e supports LTR & Arabic RTL seamlessly) -->
  <aside class="w-[240px] shrink-0 bg-surface-container-lowest border-e border-outline-variant flex flex-col justify-between h-full">
    <div class="p-gutter-lg flex flex-col gap-gutter-xl">
      <!-- Brand Header -->
      <div class="flex items-center gap-3 px-1">
        <div class="w-9 h-9 flex items-center justify-center shrink-0" aria-hidden="true">
          <svg viewBox="0 0 128 128" fill="none" class="w-9 h-9">
            <defs>
              <linearGradient id="pv-nav-bg" x1="16" y1="12" x2="112" y2="116" gradientUnits="userSpaceOnUse">
                <stop offset="0%" stop-color="#0F172A"/>
                <stop offset="100%" stop-color="#17153B"/>
              </linearGradient>
              <linearGradient id="pv-nav-border" x1="14" y1="10" x2="114" y2="118" gradientUnits="userSpaceOnUse">
                <stop offset="0%" stop-color="#22D3EE"/>
                <stop offset="50%" stop-color="#6366F1"/>
                <stop offset="100%" stop-color="#A855F7"/>
              </linearGradient>
              <linearGradient id="pv-nav-wave" x1="30" y1="36" x2="98" y2="92" gradientUnits="userSpaceOnUse">
                <stop offset="0%" stop-color="#22D3EE"/>
                <stop offset="100%" stop-color="#C084FC"/>
              </linearGradient>
            </defs>
            <path d="M64 8 L112 34 C115.5 36 117.5 39.5 117.5 43.5 V84.5 C117.5 88.5 115.5 92 112 94 L64 120 L16 94 C12.5 92 10.5 88.5 10.5 84.5 V43.5 C10.5 39.5 12.5 36 16 34 Z" fill="url(#pv-nav-bg)" stroke="url(#pv-nav-border)" stroke-width="5" stroke-linejoin="round"/>
            <rect x="33" y="54" width="7" height="22" rx="3.5" fill="url(#pv-nav-wave)" opacity="0.85"/>
            <rect x="46.5" y="42" width="7" height="46" rx="3.5" fill="url(#pv-nav-wave)"/>
            <rect x="60.5" y="31" width="7" height="68" rx="3.5" fill="url(#pv-nav-wave)"/>
            <rect x="74.5" y="42" width="7" height="46" rx="3.5" fill="url(#pv-nav-wave)"/>
            <rect x="88" y="54" width="7" height="22" rx="3.5" fill="url(#pv-nav-wave)" opacity="0.85"/>
          </svg>
        </div>
        <div class="min-w-0">
          <div class="font-headline text-title-md text-on-surface leading-tight truncate">{t.appName}</div>
          <div class="font-mono text-label-sm text-on-surface-variant">v0.3 • Local Multi-Engine</div>
        </div>
      </div>

      <!-- Navigation List -->
      <nav class="flex flex-col gap-1" aria-label="Main navigation">
        {#each navItems as item (item.id)}
          {@const active = activeTab === item.id}
          <button
            type="button"
            data-nav-tab={item.id}
            onclick={() => (activeTab = item.id)}
            class={`w-full flex items-center gap-3 px-3 py-2 rounded text-start font-label text-label-lg transition-colors duration-state-change ${
              active
                ? "bg-secondary-container text-on-secondary-container"
                : "text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface"
            }`}
          >
            <StitchIcon name={item.icon} class="w-[18px] h-[18px] shrink-0" />
            <span class="truncate">{item.label()}</span>
          </button>
        {/each}
      </nav>
    </div>

    <!-- Bottom Sidebar Local Telemetry Block (Matches Stitch dashboard/code.html) -->
    <div class="p-gutter-lg border-t border-outline-variant bg-surface-container-lowest">
      <div class="rounded bg-surface-container border border-outline-variant/80 p-3 flex flex-col gap-2">
        <div class="flex items-center justify-between text-label-sm">
          <span class="text-on-surface-variant">{t.activeModel}</span>
          <span class={`font-mono font-medium ${activeModelId ? "text-primary" : "text-on-surface-variant"}`}>
            {activeModelId ?? "None (Idle)"}
          </span>
        </div>
        <div class="flex items-center justify-between text-label-sm">
          <span class="text-on-surface-variant">{t.backend}</span>
          <span class="font-mono text-on-surface">127.0.0.1:8765</span>
        </div>
        <div class="flex items-center justify-between text-label-sm">
          <span class="text-on-surface-variant">{t.gpuVram}</span>
          <span class="font-mono text-on-surface">
            {#if hasCuda}
              {allocMib.toFixed(0)} MiB / {totalGpuMib > 0 ? `${(totalGpuMib / 1024).toFixed(1)} GiB` : "CUDA"}
            {:else}
              CPU-Only
            {/if}
          </span>
        </div>
      </div>
    </div>
  </aside>

  <!-- Main Workspace Column -->
  <div class="flex-1 flex flex-col min-w-0 h-full overflow-hidden">
    <!-- Stitch 52px Top Context Bar -->
    <header class="h-[52px] shrink-0 bg-surface-container-lowest border-b border-outline-variant px-gutter-xl flex items-center justify-between gap-gutter-md">
      <div class="flex items-center gap-2.5 min-w-0">
        <h1 class="font-headline text-title-lg text-on-surface truncate">{activePageTitle}</h1>
        <span class="text-on-surface-variant/50 hidden sm:inline">/</span>
        <span class="font-body text-body-md text-on-surface-variant truncate hidden sm:inline">
          {activePageSubtitle}
        </span>
      </div>

      <div class="flex items-center gap-gutter-sm shrink-0">
        <!-- Engine Status Pill -->
        <div
          class={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-sm font-label text-label-sm ${
            !health
              ? "bg-error-container text-on-error-container"
              : health.memory_pressure_ok
                ? "bg-success-container text-on-success-container"
                : "bg-warning-container text-on-warning-container"
          }`}
        >
          <span class="w-1.5 h-1.5 rounded-full bg-current"></span>
          <span>
            {!health ? t.engineOffline : health.memory_pressure_ok ? t.engineReady : t.enginePressure}
          </span>
        </div>

        <!-- Model Pill -->
        <div
          title={activeModelId ? `Loaded engine: ${activeModelId}` : "No GPU engine loaded yet"}
          class={`hidden md:inline-flex items-center px-2.5 py-1 rounded-sm bg-surface-container-high border border-outline-variant font-mono text-label-sm ${
            activeModelId ? "text-on-surface" : "text-on-surface-variant"
          }`}
        >
          {activeModelId ?? "No model loaded"}
        </div>

        <!-- Quick UI Locale Toggle (EN | AR | FR) - changes UI chrome only, never speech input -->
        <div class="inline-flex items-center rounded border border-outline-variant bg-surface-container-high p-0.5" role="group" aria-label={t.uiLanguage}>
          {#each SUPPORTED_UI_LOCALES as item}
            <button
              type="button"
              data-locale={item.code}
              onclick={() => setLocale(item.code)}
              class={`px-2 py-0.5 rounded-sm font-label text-label-sm transition-colors ${
                locale === item.code
                  ? "bg-accent text-on-accent"
                  : "text-on-surface-variant hover:text-on-surface"
              }`}
            >
              {item.code === "ar" ? "عربي" : item.code.toUpperCase()}
            </button>
          {/each}
        </div>

        <button
          type="button"
          onclick={() => (activeTab = "settings")}
          title={t.navSettings}
          class="p-1.5 rounded bg-surface-container-high border border-outline-variant text-on-surface-variant hover:text-on-surface hover:border-primary transition-colors"
        >
          <StitchIcon name="settings" class="w-4 h-4" />
        </button>
      </div>
    </header>

    <!-- Scrollable Active Page Surface -->
    <main class="flex-1 overflow-y-auto p-gutter-xl">
      {#if activeTab === "dashboard"}
        <DashboardView
          {t}
          {health}
          {models}
          {voices}
          {characters}
          {jobs}
          {backendStatus}
          {apiError}
          onNavigate={handleNavigate}
          onSelectVoice={handleSelectVoiceForGenerate}
          onSelectCharacter={handleSelectCharacterForGenerate}
        />
      {:else if activeTab === "generate"}
        <GenerateAudioView
          {t}
          {models}
          {modelDownloads}
          {voices}
          {characters}
          {health}
          {preselectedTarget}
          onJobFinished={refreshAll}
          onViewHistory={() => (activeTab = "history")}
          onOpenModels={() => (activeTab = "models")}
        />
      {:else if activeTab === "voices"}
        <VoiceLibraryView
          {t}
          {voices}
          onRefresh={refreshAll}
          onOpenCloneWizard={() => (activeTab = "clone")}
          onSelectForStudio={handleSelectVoiceForGenerate}
        />
      {:else if activeTab === "clone"}
        <VoiceCloningWizardView
          {models}
          onVoiceCreated={refreshAll}
          onViewLibrary={() => (activeTab = "voices")}
          onOpenStudio={(voiceId) => {
            const v = voices.find((item) => item.id === voiceId);
            preselectedTarget = { kind: "voice", id: voiceId, modelId: v?.model_id };
            activeTab = "generate";
          }}
        />
      {:else if activeTab === "characters"}
        <CharacterManagerView
          {t}
          {characters}
          {voices}
          onRefresh={refreshAll}
          onSpeakCharacter={handleSelectCharacterForGenerate}
        />
      {:else if activeTab === "studio"}
        <StudioDialogueEditorView
          {t}
          {models}
          {health}
          {voices}
          {characters}
          onJobFinished={refreshAll}
          onAddCharacter={() => (activeTab = "characters")}
        />
      {:else if activeTab === "history"}
        <GenerationHistoryView
          {t}
          {jobs}
          {voices}
          {characters}
          onRefresh={refreshAll}
          onRegenerateJob={handleRegenerateJob}
        />
      {:else if activeTab === "models"}
        <ModelManagerView
          {t}
          {models}
          downloads={modelDownloads}
          {diskFreeBytes}
          onRefresh={refreshAll}
          onUseModel={(modelId) => {
            preselectedTarget = {
              kind: "voice",
              id: voices.find((v) => v.available_engines?.includes(modelId))?.id ?? voices[0]?.id ?? "builtin_speaker_0",
              modelId,
            };
            activeTab = "generate";
          }}
        />
      {:else}
        <SettingsView
          {t}
          {locale}
          onChangeLocale={setLocale}
          {health}
          {models}
          voicesCount={voices.length}
          {backendStatus}
          onRunDiagnostics={refreshAll}
        />
      {/if}
    </main>
  </div>
</div>

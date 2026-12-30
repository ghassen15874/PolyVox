<script lang="ts">
  import { SPEECH_LANGUAGES, type LanguageOption } from "../lib/languages";
  import StitchIcon from "./StitchIcon.svelte";

  let {
    value = $bindable("auto"),
    detectedHint = "",
    label = "Speech Language",
    searchPlaceholder = "Search 83 languages...",
  }: {
    value: string;
    detectedHint?: string;
    label?: string;
    searchPlaceholder?: string;
  } = $props();

  let open = $state(false);
  let query = $state("");

  let currentOption = $derived(
    SPEECH_LANGUAGES.find((l) => l.code === value) ?? SPEECH_LANGUAGES[0],
  );

  let filtered = $derived(
    SPEECH_LANGUAGES.filter((l) => {
      if (!query.trim()) return true;
      const q = query.trim().toLowerCase();
      return (
        l.name.toLowerCase().includes(q) ||
        l.nativeName.toLowerCase().includes(q) ||
        l.code.toLowerCase().includes(q)
      );
    }),
  );

  function choose(opt: LanguageOption) {
    value = opt.code;
    open = false;
    query = "";
  }
</script>

<div class="relative">
  <div class="flex items-center justify-between mb-1">
    <span class="font-label text-label-sm text-outline">{label}</span>
    {#if value === "auto" && detectedHint}
      <span class="font-mono text-mono-sm text-tertiary">{detectedHint}</span>
    {/if}
  </div>

  <button
    type="button"
    onclick={() => { open = !open; }}
    class="w-full rounded bg-surface-container-lowest border border-outline-variant px-3 py-1.5 flex items-center justify-between gap-2 text-start font-body text-body-md text-on-surface hover:border-primary focus:border-primary focus:outline-none"
  >
    <span class="truncate">
      {currentOption.name}
      <span class="font-mono text-mono-sm text-outline ms-1">({currentOption.code})</span>
    </span>
    <StitchIcon name="expand_more" class="w-4 h-4 text-outline shrink-0" />
  </button>

  {#if open}
    <div class="absolute z-40 mt-1 w-full rounded-md bg-surface-container-high border border-surface-variant shadow-lg p-2 flex flex-col gap-1.5">
      <div class="relative">
        <span class="absolute start-2.5 top-1/2 -translate-y-1/2 text-outline pointer-events-none">
          <StitchIcon name="search" class="w-3.5 h-3.5" />
        </span>
        <input
          type="search"
          bind:value={query}
          placeholder={searchPlaceholder}
          class="w-full rounded bg-surface-container-lowest border border-outline-variant ps-8 pe-2.5 py-1 font-body text-body-sm text-on-surface placeholder:text-outline focus:border-primary focus:outline-none"
        />
      </div>

      <div class="max-h-56 overflow-y-auto flex flex-col gap-0.5">
        {#each filtered as opt (opt.code)}
          <button
            type="button"
            onclick={() => choose(opt)}
            class="w-full text-start px-2.5 py-1.5 rounded-sm flex items-center justify-between gap-2 text-body-sm hover:bg-surface-container-highest {opt.code === value ? 'bg-surface-container text-primary' : 'text-on-surface'}"
          >
            <span class="truncate">{opt.name} · <span class="text-on-surface-variant">{opt.nativeName}</span></span>
            <span class="font-mono text-mono-sm text-outline shrink-0">{opt.code}</span>
          </button>
        {/each}
        {#if filtered.length === 0}
          <div class="px-2.5 py-2 font-body text-body-sm text-outline">No matching language</div>
        {/if}
      </div>
    </div>
  {/if}
</div>

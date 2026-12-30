# DRAMA3 — Product & Studio UX Specification

**UX References:** Fish Audio Web Studio (`fish.audio/app/studio`, observed bilingual Studio & Voice Picker layout in [media_1796565047016_5c74b735.jpg](file:///home/kali/.gemini/antigravity/brain/3ded215e-289e-4fed-80dc-57c1dffc980d/.user_uploaded/media_1796565047016_5c74b735.jpg)), Fish Audio Drama 3 documentation, and local `4 GiB` RTX 3050 execution constraints.

---

## 1. Fish Audio Studio Deconstruction & Local Capability Mapping (Part 2)

### 1.1 Observed Fish Audio Studio UX Patterns

1. **Voice Picker / Library Modal:**
   - Top category tabs: `Recently Used` · `Discover` · `Default Voices` · `My Voices` · `Favorites / Bookmarks` · `Collections`.
   - Search bar (`Search voices...`) paired with a Language dropdown (`English`, `Arabic`, `All`, etc.).
   - Dense multi-facet filter chips: Style/Use-Case (`Dramatic`, `Character`, `Voiceover`, `Deep`, `Documentary`, `Social Media`, `Anime`, `Mysterious`), Metadata (`Gender`, `Age`), and Tier/Safety badges (`Safe for Use`, `Pro` -> adapted locally to `Local Cloned`, `Zero-Shot Prompt`, `Verified Consent`).
   - **3-Column Voice Card Grid:** Play preview button, Voice Name + origin pill, short descriptive bio/prompt sample, language + gender/age tags, usage counter + Favorite heart, and primary `Use Voice` dark pill CTA.
2. **Three-Pane Studio Editor + Bottom Timeline:**
   - **Top Bar:** Project Title, Save/Dirty indicator, Export Dialogue button, Model badge (`Drama 3 Local · RTX 3050`), Engine VRAM/RAM health pill.
   - **Left Inspector Panel:** Generation Mode (`Text` / `Heading` / `Dialogue`), **Emotions & Delivery Quick Chips** (`[whisper]`, `[sad]`, `[angry]`, `[laughing]`, `[excited]`, `[emphasis]` + Plain-Language custom direction field), Pace/Sampling controls (`Temperature`, `Top-P`, `Max Frames`), Active Character / Speaker Assignment selector, **Generate / Regenerate** CTA.
   - **Center Script Canvas:** Chapter/Scene sections (`+ New Chapter`) holding ordered **Script Segment Blocks**. Each block renders Speaker Badge, Emotion/Delivery Tag Pills, Editable Script Text (full RTL/LTR Unicode support), Take selector (`Take 1 / 2`), Status badge (`Draft` / `Queued` / `Rendering` / `Ready`), Play & Regenerate buttons.
   - **Bottom Transport & Segment Timeline:** Play/Pause, Scrub bar (`00:00 / total`), Playback Speed (`0.75x–1.5x`), Zoom slider, ordered Segment Waveform/Duration Chips showing gaps & active cursor.

### 1.2 Honest Local Capability Mapping (`Drama 3 Production` vs. Future Work)

| Fish Audio Studio Feature | Supported Today in Local `src/`? | Needs Adapter / Frontend Engineering | Needs Future Model / Higher VRAM |
| :--- | :--- | :--- | :--- |
| **Bracket cues (`[whisper]`, `[laughing]`, `[barely holding it together]`) anywhere in text** | **Yes (Token-native)** — `tokenizer.json` + `fish_omni` pass arbitrary inline `[cue]` & plain-language stage directions verbatim | UI tag chips + insertion cursor helper + optional preset library | Higher consistency across very subtle whispers/singing can vary by seed |
| **Multi-speaker tags (`<\|speaker:0\|>`..`<\|speaker:15\|>`)** | **Prompt tokenizer has IDs**, verified in `prompt.py` | Wire multi-reference `[Reference N]` + per-segment Speaker ID mapping into `Drama3ProductionAdapter` | 16 distinct zero-shot voices in *one single prompt* would blow `8,192`-row cap; per-segment synthesis keeps each prompt short (~`150–400` rows)! |
| **Reference Voice Cloning (WAV + Transcript)** | **`src/inference.py` YES (`encode_reference_audio`)**; `PromotedDrama3Engine` **NOT YET** | Expose `encode_reference()` in adapter + cache `[10, T]` `.codes.pt` once per voice + forward `ReferencePart` in `Drama3ProductionAdapter` | Higher-VRAM instant cloning of >30s multi-clip styles |
| **Editing as Continuation (`previous_takes`)** | **Model architecture supports text history**, not wired in `PromotedDrama3Engine` | Build optional `previous_takes` toggle on segment **Regenerate** so re-takes match neighboring prosody | — |
| **Word-scoped `<whisper>...</whisper>`** | Supported natively by Drama 3 weights per Fish Audio docs | Provide UI inline tag wrapper button around highlighted text selection | — |
| **Live Real-Time Sub-Second Streaming Playback** | **No** (`~0.55–0.60 s/frame` AR + sequential DAC after backbone) | Emit live progress % (`frame N`) & **auto-play each segment immediately as it completes** during batch dialogue render | True `< 300 ms` TTFA real-time streaming requires faster GPU/VRAM or lightweight model (`Kokoro-82M`) |
| **Cloud Voice Library (`Discover` millions of voices)** | **No** (offline local-first!) | Replace cloud `Discover` with **Local Catalog + Starter Role Presets (`Default Unconditioned Voices` + User Cloned Voices + Community Import Bundles)** | Optional manual user-triggered voice pack import (never automatic) |

---

## 2. Original Local Desktop UX Architecture (Part 5)

### 2.1 Application Navigation Rail (Leftmost `64 px` Icon Rail — 9 Core Screens)

1. **Dashboard** (`Home` card grid: Engine Health `3.53/3.79 GiB` VRAM bar, Host `MemAvailable`, Quick TTS scratchpad, Recent Projects, Recent Voices).
2. **Studio Editor** (Primary 3-pane Dialogue Production Workspace + Bottom Segment Timeline).
3. **Voice Library** (Grid/List manager for Local Default Voices, Cloned Voices, Favorites, Search & Multi-Facet Filter Chips, Inline Audio Preview).
4. **Voice Cloning / Add Voice** (Mic Live Recording with VU meter + WAV/FLAC Drag-Drop, Reference Transcript editor, Trim/Silence check, **Mandatory Ownership/Consent Checkboxes**, 1-click DAC Code Extraction).
5. **Character Manager** (Cast Roster cards: Character Name, Story Role Notes, Linked Voice Profile picker, Default Delivery Tags `[calm, narrator]`, Sampling overrides, Avatar Accent Color).
6. **Audio Timeline** (Expanded view of stitched dialogue timeline with pause gap adjustment, waveform scrubbing, individual take AB comparison, and Master WAV/FLAC export).
7. **Generation History** (Searchable log of all Quick TTS, Studio, and HTTP API renders with seeds, duration, latency telemetry, replay, and Promote-to-Voice/Studio actions).
8. **Model Manager** (Installed `Drama 3 Comb17+B2+B3` card + Opt-In Future Adapters Catalog with clear VRAM/disk warnings & `Not Installed` lock — zero auto-downloads).
9. **Settings** (Storage Quota & Cleanup GC, API Bind `127.0.0.1:8765` & LAN Bearer Token generator, PSI Memory Guard threshold, Theme/RTL Language `en`/`ar`).

---

### 2.2 Studio Editor + Segment Timeline Layout

```text
+---------------------------------------------------------------------------------------------------+
| [Rail] | Project: Night Watch - Scene 1      [Saved]   Model: Drama3 (Loaded 0.0 / 3.79 GiB) [Exp]|
|        +----------------------------+-------------------------------------------------------------+
|  Home  | INSPECTOR (Left 300px)     | DIALOGUE SCRIPT CANVAS (Center Fluid)                       |
|        |                            |                                                             |
|  Studio| Active Segment: #02        |  + Chapter 1: Outside the Cabin               [+ Segment]   |
|        | Character: [Char B v]      |  +-------------------------------------------------------+  |
|  Voices| Voice:     [Mira (Cloned)] |  | #01 [Char A · Mira] [whisper]           [01.8s] [▶] [↻]|  |
|        | Override:  (None)          |  | [whisper] I think someone is outside.                 |  |
|  Clone |                            |  +-------------------------------------------------------+  |
|        | Quick Delivery Tags:       |  | #02 [Char B · Tariq] [nervous]     [EDITING] [Generate]|  |
|  Chars | [+whisper] [+sad] [+angry] |  | [nervous] What? Are you sure?                         |  |
|        | [+laughing] [+shouting]    |  |   Take: [Take 1 v]  Est: ~32s render                  |  |
|  TmLn  | [+emphasis] [+sighs]       |  +-------------------------------------------------------+  |
|        |                            |  | #03 [Char A · Mira] [shouting]          [01.1s] [▶] [↻]|  |
|  Hist  | Custom Direction:          |  | [shouting] Run!                                       |  |
|        | [_______________________]  |  +-------------------------------------------------------+  |
|        |                            |                                                             |
|  Models| Seed: [42] Temp: [0.85]    |                                                             |
|        | [▶ Generate Segment]       |                                                             |
|  Prefs | [▶▶ Generate All Dirty (1)]|                                                             |
|        +----------------------------+-------------------------------------------------------------+
|        | SEGMENT TIMELINE & TRANSPORT                                      Gap: [250ms]  [Export] |
|        | [▶/❚❚] 00:01.8 / 00:03.4  1.0x | [ #01 Char A (1.8s) ]--(250ms)--[ #02 ? ]--[ #03 (1.1s)]|
+---------------------------------------------------------------------------------------------------+
```

### 2.3 Voice Library Picker & Clone-with-Consent Workflows

#### A. Voice Library Modal (`Search + Multi-Filter + Grid`)
- Opens directly from Character Manager or Segment `Voice Override` picker.
- **Tabs:** `Recently Used` · `All Local Voices` · `Cloned Voices` · `Favorites` · `Character Cast`.
- **Filters:** Text Search + Language (`All`, `en`, `ar`, ...) + Gender (`Male`, `Female`, `Neutral`) + Style Chips (`Dramatic`, `Whisper`, `Narration`, `Conversational`, `Deep`).
- **Voice Cards:** Inline circular Play button (plays the voice's clean reference clip or cached preview), Consent shield badge (`Verified Self/Written Consent`), Character count badge (`Used by 2 characters`), Favorite star, and `Select Voice` CTA.

#### B. Voice Cloning (`Add Voice` Stepper)
1. **Source Audio:** Record via microphone (live waveform + clipping/SNR check, target `5–25 s` clean mono) **OR** drop local `.wav`/`.flac`/`.mp3` (auto-resampled cleanly to `44.1 kHz` mono, hard-capped at `<= 60 s` per Drama 3 prompt limit).
2. **Exact Transcript + Metadata:** User types or pastes verbatim transcript (`ref_text`), picks language, gender, age, and style tags (`<|speaker:0|>` auto-prefixed safely).
3. **Mandatory Consent Attestation Gate (Save button stays disabled until checked):**
   - Selects `owner_type`: `My Own Voice` | `Explicit Written Permission`.
   - Enters Rights Holder Name + checks: *"I confirm I own or hold explicit permission for this recording and will not use it for impersonation, fraud, or unauthorized likeness."*
4. **Extract Acoustic Reference (`load_drama3_codec`):** Acquires GPU mutex, encodes `[10, frames]` VQ codes once (`~1–2 s`), writes `<id>.codes.pt` + metadata to SQLite (`voice_profiles`, `voice_recordings`, `voice_consent_records`), frees GPU immediately!

---

## 3. UI Design Decision: Script-Based Segment Timeline First vs. Multi-Track DAW

**Recommendation: Build the Simple Script-Based Segment Timeline FIRST; delay Multi-Track Audio Mixing / DAW Editing until Phase 7–8.**

| Criterion | Simple Script-Based Stitched Timeline (Phase 4–6) | Full Multi-Track Waveform DAW (Postponed to Phase 8) |
| :--- | :--- | :--- |
| **Alignment with Drama 3 Speed (`~31.7 s` per short turn)** | Creators write dialogue turns sequentially, inspect/re-roll individual failing lines (`Take 1 vs Take 2`), adjust inter-line pauses (`250 ms`), and stitch on export — matches exact turn-based `Drama 3` synthesis cadence. | Complex multitrack automation, EQ/compression DSP, crossfade envelopes, and multi-bus routing add months of frontend/DSP complexity when only speech tracks exist in Phase 1–6. |
| **Memory & Complexity** | Keeps audio decoding lightweight (`< 50 MiB` JS/HTML5 WebAudio or `cpal` single stitched preview buffer); SQLite `script_segments` maps `1:1` to timeline blocks cleanly. | Requires sample-accurate multi-buffer audio mixing graph, peak-file caches, nondestructive slice offsets, and undo/redo clip-split stacks before SFX/Music adapters even exist! |
| **Upgrade Path** | Adding Phase 8 Music/SFX layers later simply adds a secondary `background_audio_tracks` table underneath the existing `script_segments` Speech track — zero wasted Phase 4–6 code. | Avoids premature over-engineering before local API, Voice Library, and Character script workflows are validated end-to-end. |

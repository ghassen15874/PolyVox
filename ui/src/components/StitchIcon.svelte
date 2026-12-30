<script lang="ts">
  let { name, class: className = "w-[18px] h-[18px]" }: { name: string; class?: string } = $props();
</script>

<svg
  class={className}
  viewBox="0 0 24 24"
  fill="none"
  stroke="currentColor"
  stroke-width="1.8"
  stroke-linecap="round"
  stroke-linejoin="round"
  aria-hidden="true"
>
  {#if name === "dashboard"}
    <rect x="3" y="3" width="7" height="9" rx="1"></rect>
    <rect x="14" y="3" width="7" height="5" rx="1"></rect>
    <rect x="14" y="12" width="7" height="9" rx="1"></rect>
    <rect x="3" y="16" width="7" height="5" rx="1"></rect>
  {:else if name === "record_voice_over"}
    <circle cx="9" cy="8" r="4"></circle>
    <path d="M2 20c0-3.3 3.1-5.5 7-5.5s7 2.2 7 5.5"></path>
    <path d="M17.5 6.5a5 5 0 0 1 0 7"></path>
    <path d="M20 4a8.5 8.5 0 0 1 0 12"></path>
  {:else if name === "graphic_eq"}
    <line x1="4" y1="10" x2="4" y2="14"></line>
    <line x1="8" y1="6" x2="8" y2="18"></line>
    <line x1="12" y1="3" x2="12" y2="21"></line>
    <line x1="16" y1="7" x2="16" y2="17"></line>
    <line x1="20" y1="10" x2="20" y2="14"></line>
  {:else if name === "mic"}
    <rect x="9" y="2" width="6" height="11" rx="3"></rect>
    <path d="M5 10a7 7 0 0 0 14 0"></path>
    <line x1="12" y1="17" x2="12" y2="22"></line>
    <line x1="8" y1="22" x2="16" y2="22"></line>
  {:else if name === "theater_comedy"}
    <circle cx="9" cy="9" r="6"></circle>
    <circle cx="7" cy="8" r="0.7" fill="currentColor"></circle>
    <circle cx="11" cy="8" r="0.7" fill="currentColor"></circle>
    <path d="M6.8 11.2c.6.8 1.4 1.3 2.2 1.3s1.6-.5 2.2-1.3"></path>
    <path d="M15 9.5a5.5 5.5 0 1 1-2.5 8.5"></path>
  {:else if name === "tune"}
    <line x1="4" y1="6" x2="20" y2="6"></line>
    <line x1="4" y1="12" x2="20" y2="12"></line>
    <line x1="4" y1="18" x2="20" y2="18"></line>
    <circle cx="9" cy="6" r="2" fill="currentColor"></circle>
    <circle cx="15" cy="12" r="2" fill="currentColor"></circle>
    <circle cx="10" cy="18" r="2" fill="currentColor"></circle>
  {:else if name === "history"}
    <path d="M3 12a9 9 0 1 0 3-6.7L3 8"></path>
    <polyline points="3 3 3 8 8 8"></polyline>
    <polyline points="12 7 12 12 15 14"></polyline>
  {:else if name === "settings"}
    <circle cx="12" cy="12" r="3"></circle>
    <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.77 1.02 1.4 1.12H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"></path>
  {:else if name === "bolt"}
    <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" fill="currentColor"></polygon>
  {:else if name === "person_add"}
    <path d="M16 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path>
    <circle cx="8.5" cy="7" r="4"></circle>
    <line x1="20" y1="8" x2="20" y2="14"></line>
    <line x1="23" y1="11" x2="17" y2="11"></line>
  {:else if name === "deployed_code"}
    <path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"></path>
    <polyline points="3.27 6.96 12 12.01 20.73 6.96"></polyline>
    <line x1="12" y1="22.08" x2="12" y2="12"></line>
  {:else if name === "notifications"}
    <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"></path>
    <path d="M13.73 21a2 2 0 0 1-3.46 0"></path>
  {:else if name === "play_arrow"}
    <polygon points="6 4 20 12 6 20 6 4" fill="currentColor"></polygon>
  {:else if name === "pause"}
    <rect x="6" y="4" width="4" height="16" fill="currentColor"></rect>
    <rect x="14" y="4" width="4" height="16" fill="currentColor"></rect>
  {:else if name === "delete"}
    <polyline points="3 6 5 6 21 6"></polyline>
    <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"></path>
    <path d="M10 11v6"></path>
    <path d="M14 11v6"></path>
  {:else if name === "edit"}
    <path d="M12 20h9"></path>
    <path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"></path>
  {:else if name === "refresh"}
    <polyline points="23 4 23 10 17 10"></polyline>
    <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path>
  {:else if name === "add"}
    <line x1="12" y1="5" x2="12" y2="19"></line>
    <line x1="5" y1="12" x2="19" y2="12"></line>
  {:else if name === "close"}
    <line x1="18" y1="6" x2="6" y2="18"></line>
    <line x1="6" y1="6" x2="18" y2="18"></line>
  {:else if name === "gavel"}
    <path d="M14 13l-7.5 7.5a2.12 2.12 0 0 1-3-3L11 10"></path>
    <path d="M16 16l6-6"></path>
    <path d="M8 8l6-6"></path>
    <path d="M9 7l8 8"></path>
    <path d="M21 11l-8-8"></path>
  {:else if name === "check_circle"}
    <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
    <polyline points="22 4 12 14.01 9 11.01"></polyline>
  {:else if name === "upload_file"}
    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
    <polyline points="14 2 14 8 20 8"></polyline>
    <line x1="12" y1="18" x2="12" y2="12"></line>
    <polyline points="9 15 12 12 15 15"></polyline>
  {:else if name === "search"}
    <circle cx="11" cy="11" r="8"></circle>
    <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
  {:else if name === "star"}
    <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"></polygon>
  {:else if name === "download"}
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
    <polyline points="7 10 12 15 17 10"></polyline>
    <line x1="12" y1="15" x2="12" y2="3"></line>
  {:else if name === "grid_view"}
    <rect x="3" y="3" width="7" height="7"></rect>
    <rect x="14" y="3" width="7" height="7"></rect>
    <rect x="14" y="14" width="7" height="7"></rect>
    <rect x="3" y="14" width="7" height="7"></rect>
  {:else if name === "view_list"}
    <line x1="8" y1="6" x2="21" y2="6"></line>
    <line x1="8" y1="12" x2="21" y2="12"></line>
    <line x1="8" y1="18" x2="21" y2="18"></line>
    <circle cx="4" cy="6" r="1" fill="currentColor"></circle>
    <circle cx="4" cy="12" r="1" fill="currentColor"></circle>
    <circle cx="4" cy="18" r="1" fill="currentColor"></circle>
  {:else if name === "expand_more"}
    <polyline points="6 9 12 15 18 9"></polyline>
  {:else if name === "visibility"}
    <path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7-11-7-11-7z"></path>
    <circle cx="12" cy="12" r="3"></circle>
  {:else if name === "zoom_in"}
    <circle cx="11" cy="11" r="8"></circle>
    <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
    <line x1="11" y1="8" x2="11" y2="14"></line>
    <line x1="8" y1="11" x2="14" y2="11"></line>
  {:else if name === "stop"}
    <rect x="6" y="6" width="12" height="12" rx="1.5" fill="currentColor"></rect>
  {:else if name === "cloud_download"}
    <path d="M20 16.58A5 5 0 0 0 18 7h-1.26A8 8 0 1 0 4 15.25"></path>
    <polyline points="8 16 12 20 16 16"></polyline>
    <line x1="12" y1="12" x2="12" y2="20"></line>
  {:else if name === "call_merge"}
    <circle cx="6" cy="6" r="2"></circle>
    <circle cx="18" cy="6" r="2"></circle>
    <circle cx="12" cy="18" r="2"></circle>
    <path d="M6 8v2a4 4 0 0 0 4 4h4a4 4 0 0 0 4-4V8"></path>
    <line x1="12" y1="14" x2="12" y2="16"></line>
  {:else}
    <circle cx="12" cy="12" r="9"></circle>
  {/if}
</svg>

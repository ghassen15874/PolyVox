export type UiLocale = "en" | "ar" | "fr";

export interface LocaleDefinition {
  code: UiLocale;
  name: string;
  nativeName: string;
  dir: "ltr" | "rtl";
}

export const SUPPORTED_UI_LOCALES: LocaleDefinition[] = [
  { code: "en", name: "English", nativeName: "English", dir: "ltr" },
  { code: "ar", name: "Arabic", nativeName: "العربية", dir: "rtl" },
  { code: "fr", name: "French", nativeName: "Français", dir: "ltr" },
];

export type TranslationKeys = {
  appName: string;
  navDashboard: string;
  navGenerateAudio: string;
  navVoiceLibrary: string;
  navVoiceCloning: string;
  navCharacters: string;
  navStudioDialogue: string;
  navHistory: string;
  navModels: string;
  navSettings: string;
  activeModel: string;
  backend: string;
  backendLocal: string;
  gpuVram: string;
  engineReady: string;
  enginePressure: string;
  engineOffline: string;
  subDashboard: string;
  subGenerateAudio: string;
  subVoiceLibrary: string;
  subVoiceCloning: string;
  subCharacters: string;
  subStudioDialogue: string;
  subHistory: string;
  subModels: string;
  subSettings: string;
  welcomeTitle: string;
  welcomeSubtitle: string;
  btnGenerateSpeech: string;
  btnCloneVoice: string;
  btnCreateCharacter: string;
  activeInferenceModel: string;
  gpuMemoryAndQueue: string;
  recentGenerations: string;
  recentVoices: string;
  recentCharacters: string;
  viewAll: string;
  library: string;
  manage: string;
  inferenceModel: string;
  availableLocally: string;
  engineUnavailable: string;
  nonCommercialBadge: string;
  targetEngine: string;
  noCompatibleVoices: string;
  activeOnGpu: string;
  targetIdentity: string;
  voiceIdentity: string;
  characterProfile: string;
  speechLanguage: string;
  autoDetectDefault: string;
  searchLanguages: string;
  insertTag: string;
  clear: string;
  synthesisJob: string;
  generateAudio: string;
  cancelJob: string;
  generationSettings: string;
  samplingParams: string;
  generatedAudioResult: string;
  regenerate: string;
  downloadWav: string;
  viewHistory: string;
  statusQueued: string;
  statusRunning: string;
  statusCompleted: string;
  statusCancelled: string;
  statusFailed: string;
  statusReady: string;
  uiLanguage: string;
  uiLanguageNote: string;
  studioDialogueTitle: string;
  addSegment: string;
  generateAll: string;
  generateSegment: string;
  audioOutput: string;
  charactersTitle: string;
  saveCharacter: string;
  deleteLabel: string;
  useInStudio: string;
  cloneNewVoice: string;
  searchVoicesPlaceholder: string;
  searchHistoryPlaceholder: string;
};

export const TRANSLATIONS: Record<UiLocale, TranslationKeys> = {
  en: {
    appName: "PolyVox Studio",
    navDashboard: "Dashboard",
    navGenerateAudio: "Generate Audio",
    navVoiceLibrary: "Voice Library",
    navVoiceCloning: "Voice Cloning",
    navCharacters: "Characters",
    navStudioDialogue: "Studio / Dialogue",
    navHistory: "Generation History",
    navModels: "Models",
    navSettings: "Settings",
    activeModel: "Active Model",
    backend: "Backend",
    backendLocal: "Local",
    gpuVram: "GPU VRAM",
    engineReady: "Local Engine: Ready",
    enginePressure: "Memory Pressure",
    engineOffline: "Local Engine: Offline",
    subDashboard: "Local Studio Overview",
    subGenerateAudio: "Single-Voice Text-to-Speech",
    subVoiceLibrary: "Local Acoustic Identities",
    subVoiceCloning: "Local DAC Reference Encoding",
    subCharacters: "Fictional Personas & Delivery Profiles",
    subStudioDialogue: "Multi-Segment Dialogue Workspace",
    subHistory: "Local Job Log & Export Archive",
    subModels: "Download, Pause/Resume & Storage Manager",
    subSettings: "Local Engine, Language & Storage",
    welcomeTitle: "Welcome to PolyVox Studio",
    welcomeSubtitle: "Local-first multi-engine AI voice synthesis, voice cloning, and multi-character dialogue studio for any PC.",
    btnGenerateSpeech: "Generate Speech",
    btnCloneVoice: "Clone Voice",
    btnCreateCharacter: "Create Character",
    activeInferenceModel: "Active Inference Model",
    gpuMemoryAndQueue: "GPU Memory & Job Queue",
    recentGenerations: "Recent Generations",
    recentVoices: "Recent Voices",
    recentCharacters: "Recent Characters",
    viewAll: "View All",
    library: "Library",
    manage: "Manage",
    inferenceModel: "Inference Model",
    availableLocally: "Available Locally",
    engineUnavailable: "Engine Unavailable",
    nonCommercialBadge: "Research License (Non-Commercial Only)",
    targetEngine: "Target Engine",
    noCompatibleVoices: "No compatible voices for selected engine",
    activeOnGpu: "Active on GPU",
    targetIdentity: "Target Identity",
    voiceIdentity: "Voice Identity",
    characterProfile: "Character Profile",
    speechLanguage: "Speech Language",
    autoDetectDefault: "Auto-detect (Default · 83 Languages)",
    searchLanguages: "Search 83 languages...",
    insertTag: "Insert Tag:",
    clear: "Clear",
    synthesisJob: "Synthesis Job",
    generateAudio: "Generate Audio",
    cancelJob: "Cancel Job",
    generationSettings: "Generation Settings",
    samplingParams: "Engine Sampling Parameters",
    generatedAudioResult: "Generated Audio Result",
    regenerate: "Regenerate",
    downloadWav: "Download WAV",
    viewHistory: "View History",
    statusQueued: "Queued",
    statusRunning: "Processing",
    statusCompleted: "Completed",
    statusCancelled: "Cancelled",
    statusFailed: "Failed",
    statusReady: "Ready",
    uiLanguage: "Interface Language",
    uiLanguageNote: "Changing interface language updates labels and layout direction only; speech prompt text is never modified.",
    studioDialogueTitle: "Dialogue Script",
    addSegment: "Add Segment",
    generateAll: "Generate All",
    generateSegment: "Generate Segment",
    audioOutput: "Audio Output",
    charactersTitle: "Characters",
    saveCharacter: "Save Character",
    deleteLabel: "Delete",
    useInStudio: "Use in Studio",
    cloneNewVoice: "Clone New Voice",
    searchVoicesPlaceholder: "Search voices, tags, or language...",
    searchHistoryPlaceholder: "Search script text, character, or voice...",
  },
  ar: {
    appName: "استوديو PolyVox",
    navDashboard: "لوحة التحكم",
    navGenerateAudio: "توليد الصوت",
    navVoiceLibrary: "مكتبة الأصوات",
    navVoiceCloning: "استنساخ الصوت",
    navCharacters: "الشخصيات",
    navStudioDialogue: "استوديو الحوار",
    navHistory: "سجل التوليد",
    navModels: "النماذج",
    navSettings: "الإعدادات",
    activeModel: "النموذج النشط",
    backend: "الخادم",
    backendLocal: "محلي",
    gpuVram: "ذاكرة المعالج",
    engineReady: "المحرك المحلي: جاهز",
    enginePressure: "ضغط الذاكرة",
    engineOffline: "المحرك المحلي: غير متصل",
    subDashboard: "نظرة عامة على الاستوديو المحلي",
    subGenerateAudio: "تحويل النص إلى كلام أحادي الصوت",
    subVoiceLibrary: "الهويات الصوتية المحلية",
    subVoiceCloning: "ترميز المرجع الصوتي محلياً",
    subCharacters: "الشخصيات الدرامية وإعدادات الأداء",
    subStudioDialogue: "مساحة تحرير الحوارات متعددة المقاطع",
    subHistory: "سجل المهام والتصدير المحلي",
    subModels: "تنزيل النماذج وإيقافها واستئنافها",
    subSettings: "المحرك المحلي واللغة والتخزين",
    welcomeTitle: "مرحباً بك في استوديو PolyVox",
    welcomeSubtitle: "توليد صوتي واستنساخ محلي متعدد المحركات يعمل على أي جهاز مع دعم التنزيل والاستئناف.",
    btnGenerateSpeech: "توليد صوت",
    btnCloneVoice: "استنساخ صوت",
    btnCreateCharacter: "إنشاء شخصية",
    activeInferenceModel: "نموذج الاستدلال النشط",
    gpuMemoryAndQueue: "ذاكرة GPU وطابور المهام",
    recentGenerations: "أحدث التوليدات",
    recentVoices: "الأصوات الحديثة",
    recentCharacters: "الشخصيات الحديثة",
    viewAll: "عرض الكل",
    library: "المكتبة",
    manage: "إدارة",
    inferenceModel: "نموذج التوليد",
    availableLocally: "متاح محلياً",
    engineUnavailable: "المحرك غير متوفر",
    nonCommercialBadge: "ترخيص أبحاث (للاستخدام غير التجاري فقط)",
    targetEngine: "المحرك المستهدف",
    noCompatibleVoices: "لا توجد أصوات متوافقة مع المحرك المحدد",
    activeOnGpu: "نشط على GPU",
    targetIdentity: "الهوية المستهدفة",
    voiceIdentity: "هوية صوتية",
    characterProfile: "ملف شخصية",
    speechLanguage: "لغة النص الصوتي",
    autoDetectDefault: "كشف تلقائي (افتراضي · 83 لغة)",
    searchLanguages: "ابحث ضمن 83 لغة...",
    insertTag: "إدراج وسم:",
    clear: "مسح",
    synthesisJob: "مهمة التوليد",
    generateAudio: "توليد الصوت",
    cancelJob: "إلغاء المهمة",
    generationSettings: "إعدادات التوليد",
    samplingParams: "معاملات المعاينة للنموذج",
    generatedAudioResult: "نتيجة الصوت المولّد",
    regenerate: "إعادة التوليد",
    downloadWav: "تنزيل WAV",
    viewHistory: "عرض السجل",
    statusQueued: "في الانتظار",
    statusRunning: "قيد المعالجة",
    statusCompleted: "مكتمل",
    statusCancelled: "ملغى",
    statusFailed: "فشل",
    statusReady: "جاهز",
    uiLanguage: "لغة الواجهة",
    uiLanguageNote: "تغيير لغة الواجهة يحدّث النصوص واتجاه العرض فقط ولا يغيّر نص التوليد أبداً.",
    studioDialogueTitle: "نص الحوار",
    addSegment: "إضافة مقطع",
    generateAll: "توليد الكل",
    generateSegment: "توليد المقطع",
    audioOutput: "مخرج الصوت",
    charactersTitle: "الشخصيات",
    saveCharacter: "حفظ الشخصية",
    deleteLabel: "حذف",
    useInStudio: "استخدام في الاستوديو",
    cloneNewVoice: "استنساخ صوت جديد",
    searchVoicesPlaceholder: "ابحث في الأصوات أو الوسوم أو اللغة...",
    searchHistoryPlaceholder: "ابحث في النص أو الشخصية أو الصوت...",
  },
  fr: {
    appName: "PolyVox Studio",
    navDashboard: "Tableau de bord",
    navGenerateAudio: "Générer Audio",
    navVoiceLibrary: "Bibliothèque vocale",
    navVoiceCloning: "Clonage vocal",
    navCharacters: "Personnages",
    navStudioDialogue: "Studio / Dialogue",
    navHistory: "Historique",
    navModels: "Modèles",
    navSettings: "Paramètres",
    activeModel: "Modèle actif",
    backend: "Moteur",
    backendLocal: "Local",
    gpuVram: "VRAM GPU",
    engineReady: "Moteur local : Prêt",
    enginePressure: "Pression mémoire",
    engineOffline: "Moteur local : Hors ligne",
    subDashboard: "Vue d'ensemble locale",
    subGenerateAudio: "Synthèse vocale mono-voix",
    subVoiceLibrary: "Identités acoustiques locales",
    subVoiceCloning: "Encodage DAC local de référence",
    subCharacters: "Personnages & styles d'interprétation",
    subStudioDialogue: "Atelier de dialogue multi-segments",
    subHistory: "Journal des tâches et exports",
    subModels: "Téléchargement, Pause/Reprise & Stockage",
    subSettings: "Moteur local, langue & stockage",
    welcomeTitle: "Bienvenue dans PolyVox Studio",
    welcomeSubtitle: "Synthèse vocale multi-moteurs locale, clonage vocal et studio de dialogue sur tout PC.",
    btnGenerateSpeech: "Générer Audio",
    btnCloneVoice: "Cloner une voix",
    btnCreateCharacter: "Créer un personnage",
    activeInferenceModel: "Modèle d'inférence actif",
    gpuMemoryAndQueue: "Mémoire GPU & file d'attente",
    recentGenerations: "Générations récentes",
    recentVoices: "Voix récentes",
    recentCharacters: "Personnages récents",
    viewAll: "Tout voir",
    library: "Bibliothèque",
    manage: "Gérer",
    inferenceModel: "Modèle d'inférence",
    availableLocally: "Disponible localement",
    engineUnavailable: "Moteur indisponible",
    nonCommercialBadge: "Licence Recherche (Usage non commercial)",
    targetEngine: "Moteur cible",
    noCompatibleVoices: "Aucune voix compatible pour ce moteur",
    activeOnGpu: "Actif sur GPU",
    targetIdentity: "Identité cible",
    voiceIdentity: "Identité vocale",
    characterProfile: "Profil personnage",
    speechLanguage: "Langue du texte",
    autoDetectDefault: "Détection automatique (Défaut · 83 langues)",
    searchLanguages: "Rechercher parmi 83 langues...",
    insertTag: "Insérer balise :",
    clear: "Effacer",
    synthesisJob: "Tâche de synthèse",
    generateAudio: "Générer Audio",
    cancelJob: "Annuler",
    generationSettings: "Paramètres de génération",
    samplingParams: "Paramètres d'échantillonnage du moteur",
    generatedAudioResult: "Audio généré",
    regenerate: "Régénérer",
    downloadWav: "Télécharger WAV",
    viewHistory: "Voir l'historique",
    statusQueued: "En file",
    statusRunning: "En cours",
    statusCompleted: "Terminé",
    statusCancelled: "Annulé",
    statusFailed: "Échec",
    statusReady: "Prêt",
    uiLanguage: "Langue de l'interface",
    uiLanguageNote: "Changer la langue de l'interface ne modifie jamais le texte à synthétiser.",
    studioDialogueTitle: "Script de dialogue",
    addSegment: "Ajouter un segment",
    generateAll: "Tout générer",
    generateSegment: "Générer le segment",
    audioOutput: "Sortie audio",
    charactersTitle: "Personnages",
    saveCharacter: "Enregistrer",
    deleteLabel: "Supprimer",
    useInStudio: "Utiliser en Studio",
    cloneNewVoice: "Cloner une voix",
    searchVoicesPlaceholder: "Rechercher voix, balises ou langue...",
    searchHistoryPlaceholder: "Rechercher texte, personnage ou voix...",
  },
};

export function loadInitialLocale(): UiLocale {
  try {
    const saved = window.localStorage.getItem("drama3_ui_locale");
    if (saved === "en" || saved === "ar" || saved === "fr") return saved;
  } catch {
    // ignore storage errors
  }
  return "en";
}

export function applyDocumentLocale(locale: UiLocale): void {
  const def = SUPPORTED_UI_LOCALES.find((l) => l.code === locale) ?? SUPPORTED_UI_LOCALES[0];
  document.documentElement.lang = def.code;
  document.documentElement.dir = def.dir;
  try {
    window.localStorage.setItem("drama3_ui_locale", def.code);
  } catch {
    // ignore
  }
}

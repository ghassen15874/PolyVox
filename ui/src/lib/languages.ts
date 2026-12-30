export interface LanguageOption {
  code: string;
  name: string;
  nativeName: string;
  rtl?: boolean;
}

/**
 * Searchable catalog covering automatic detection ("auto") + 83 languages
 * documented for multilingual Drama 3 / Fish Speech tokenization.
 * Selection is metadata-only; Drama 3 infers script/language from raw Unicode text.
 */
export const SPEECH_LANGUAGES: LanguageOption[] = [
  { code: "auto", name: "Auto-detect", nativeName: "Automatic (Recommended)" },
  { code: "ar", name: "Arabic", nativeName: "العربية", rtl: true },
  { code: "en", name: "English", nativeName: "English" },
  { code: "fr", name: "French", nativeName: "Français" },
  { code: "es", name: "Spanish", nativeName: "Español" },
  { code: "zh", name: "Chinese", nativeName: "中文" },
  { code: "ja", name: "Japanese", nativeName: "日本語" },
  { code: "ko", name: "Korean", nativeName: "한국어" },
  { code: "de", name: "German", nativeName: "Deutsch" },
  { code: "it", name: "Italian", nativeName: "Italiano" },
  { code: "pt", name: "Portuguese", nativeName: "Português" },
  { code: "ru", name: "Russian", nativeName: "Русский" },
  { code: "tr", name: "Turkish", nativeName: "Türkçe" },
  { code: "hi", name: "Hindi", nativeName: "हिन्दी" },
  { code: "nl", name: "Dutch", nativeName: "Nederlands" },
  { code: "pl", name: "Polish", nativeName: "Polski" },
  { code: "id", name: "Indonesian", nativeName: "Bahasa Indonesia" },
  { code: "vi", name: "Vietnamese", nativeName: "Tiếng Việt" },
  { code: "th", name: "Thai", nativeName: "ไทย" },
  { code: "sv", name: "Swedish", nativeName: "Svenska" },
  { code: "el", name: "Greek", nativeName: "Ελληνικά" },
  { code: "he", name: "Hebrew", nativeName: "עברית", rtl: true },
  { code: "uk", name: "Ukrainian", nativeName: "Українська" },
  { code: "cs", name: "Czech", nativeName: "Čeština" },
  { code: "ro", name: "Romanian", nativeName: "Română" },
  { code: "hu", name: "Hungarian", nativeName: "Magyar" },
  { code: "fi", name: "Finnish", nativeName: "Suomi" },
  { code: "da", name: "Danish", nativeName: "Dansk" },
  { code: "no", name: "Norwegian", nativeName: "Norsk" },
  { code: "ms", name: "Malay", nativeName: "Bahasa Melayu" },
  { code: "fa", name: "Persian", nativeName: "فارسی", rtl: true },
  { code: "ur", name: "Urdu", nativeName: "اردو", rtl: true },
  { code: "bn", name: "Bengali", nativeName: "বাংলা" },
  { code: "ta", name: "Tamil", nativeName: "தமிழ்" },
  { code: "te", name: "Telugu", nativeName: "తెలుగు" },
  { code: "mr", name: "Marathi", nativeName: "मराठी" },
  { code: "gu", name: "Gujarati", nativeName: "ગુજરાતી" },
  { code: "kn", name: "Kannada", nativeName: "ಕನ್ನಡ" },
  { code: "ml", name: "Malayalam", nativeName: "മലയാളം" },
  { code: "pa", name: "Punjabi", nativeName: "ਪੰਜਾਬੀ" },
  { code: "sw", name: "Swahili", nativeName: "Kiswahili" },
  { code: "af", name: "Afrikaans", nativeName: "Afrikaans" },
  { code: "sq", name: "Albanian", nativeName: "Shqip" },
  { code: "am", name: "Amharic", nativeName: "አማርኛ" },
  { code: "hy", name: "Armenian", nativeName: "Հայերեն" },
  { code: "az", name: "Azerbaijani", nativeName: "Azərbaycan" },
  { code: "eu", name: "Basque", nativeName: "Euskara" },
  { code: "be", name: "Belarusian", nativeName: "Беларуская" },
  { code: "bs", name: "Bosnian", nativeName: "Bosanski" },
  { code: "bg", name: "Bulgarian", nativeName: "Български" },
  { code: "ca", name: "Catalan", nativeName: "Català" },
  { code: "hr", name: "Croatian", nativeName: "Hrvatski" },
  { code: "et", name: "Estonian", nativeName: "Eesti" },
  { code: "tl", name: "Filipino", nativeName: "Filipino" },
  { code: "gl", name: "Galician", nativeName: "Galego" },
  { code: "ka", name: "Georgian", nativeName: "ქართული" },
  { code: "is", name: "Icelandic", nativeName: "Íslenska" },
  { code: "ga", name: "Irish", nativeName: "Gaeilge" },
  { code: "jv", name: "Javanese", nativeName: "Basa Jawa" },
  { code: "kk", name: "Kazakh", nativeName: "Қазақша" },
  { code: "km", name: "Khmer", nativeName: "ភាសាខ្មែរ" },
  { code: "ky", name: "Kyrgyz", nativeName: "Кыргызча" },
  { code: "lo", name: "Lao", nativeName: "ລາວ" },
  { code: "lv", name: "Latvian", nativeName: "Latviešu" },
  { code: "lt", name: "Lithuanian", nativeName: "Lietuvių" },
  { code: "mk", name: "Macedonian", nativeName: "Македонски" },
  { code: "mg", name: "Malagasy", nativeName: "Malagasy" },
  { code: "mt", name: "Maltese", nativeName: "Malti" },
  { code: "mn", name: "Mongolian", nativeName: "Монгол" },
  { code: "my", name: "Myanmar (Burmese)", nativeName: "မြန်မာ" },
  { code: "ne", name: "Nepali", nativeName: "नेपाली" },
  { code: "ps", name: "Pashto", nativeName: "پښتو", rtl: true },
  { code: "sr", name: "Serbian", nativeName: "Српски" },
  { code: "si", name: "Sinhala", nativeName: "සිංහල" },
  { code: "sk", name: "Slovak", nativeName: "Slovenčina" },
  { code: "sl", name: "Slovenian", nativeName: "Slovenščina" },
  { code: "so", name: "Somali", nativeName: "Soomaali" },
  { code: "su", name: "Sundanese", nativeName: "Basa Sunda" },
  { code: "tg", name: "Tajik", nativeName: "Тоҷикӣ" },
  { code: "tt", name: "Tatar", nativeName: "Татар" },
  { code: "uz", name: "Uzbek", nativeName: "Oʻzbek" },
  { code: "cy", name: "Welsh", nativeName: "Cymraeg" },
  { code: "zu", name: "Zulu", nativeName: "isiZulu" },
  { code: "yue", name: "Cantonese", nativeName: "粵語" },
];

/**
 * Lightweight non-mutating script inspection helper used purely for display badges
 * when speech language is set to "auto". Never strips or alters text.
 */
export function detectScriptSummary(rawText: string): string {
  const cleaned = rawText
    .replace(/<\|[^|>]+\|>/g, "")
    .replace(/\[[^\]]+\]/g, "")
    .trim();
  if (!cleaned) return "Auto";

  const hasArabic = /[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]/.test(cleaned);
  const hasHangul = /[\uAC00-\uD7AF\u1100-\u11FF]/.test(cleaned);
  const hasKana = /[\u3040-\u30FF]/.test(cleaned);
  const hasHan = /[\u4E00-\u9FFF]/.test(cleaned);
  const hasCyrillic = /[\u0400-\u04FF]/.test(cleaned);
  const hasDevanagari = /[\u0900-\u097F]/.test(cleaned);
  const hasLatin = /[A-Za-zÀ-ÖØ-öø-ÿ]/.test(cleaned);

  const detected: string[] = [];
  if (hasArabic) detected.push("Arabic");
  if (hasKana) detected.push("Japanese");
  else if (hasHan) detected.push("Chinese/CJK");
  if (hasHangul) detected.push("Korean");
  if (hasCyrillic) detected.push("Cyrillic");
  if (hasDevanagari) detected.push("Devanagari");
  if (hasLatin) detected.push("Latin");

  if (detected.length === 0) return "Unicode";
  if (detected.length === 1) return detected[0];
  return `Mixed (${detected.join(" + ")})`;
}

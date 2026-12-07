// Vela panel strings and 11-language i18n (Auto from Steam + manual override in System settings).
// en.json is the canonical source of truth; every locale JSON is verified for 100% key & {placeholder} parity in tests/test_strings.py.
import en from "./i18n/en.json";
import zhCN from "./i18n/zh-CN.json";
import zhTW from "./i18n/zh-TW.json";
import ru from "./i18n/ru.json";
import uk from "./i18n/uk.json";
import ja from "./i18n/ja.json";
import ko from "./i18n/ko.json";
import es from "./i18n/es.json";
import ptBR from "./i18n/pt-BR.json";
import de from "./i18n/de.json";
import fr from "./i18n/fr.json";

export const NAME = "Vela";
// = package.json "version" (build_zip.py refuses a zip where they differ)
export const VERSION = "0.21.0";
// the public installer of the Vela NPU system part (REL/repo/npu, release asset of the same tag); zrprod9-cmyk = the GitHub
// account, set by tools/set_release_repo.py before the public build
export const NPU_INSTALL_CMD = "curl -fsSL https://github.com/zrprod9-cmyk/vela/releases/latest/download/install-vela-npu.sh | sudo sh";

export type Key = keyof typeof en;
export type LangCode = "en" | "zh-CN" | "zh-TW" | "ru" | "uk" | "ja" | "ko" | "es" | "pt-BR" | "de" | "fr";
export type LangPref = "auto" | LangCode;

const LOCALES: Record<LangCode, Record<Key, string>> = {
  en,
  "zh-CN": zhCN,
  "zh-TW": zhTW,
  ru,
  uk,
  ja,
  ko,
  es,
  "pt-BR": ptBR,
  de,
  fr,
};

export const LANG_OPTIONS: readonly { id: LangPref; label: string }[] = [
  { id: "auto", label: "Auto" },
  { id: "en", label: "English" },
  { id: "zh-CN", label: "简体中文" },
  { id: "zh-TW", label: "繁體中文" },
  { id: "ru", label: "Русский" },
  { id: "uk", label: "Українська" },
  { id: "ja", label: "日本語" },
  { id: "ko", label: "한국어" },
  { id: "es", label: "Español" },
  { id: "pt-BR", label: "Português (BR)" },
  { id: "de", label: "Deutsch" },
  { id: "fr", label: "Français" },
];

export function mapLocale(raw: string | null | undefined): LangCode {
  const s = String(raw ?? "").trim().toLowerCase().replace(/_/g, "-");
  if (!s) return "en";
  if (s === "tchinese" || s.startsWith("zh-hant") || s.startsWith("zh-tw") || s.startsWith("zh-hk") || s.startsWith("zh-mo")) return "zh-TW";
  if (s === "schinese" || s.startsWith("zh-hans") || s.startsWith("zh-cn") || s.startsWith("zh-sg") || s === "zh" || s.startsWith("zh-")) return "zh-CN";
  if (s === "ukrainian" || s === "uk" || s.startsWith("uk-")) return "uk";
  if (s === "russian" || s === "ru" || s.startsWith("ru-")) return "ru";
  if (s === "japanese" || s === "ja" || s.startsWith("ja-")) return "ja";
  if (s === "koreana" || s === "korean" || s === "ko" || s.startsWith("ko-")) return "ko";
  if (s === "spanish" || s === "latam" || s === "es" || s.startsWith("es-")) return "es";
  if (s === "brazilian" || s === "portuguese" || s === "pt" || s.startsWith("pt-")) return "pt-BR";
  if (s === "german" || s === "de" || s.startsWith("de-")) return "de";
  if (s === "french" || s === "fr" || s.startsWith("fr-")) return "fr";
  return "en";
}

export function detectSteamLocale(): LangCode {
  if (typeof window === "undefined") return "en";
  try {
    const lm = (window as any)?.LocalizationManager?.m_rgLocalesToUse?.[0];
    if (lm) return mapLocale(lm);
    const docLang = typeof document !== "undefined" ? document.documentElement?.lang : undefined;
    if (docLang) return mapLocale(docLang);
    const navLang = typeof navigator !== "undefined" ? navigator.language : undefined;
    if (navLang) return mapLocale(navLang);
  } catch {
    // ignore
  }
  return "en";
}

let langPref: LangPref = "auto";
let activeLang: LangCode = detectSteamLocale();

export function setLangPref(pref: string): LangCode {
  const clean = String(pref ?? "auto").trim();
  if (clean === "auto" || !clean) {
    langPref = "auto";
    activeLang = detectSteamLocale();
  } else if (clean in LOCALES) {
    langPref = clean as LangCode;
    activeLang = clean as LangCode;
  } else {
    langPref = "auto";
    activeLang = detectSteamLocale();
  }
  return activeLang;
}

export function getLangPref(): LangPref {
  return langPref;
}

export function getActiveLang(): LangCode {
  return activeLang;
}

export function langLabel(code: LangPref): string {
  return LANG_OPTIONS.find((o) => o.id === code)?.label ?? code;
}

// one text: {name} placeholders filled from p; active locale with automatic en fallback
export function t(key: Key, p: Record<string, string | number> = {}): string {
  const dict = LOCALES[activeLang] ?? en;
  const s = dict[key] ?? en[key] ?? key;
  return s.replace(/\{(\w+)\}/g, (m, k) => (k in p ? String(p[k]) : m));
}
const has = (key: string): key is Key => key in en;
// a dynamic key (backend id) or the fallback text
export const tOr = (key: string, fallback: string, p?: Record<string, string | number>) => has(key) ? t(key, p) : fallback;

// 0.8.16: «FSR 4 Fast» (live model=fsr4fast) = the same AMD network in the provider's fast mode, about twice as fast
// NOFG (2026-11-15): «FSR 4 · any game» (fsr4any, the lp0 layer) is gone with frame generation
// DITTO (0.8.23): «DittoSR» (live model=dittosr), DittoSR 0.5.4 through the fork's FFX backend, FSR 3 when it cannot load
// ANF (branch anf-model): «ANF» (live model=anf), Adreno Neural Fusion (Qualcomm) on the NPU; the panel lists it only when the backend says it is offered
export type ModelId = "fsr4" | "fsr4fast" | "anf" | "fsr3" | "dittosr" | "sgsr2";
export const MODEL_IDS: ModelId[] = ["fsr4", "fsr4fast", "anf", "fsr3", "dittosr", "sgsr2"];  // NOFSR (2026-11-11): «FSR 4 · any game» out
export const MODEL_NAME: Record<string, string> = {
  fsr4: "FSR 4", fsr4fast: "FSR 4 Fast", anf: "ANF", fsr3: "FSR 3", dittosr: "DittoSR", sgsr2: "SGSR 2",
};
export const MODEL_TAG: Record<ModelId | "off", string> = {
  off: "Native",
  fsr4: "NPU · Best",
  fsr4fast: "NPU · Fast",
  anf: "NPU · Light",
  fsr3: "GPU",
  dittosr: "GPU",
  sgsr2: "GPU · Light",
};
export const modelTag = (m: ModelId | "off") => t(`model.tag.${m}` as Key);
// one short line under each model card: what it is (the status card says what it does in this game)
export const modelNote = (m: ModelId | "off") => t(`model.note.${m}` as Key);

// ---- the game check (gamecheck.verdict): why a game cannot be upscaled
export const reasonText = (r?: string | null) => r ? tOr(`reason.${r}`, r) : "";
// which item to pick in the game's graphics menu (= py_modules/sgsr3.py menu_hint, the same English words as the fallback)
export function menuHint(inputs: string[] | undefined | null, fallback: string): string {
  if (!inputs) return fallback;
  const fsr = inputs.filter((i) => i.startsWith("FSR"));
  if (fsr.length) return t(inputs.includes("DLSS") ? "menu.fsr_dlss" : "menu.fsr", { fsr: fsr[0] });
  if (inputs.includes("DLSS")) return t(inputs.includes("XeSS") ? "menu.dlss_xess" : "menu.dlss");
  if (inputs.includes("XeSS")) return t("menu.xess");
  return t("menu.any");
}

// ---- the one thing to do (presets.hint ids; main.py chip_no_npu)
export function hintText(h: { id: string; code?: string; got?: string; res?: string; soc?: string; chip?: string }): string {
  const px = (s?: string) => (s ?? "").replace("x", "×");
  if (h.code === "chip_no_npu") {
    // 0.8.16: the id is the backend's sentence (an older panel prints it as it is); the words come from here
    return h.soc === "SM8750" ? t("hint.chip_v79") : t("hint.chip_other", { chip: h.chip || t("hint.chip_unknown") });
  }
  if (h.id === "game_res") return t("hint.game_res", { got: px(h.got), res: px(h.res) });
  return tOr(`hint.${h.id}`, h.id, { cmd: NPU_INSTALL_CMD });
}

// why FSR 4's network is on the GPU (the fork's "Vela NPU: fallback <reason>")
export const npuReason = (r?: string | null) => tOr(`npu_reason.${r ?? ""}`, t("npu_reason.other", { r: r ?? "?" }));

// ---- 0.8.16: «Report a problem» (py_modules/report.py)
export const REPORT_REASONS = ["crash", "fsr", "image", "slow", "other"] as const;
export type ReportReason = typeof REPORT_REASONS[number];
export const reportWhy = (w: string) => tOr(`rp.why.${w}`, w);

// ---- updates (py_modules/updater.py UpdateError codes; "network:<why>", "github:<code>")
export function updateError(e: string | null | undefined): string {
  const m = String(e ?? "");
  if (!m) return "";
  const [code, rest] = [m.split(":")[0], m.slice(m.indexOf(":") + 1)];
  if (code === "network") return t("up.err.network");
  if (code === "github") return t("up.err.github", { code: rest });
  return tOr(`up.err.${code}`, t("up.err.other", { why: m }));
}

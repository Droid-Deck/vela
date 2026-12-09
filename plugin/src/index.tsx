import { addEventListener, callable, definePlugin, removeEventListener, toaster, useQuickAccessVisible } from "@decky/api";
import {
  DialogButton, Focusable, GamepadButton, GamepadEvent, PanelSection, PanelSectionRow, Router, staticClasses, TextField,
} from "@decky/ui";
import { CSSProperties, memo, ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { LuScanEye } from "react-icons/lu";
import { makePoll, makeSerial } from "./serial";
import { Check, RED, S3State, statusOf, YELLOW } from "./status";
import {
  getActiveLang, getLangPref, hintText, Key, LANG_OPTIONS, langLabel, LangPref, menuHint, MODEL_IDS, MODEL_NAME, ModelId, modelTag,
  NAME, REPORT_REASONS, ReportReason, reportWhy, setLangPref, t, tOr, updateError, VERSION,
} from "./strings";

declare const SteamClient: any;
declare const appStore: any;

// ---- backend contract -----------------------------------------------------------------------------------------------
type Res<T> = { ok: true; data: T } | { ok: false; error: string };
type Hint = { id: string; code?: string; got?: string; res?: string; soc?: string; chip?: string };
type SrTelemetry = {
  state: "active" | "bypass" | "idle_res" | "surf_cap" | "npu_err";
  mode: string;
  inW: number;
  inH: number;
  outW: number;
  outH: number;
  npuMs: number;
  graph?: string;
  override?: number;
  ts: number;
};
type FgTelemetry = {
  state: "active" | "standby" | "low_fps";
  W: number;
  H: number;
  mult: number;
  baseFps: number;
  shownFps: number;
  resumeFps?: number;
  npuMs: number;
  fused?: number;
  emaFrameMs?: number;
  emaCpuMs?: number;
  emaGpuQMs?: number;
  ts: number;
};
type AdvisorAction = {
  type: "fg_quality" | "model" | "sr_model" | "fastgrid" | "fg_enable" | string;
  value: any;
};
type AdvisorMetrics = {
  gpu_busy?: number;
  cpu_max?: number;
  npu_ms?: number;
  base_fps?: number;
  shown_fps?: number;
  s3_fps?: number;
  gpu_clk_ratio?: number;
  ema_frame_ms?: number;
  ema_cpu_ms?: number;
  ema_gpu_q_ms?: number;
};
type AdvisorHint = {
  id: string;
  tone: "blue" | "amber";
  action?: AdvisorAction | null;
  params?: Record<string, string | number>;
  metrics?: AdvisorMetrics;
};
type NpuPowerMode = "auto" | "eco" | "perf";
type OsWarning = { id: string; os: string; mesa: string };
type UserSettings = {
  lang: LangPref;
  npu_power_mode?: NpuPowerMode;
  auto_eco_battery?: boolean;
  paused_all?: boolean;
  os_warning?: OsWarning | null;
};
type NpuConflict = {
  id: string;
  scope: "fg" | "sr" | "both" | "upscale";
  title: string;
  detail: string;
  tokens: string[];
};
type SrModelId = "off" | "cunny" | "cunny_hq";
type SrResId = "game" | "480p" | "540p" | "600p" | "648p" | "720p" | "800p";
type SrInResId = "auto" | "540p" | "600p" | "720p" | "800p" | "960p";
type FgMultId = "auto" | 2 | 3 | 4;
type FgQualityId = "ultra" | "quality" | "fast";
type SrModelInfo = { id: "cunny" | "cunny_hq"; name: string; tag: string; ready: boolean };
type NpuExtraState = {
  sr: SrModelId | "qsr" | "sesr" | "quality" | "ultra" | "performance";
  sr_res?: SrResId;
  sr_in_res?: SrInResId;
  sr_temporal?: boolean;
  sr_sharp?: number;
  sr_edge_aa?: number;
  sr_models?: SrModelInfo[];
  fg: boolean;
  fg_mult?: FgMultId;
  fg_cap?: number;
  fg_target_fps?: number;
  fg_quality?: FgQualityId;
  fg_quality_pinned?: boolean;
  fg_lowfps_guard?: boolean;
  fg_rife_ready?: boolean;
  fg_ultra_ready?: boolean;
  gs_fps_limit?: number;
  gs_refresh?: number;
  sr_layer: boolean;
  fg_layer: boolean;
  sr_installed: boolean;
  fg_installed: boolean;
  sr_ready: boolean;
  sr_cunny_ready?: boolean;
  sr_cunny_hq_ready?: boolean;
  sr_ultra_ready?: boolean;
  fg_ready: boolean;
  active: boolean;
  fg_live?: boolean;
  fg_loaded?: boolean;
  fg_running?: boolean;
  fg_needs_restart?: boolean;
  sr_live?: boolean;
  sr_running?: string;
  sr_needs_restart?: boolean;
  sr_tokens_stale?: boolean;
  sr_res_stale?: boolean;
  fg_tokens_stale?: boolean;
  conflicts?: NpuConflict[];
  sr_telemetry?: SrTelemetry | null;
  fg_telemetry?: FgTelemetry | null;
};
type GameState = {
  appid: string; running: boolean; sgsr3: S3State; check: Check; scan?: { inputs?: string[] | null };
  models: { id: ModelId; ok: boolean; why?: string | null }[]; model: ModelId | "off"; hint: Hint | null;
  learned?: { folder: string; confirmed: boolean } | null; handoff?: boolean;
  llfg_on?: boolean; layer_on?: boolean; launch_fix?: boolean; window_fix?: boolean;
  not_in_launch?: "wrapped" | "left_out" | null;
  report?: ReportPanel | null;
  npu_extra?: NpuExtraState | null;
  launch_warnings?: NpuConflict[];
  advisor?: AdvisorHint | null;
  advisor_metrics?: AdvisorMetrics | null;
  run_secs?: number | null;
  vk_dlss?: boolean;
  dx12_choice?: boolean;
  lang?: LangPref;
  npu_power_mode?: NpuPowerMode;
  auto_eco_battery?: boolean;
  paused_all?: boolean;
  npu_has_update?: boolean;
  os_warning?: OsWarning | null;
};
type Pending = { key: string; appid: string; why: string[] };
type ReportPanel = { configured: boolean; rate_left: number; auto_prompt: boolean; pending: Pending | null };
type Preview = {
  id: string; files: { name: string; bytes: number }[]; zip_bytes: number; status: string;
  report_id: string | null; configured: boolean; rate_left: number; path: string; why: string[];
};
type Switched = { launch_options: string | null; resolution?: string | null };
type UpdateState = {
  enabled: boolean; current: string; latest: string | null; available: boolean; checked_at: number | null; error: string | null;
  managed_by_store?: boolean;
};
type Install = { url: string; name: string; version: string; hash: string; install_type: number };
type NpuUpdateJob = {
  state: "idle" | "running" | "ok" | "ok_npu_off" | "error";
  stage: string;
  error: string | null;
  error_code?: string | null;
  rolled_back?: boolean;
  exit_code: number | null;
  lines: string[];
};
type NpuUpdateStatus = {
  installed_pkg: number | null;
  install_mode?: "user" | "sysext" | null;
  rootless_ready?: boolean;
  can_migrate?: boolean;
  latest_pkg: number | null;
  latest_tag: string | null;
  raw_size: number | null;
  has_update: boolean;
  passwordless: boolean;
  job: NpuUpdateJob;
};
type NpuUpdateStartRes = { ok: boolean; need_password?: boolean; error?: string; passwordless?: boolean; already_running?: boolean; mode?: "user" | "sysext" };
type NpuUninstallRes = { ok: boolean; uninstalled?: boolean; error?: string };

function wrap<A extends any[], T>(name: string) {
  const fn = callable<A, Res<T>>(name);
  return async (...args: A): Promise<T> => {
    const r = await fn(...args);
    if (!r.ok) throw new Error(r.error);
    return r.data;
  };
}
const api = {
  game: wrap<[appid: string, window: string | null, launch: string | null], GameState>("game_state"),
  applyModel: wrap<[appid: string, model: string, launch: string | null, resolution: string | null], Switched>("apply_model"),
  setFastGrid: wrap<[appid: string, grid: number], { fastgrid: number }>("set_fast_grid"),
  setNpuExact: wrap<[appid: string, exact: boolean], { npuexact: number }>("set_npu_exact"),
  resetGame: wrap<[appid: string, launch: string | null], Switched>("reset_game"),
  setTargetOverride: wrap<[appid: string, exe: string | null, proxyDll: string | null, launch: string | null, resolution: string | null], { launch_options: string | null; resolution?: string | null; changed: boolean; reapplied: boolean }>("set_target_override"),
  applyNpuSr: wrap<[appid: string, mode: string | null, launch: string | null, res?: string | null, temporal?: boolean | null, sharp?: number | null, inRes?: SrInResId | null, edgeAa?: number | null], { launch_options: string | null; npu_extra: NpuExtraState; resolution?: string | null }>("apply_npu_sr"),
  applyNpuFg: wrap<[appid: string, on: boolean, launch: string | null, mult?: FgMultId | null, cap?: number | null, quality?: FgQualityId | null, lowfpsGuard?: boolean | null, targetFps?: number | null], { launch_options: string | null; npu_extra: NpuExtraState }>("apply_npu_fg"),
  getSettings: wrap<[], UserSettings>("get_settings"),
  setLang: wrap<[code: LangPref], { lang: LangPref }>("set_lang"),
  setNpuPowerMode: wrap<[mode: NpuPowerMode, autoEco?: boolean | null], { npu_power_mode: NpuPowerMode; auto_eco_battery: boolean }>("set_npu_power_mode"),
  setPausedAll: wrap<[paused: boolean], { paused_all: boolean }>("set_paused_all"),
  fixConflict: wrap<[appid: string, tokens: string[], launch: string | null], { launch_options: string | null }>("fix_conflict"),
  llfgOff: wrap<[appid: string, launch: string | null], Switched>("llfg_off"),
  launchFix: wrap<[appid: string, launch: string | null], { launch_options: string | null }>("launch_fix"),
  windowFix: wrap<[appid: string], { resolution: string | null }>("window_fix"),
  reportPrepare: wrap<[appid: string, reason: string, text: string, launch: string | null, name: string, log: string | null], Preview>("report_prepare"),
  reportSend: wrap<[id: string], { report_id: string }>("report_send"),
  reportDismiss: wrap<[key: string, never: boolean], ReportPanel>("report_dismiss"),
  updateState: wrap<[auto: boolean], UpdateState>("update_state"),
  updateCheck: wrap<[], UpdateState>("update_check"),
  updateEnable: wrap<[on: boolean], UpdateState>("update_enable"),
  updatePrepare: wrap<[], Install>("update_prepare"),
  npuUpdateStatus: wrap<[refresh: boolean], NpuUpdateStatus>("npu_update_status"),
  npuUpdateStart: wrap<[password: string], NpuUpdateStartRes>("npu_update_start"),
  npuMigrateUser: wrap<[password: string], NpuUpdateStartRes>("npu_migrate_user"),
  checkNpuUpdate: wrap<[ttl?: number], { has_update?: boolean }>("check_npu_update"),
  uninstallNpuUser: wrap<[], NpuUninstallRes>("uninstall_npu_user"),
};

// one-time fixes of a game set up by an older Vela, once per game while the plugin is loaded
let llfgFixed = "";
const serial = makeSerial();
let launchSeen: string | null = null;
let launchKept = "";
let layerFixed = "";
let windowFixed = "";
let srTokensFixed = "";
let fgTokensFixed = "";
let srResFixed = "";

// ---- Steam helpers --------------------------------------------------------------------------------------------------
const isShortcut = (appid: string) => Number(appid) >= 2 ** 31 || Number(appid) < 0;
// Short-lived cache of our own fire-and-forget SetAppLaunchOptions write so back-to-back mutations
// (e.g. pickModel + toggleFg) never read a stale cached strLaunchOptions from SteamClient.
const lastWrittenLaunch = new Map<string, { val: string; at: number }>();
const LAUNCH_CACHE_MS = 2500;
function setLaunchOptions(appid: string, o: string) {
  lastWrittenLaunch.set(appid, { val: o, at: Date.now() });
  if (isShortcut(appid)) SteamClient.Apps.SetShortcutLaunchOptions(Number(appid), o);
  else SteamClient.Apps.SetAppLaunchOptions(Number(appid), o);
}
function launchOptions(appid: string, useCache = true): Promise<string | null> {
  if (useCache) {
    const hit = lastWrittenLaunch.get(appid);
    if (hit && Date.now() - hit.at < LAUNCH_CACHE_MS) {
      return Promise.resolve(hit.val);
    }
  }
  return new Promise((resolve) => {
    let done = false;
    let reg: any = null;
    const finish = (v: string | null) => {
      if (done) return;
      done = true;
      setTimeout(() => reg?.unregister?.(), 0);
      resolve(v);
    };
    try {
      const key = isShortcut(appid) ? "strShortcutLaunchOptions" : "strLaunchOptions";
      reg = SteamClient.Apps.RegisterForAppDetails(Number(appid), (d: any) => {
        if (typeof d?.[key] === "string") finish(d[key]);
      });
    } catch {
      finish(null);
    }
    setTimeout(() => finish(null), 10000);
  });
}
function runningApp(): { appid: string; name: string } | null {
  const app = (Router as any).MainRunningApp;
  return app ? { appid: String(app.appid), name: app.display_name } : null;
}
function pageApp(): { appid: string; name: string } | null {
  try {
    const path: string = (Router as any).WindowStore?.GamepadUIMainWindowInstance?.m_history?.location?.pathname ?? "";
    const m = path.match(/^\/library\/app\/(\d+)/);
    if (!m) return null;
    const ov = appStore?.GetAppOverviewByAppID?.(Number(m[1]));
    return { appid: m[1], name: ov?.display_name ?? `App ${m[1]}` };
  } catch {
    return null;
  }
}
const currentApp = () => runningApp() ?? pageApp();
async function steamResolution(appid: string): Promise<string | null> {
  try {
    const r = await SteamClient.Apps.GetResolutionOverrideForApp(Number(appid));
    return r === undefined || r === null ? null : String(r);
  } catch {
    return null;
  }
}
const appName = (appid: string, fallback?: string) => {
  try {
    return appStore?.GetAppOverviewByAppID?.(Number(appid))?.display_name ?? fallback ?? `App ${appid}`;
  } catch {
    return fallback ?? `App ${appid}`;
  }
};

// ---- design tokens & helpers ----------------------------------------------------------------------------------------
type TabId = "upscale" | "fg" | "system";
const TABS: readonly { id: TabId; labelKey: Key }[] = [
  { id: "upscale", labelKey: "ui.tab.upscale" },
  { id: "fg", labelKey: "ui.tab.fg" },
  { id: "system", labelKey: "ui.tab.system" },
];

type PillTone = "green" | "blue" | "amber" | "muted";
const PILL_STYLES: Record<PillTone, CSSProperties> = {
  green: { background: "rgba(16,185,129,0.16)", color: "#6ee7b7", border: "1px solid rgba(16,185,129,0.34)" },
  blue: { background: "rgba(56,189,248,0.16)", color: "#7dd3fc", border: "1px solid rgba(56,189,248,0.34)" },
  amber: { background: "rgba(245,158,11,0.16)", color: "#fcd34d", border: "1px solid rgba(245,158,11,0.36)" },
  muted: { background: "rgba(255,255,255,0.06)", color: "#94a3b8", border: "1px solid rgba(255,255,255,0.12)" },
};
const DOT_GREEN = "#34d399";
const DOT_BLUE = "#38bdf8";
const DOT_AMBER = "#fbbf24";
const DOT_RED = "#f87171";
const DOT_MUTED = "#64748b";

const CARD: CSSProperties = {
  background: "rgba(255,255,255,0.045)",
  border: "1px solid rgba(255,255,255,0.09)",
  borderRadius: 9,
  padding: "8px 10px",
  boxSizing: "border-box",
  overflow: "hidden",
};
const AMBER_PILL: CSSProperties = {
  borderRadius: 8,
  padding: "6px 9px",
  background: "rgba(245,158,11,0.15)",
  border: "1px solid rgba(245,158,11,0.32)",
  fontSize: 11.5,
  fontWeight: 500,
  color: "#fcd34d",
  lineHeight: 1.35,
  boxSizing: "border-box",
  wordBreak: "break-word",
};
const HINT_LINE: CSSProperties = {
  fontSize: 11,
  color: "#94a3b8",
  lineHeight: 1.3,
  padding: "1px 2px 0",
  wordBreak: "break-word",
};
const SMALL: CSSProperties = { fontSize: 11, lineHeight: 1.35, color: "#94a3b8", wordBreak: "break-word" };
const ELLIPSIS: CSSProperties = { whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" };
const SECTION_LABEL: CSSProperties = {
  fontSize: 10,
  fontWeight: 700,
  letterSpacing: "0.05em",
  textTransform: "uppercase",
  color: "#94a3b8",
  padding: "2px 2px 0",
};

// Scoped GamepadUI focus styles: ensures Steam's .gpfocus class and our focus state ALWAYS stand out clearly.
const VELA_CSS = `
.vela-btn {
  transition: transform 90ms ease, box-shadow 90ms ease, background 90ms ease, border-color 90ms ease !important;
  outline: none !important;
  overflow: hidden !important;
}
.vela-tile.gpfocus, .vela-tile:focus, .vela-tile.vela-focused {
  background: rgba(255, 255, 255, 0.24) !important;
  border-color: #ffffff !important;
  box-shadow: inset 0 0 0 1px #ffffff, 0 0 12px rgba(56, 189, 248, 0.6) !important;
  transform: translateY(-1px) !important;
}
.vela-tile.vela-active.gpfocus, .vela-tile.vela-active:focus, .vela-tile.vela-active.vela-focused {
  background: linear-gradient(135deg, #25a9ff, #0284c7) !important;
  border-color: #ffffff !important;
  box-shadow: inset 0 0 0 1px #ffffff, 0 0 14px rgba(56, 189, 248, 0.75) !important;
}
.vela-tab.gpfocus, .vela-tab:focus, .vela-tab.vela-focused {
  background: #ffffff !important;
  color: #0b1220 !important;
  border-color: #ffffff !important;
  box-shadow: inset 0 0 0 1.5px #38bdf8, 0 2px 10px rgba(255, 255, 255, 0.35) !important;
}
.vela-action.gpfocus, .vela-action:focus, .vela-action.vela-focused {
  background: #ffffff !important;
  color: #0b1220 !important;
  border-color: #ffffff !important;
  box-shadow: inset 0 0 0 1.5px #38bdf8, 0 2px 10px rgba(255, 255, 255, 0.3) !important;
}
`;

type VelaBtnVariant = "tile" | "tab" | "action" | "primary";
const VelaBtn = memo(function VelaBtn({
  variant = "action",
  active = false,
  disabled = false,
  busy = false,
  preferredFocus,
  style,
  onClick,
  children,
}: {
  variant?: VelaBtnVariant;
  active?: boolean;
  disabled?: boolean;
  busy?: boolean;
  preferredFocus?: boolean;
  style?: CSSProperties;
  onClick?: () => void;
  children: ReactNode;
}) {
  const [focused, setFocused] = useState(false);
  const isTile = variant === "tile";
  const isTab = variant === "tab";
  const isPrimary = variant === "primary";

  let base: CSSProperties;
  if (isTile) {
    base = {
      minWidth: 0,
      width: "100%",
      flex: 1,
      margin: 0,
      padding: "8px 10px",
      textAlign: "left",
      borderRadius: 8,
      lineHeight: 1.25,
      boxSizing: "border-box",
      background: focused
        ? (active ? "linear-gradient(135deg, #25a9ff, #0284c7)" : "rgba(255,255,255,0.22)")
        : (active ? "linear-gradient(135deg, rgba(26,159,255,0.34), rgba(14,165,233,0.16))" : "rgba(255,255,255,0.06)"),
      border: focused ? "2px solid #ffffff" : (active ? "1.5px solid #38bdf8" : "1px solid rgba(255,255,255,0.11)"),
      boxShadow: focused ? "0 0 0 1px #ffffff, 0 0 14px rgba(56,189,248,0.6)" : "none",
      transform: focused ? "translateY(-1px)" : "none",
      color: "#edf1f7",
      opacity: disabled && !active ? 0.4 : busy ? 0.78 : 1,
    };
  } else if (isTab) {
    base = {
      minWidth: 0,
      width: "100%",
      flex: 1,
      margin: 0,
      padding: "6px 4px",
      borderRadius: 7,
      fontSize: 11.5,
      fontWeight: 700,
      lineHeight: 1.2,
      display: "flex",
      alignItems: "center",
      justifyContent: "center",
      gap: 5,
      boxSizing: "border-box",
      background: focused ? "#ffffff" : (active ? "#1a9fff" : "rgba(255,255,255,0.065)"),
      color: focused ? "#0b1220" : (active ? "#ffffff" : "#cbd5e1"),
      border: focused ? "1.5px solid #ffffff" : (active ? "1px solid #38bdf8" : "1px solid rgba(255,255,255,0.10)"),
      boxShadow: focused ? "0 0 0 2px #38bdf8, 0 2px 10px rgba(255,255,255,0.32)" : "none",
    };
  } else {
    base = {
      minWidth: 0,
      width: "100%",
      margin: 0,
      padding: "7px 10px",
      fontSize: 12,
      fontWeight: 600,
      borderRadius: 7,
      lineHeight: 1.25,
      boxSizing: "border-box",
      background: focused ? "#ffffff" : (isPrimary || active ? "#1a9fff" : "rgba(255,255,255,0.08)"),
      color: focused ? "#0b1220" : (isPrimary || active ? "#ffffff" : "#e2e8f0"),
      border: focused ? "1.5px solid #ffffff" : (isPrimary || active ? "1px solid #38bdf8" : "1px solid rgba(255,255,255,0.12)"),
      boxShadow: focused ? "0 0 0 2px #38bdf8, 0 2px 10px rgba(255,255,255,0.28)" : "none",
      opacity: disabled ? 0.45 : busy ? 0.78 : 1,
    };
  }

  const cls = [
    "vela-btn",
    isTile ? "vela-tile" : isTab ? "vela-tab" : "vela-action",
    active ? "vela-active" : "",
    focused ? "vela-focused" : "",
  ].filter(Boolean).join(" ");

  return (
    <DialogButton
      className={cls}
      disabled={disabled}
      preferredFocus={preferredFocus}
      noFocusRing={true}
      onGamepadFocus={() => setFocused(true)}
      onGamepadBlur={() => setFocused(false)}
      onClick={() => {
        if (!disabled && !busy && onClick) onClick();
      }}
      style={{ ...base, ...style }}
    >
      {children}
    </DialogButton>
  );
});

function VelaToggleRow({
  label,
  description,
  checked,
  disabled = false,
  busy = false,
  preferredFocus,
  onChange,
}: {
  label: string;
  description?: string;
  checked: boolean;
  disabled?: boolean;
  busy?: boolean;
  preferredFocus?: boolean;
  onChange: (next: boolean) => void;
}) {
  return (
    <VelaBtn
      variant="tile"
      active={checked}
      disabled={disabled}
      busy={busy}
      preferredFocus={preferredFocus}
      onClick={() => onChange(!checked)}
      style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, padding: "8px 10px" }}
    >
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontSize: 12.5, fontWeight: 700, color: "#fff", ...ELLIPSIS }}>{label}</div>
        {description && (
          <div style={{ fontSize: 11, color: checked ? "#e0f2fe" : "#94a3b8", marginTop: 2, ...ELLIPSIS }}>{description}</div>
        )}
      </div>
      <div
        style={{
          width: 36,
          height: 20,
          borderRadius: 10,
          flexShrink: 0,
          padding: 2,
          boxSizing: "border-box",
          display: "flex",
          alignItems: "center",
          justifyContent: checked ? "flex-end" : "flex-start",
          background: checked ? "#38bdf8" : "rgba(255,255,255,0.18)",
          border: checked ? "1px solid rgba(255,255,255,0.45)" : "1px solid rgba(255,255,255,0.16)",
        }}
      >
        <div style={{ width: 14, height: 14, borderRadius: "50%", background: "#ffffff", boxShadow: "0 1px 2px rgba(0,0,0,0.35)" }} />
      </div>
    </VelaBtn>
  );
}

function chunkPairs<T>(items: readonly T[]): T[][] {
  const rows: T[][] = [];
  for (let i = 0; i < items.length; i += 2) rows.push(items.slice(i, i + 2));
  return rows;
}

function StatusPill({ text, tone }: { text: string; tone: PillTone }) {
  return (
    <span style={{ fontSize: 10.5, fontWeight: 600, padding: "2px 6px", borderRadius: 5, lineHeight: 1.3, ...ELLIPSIS, ...PILL_STYLES[tone] }}>
      {text}
    </span>
  );
}

function TabDot({ color }: { color: string }) {
  return <span style={{ width: 5, height: 5, borderRadius: "50%", background: color, display: "inline-block", flexShrink: 0 }} />;
}

// ---- ReportBox (compact, inside System tab) -------------------------------------------------------------------------
function sendError(e: any): string {
  const m = String(e?.message ?? e);
  if (m === "not_configured") return "";
  if (m.startsWith("rate_limited:")) return t("rp.rateLimited", { min: Math.max(1, Math.ceil(Number(m.split(":")[1]) / 60)) });
  return t("rp.failed", { why: m.replace(/^(relay|network):/, "") });
}
type Target = { appid: string; name: string; log: string | null };
function ReportBox({ game, rp, onDone }: { game: { appid: string; name: string }; rp: ReportPanel | null | undefined; onDone: () => void }) {
  const [open, setOpen] = useState(false);
  const [target, setTarget] = useState<Target | null>(null);
  const [reason, setReason] = useState<ReportReason>("crash");
  const [text, setText] = useState("");
  const [phase, setPhase] = useState<"form" | "collecting" | "preview" | "sending" | "done">("form");
  const [pv, setPv] = useState<Preview | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [dismissedKey, setDismissedKey] = useState<string | null>(null);
  const reset = () => { setOpen(false); setTarget(null); setPhase("form"); setPv(null); setMsg(null); setText(""); };
  const start = (tg: Target, r: ReportReason) => {
    setTarget(tg); setReason(r); setPhase("form"); setPv(null); setMsg(null); setOpen(true);
  };
  const collect = async () => {
    const tg = target ?? { appid: game.appid, name: game.name, log: null };
    setPhase("collecting"); setMsg(null);
    try {
      const launch = await launchOptions(tg.appid);
      const p = await api.reportPrepare(tg.appid, reason, text.slice(0, 500), launch, tg.name, tg.log);
      setPv(p); setPhase("preview");
      if (!p.configured) setMsg(t("rp.notConfigured", { path: p.path }));
    } catch (e: any) {
      setMsg(String(e?.message ?? e)); setPhase("form");
    }
  };
  const send = async () => {
    if (!pv) return;
    setPhase("sending"); setMsg(null);
    try {
      const r = await api.reportSend(pv.id);
      setMsg(t("rp.sent", { id: r.report_id })); setPhase("done"); onDone();
    } catch (e: any) {
      setMsg(sendError(e) || t("rp.notConfigured", { path: pv.path })); setPhase("preview");
    }
  };
  const p = rp?.pending;
  if (!open && p && p.key !== dismissedKey) {
    const name = appName(p.appid);
    const answer = async (never: boolean) => {
      setDismissedKey(p.key);
      try {
        await api.reportDismiss(p.key, never);
      } catch {
        setDismissedKey(null);
      }
      onDone();
    };
    const crashy = p.why.some((w) => w === "gpu_hang" || w === "short_run");
    return (
      <div style={{ ...CARD, display: "flex", flexDirection: "column", gap: 7 }}>
        <div style={{ borderRadius: 7, padding: "7px 9px", background: "rgba(245,158,11,0.14)", border: "1px solid rgba(245,158,11,0.32)" }}>
          <div style={{ fontSize: 12, fontWeight: 600, color: "#fcd34d" }}>{t("ui.report.endedEarly", { name })}</div>
          {p.why.length > 0 && <div style={{ fontSize: 11, color: "#cbd5e1", marginTop: 2 }}>{p.why.map(reportWhy).join(" · ")}</div>}
          <Focusable style={{ display: "flex", gap: 6, marginTop: 7 }} flow-children="row">
            <VelaBtn variant="primary" style={{ flex: 1 }}
              onClick={() => start({ appid: p.appid, name, log: p.key }, crashy ? "crash" : "fsr")}>
              {t("ui.report.sendLog")}
            </VelaBtn>
            <VelaBtn style={{ width: "auto", flexShrink: 0 }} onClick={() => answer(false)}>
              {t("ui.report.dismiss")}
            </VelaBtn>
          </Focusable>
          <div style={{ marginTop: 5 }}>
            <VelaBtn style={{ padding: "5px 8px", fontSize: 11 }} onClick={() => answer(true)}>
              {t("rp.askNever")}
            </VelaBtn>
          </div>
        </div>
        <VelaBtn onClick={() => start({ appid: game.appid, name: game.name, log: null }, "crash")}>
          {t("rp.button")}
        </VelaBtn>
      </div>
    );
  }
  if (!open) {
    return (
      <VelaBtn onClick={() => start({ appid: game.appid, name: game.name, log: null }, "crash")}>
        {t("rp.button")}
      </VelaBtn>
    );
  }
  const busy = phase === "collecting" || phase === "sending";
  return (
    <Focusable
      onCancelButton={() => { if (!busy) reset(); }}
      style={{ ...CARD, display: "flex", flexDirection: "column", gap: 7 }}
      flow-children="column"
    >
      <div style={{ fontSize: 11.5, fontWeight: 600, color: "#cbd5e1", ...ELLIPSIS }}>{t("rp.title")} · {target?.name ?? game.name}</div>
      {phase === "form" || phase === "collecting" ? (<>
        <Focusable style={{ display: "flex", flexDirection: "column", gap: 5 }} flow-children="column">
          {chunkPairs(REPORT_REASONS).map((pair, idx) => (
            <Focusable key={idx} style={{ display: "flex", gap: 5 }} flow-children="row">
              {pair.map((r) => (
                <VelaBtn key={r} busy={busy} active={reason === r} onClick={() => setReason(r)}
                  style={{ flex: 1, padding: "6px 7px", textAlign: "left", fontSize: 11, ...ELLIPSIS }}>
                  {reason === r ? "✓ " : ""}{t(`rp.reason.${r}` as Key)}
                </VelaBtn>
              ))}
            </Focusable>
          ))}
        </Focusable>
        <TextField label={t("rp.textLabel")} value={text} disabled={busy}
          onChange={(e: any) => setText(String(e?.target?.value ?? "").slice(0, 500))} />
        <Focusable style={{ display: "flex", gap: 6 }} flow-children="row">
          <VelaBtn variant="primary" busy={busy} onClick={collect} style={{ flex: 1 }}>
            {phase === "collecting" ? t("rp.collecting") : t("rp.collect")}
          </VelaBtn>
          <VelaBtn busy={busy} onClick={reset} style={{ width: "auto", flexShrink: 0 }}>
            {t("rp.cancel")}
          </VelaBtn>
        </Focusable>
      </>) : (<>
        {pv && phase !== "done" && (
          <div style={SMALL}>
            <div>{t("rp.files", { n: pv.files.length, kb: Math.max(1, Math.round(pv.zip_bytes / 1024)) })}</div>
            {pv.files.map((f) => <div key={f.name}>• {f.name} · {Math.max(1, Math.round(f.bytes / 1024))} KB</div>)}
          </div>
        )}
        <Focusable style={{ display: "flex", gap: 6 }} flow-children="row">
          {phase !== "done" && pv?.configured && (
            <VelaBtn variant="primary" busy={busy} onClick={send} style={{ flex: 1 }}>
              {phase === "sending" ? t("rp.sending") : msg ? t("rp.retry") : t("rp.send")}
            </VelaBtn>
          )}
          <VelaBtn busy={busy} onClick={reset} style={{ flex: phase === "done" ? 1 : undefined, width: phase === "done" ? "100%" : "auto" }}>
            {phase === "done" ? "OK" : t("rp.cancel")}
          </VelaBtn>
        </Focusable>
      </>)}
      {msg && <div style={{ ...SMALL, color: phase === "done" ? "#6ee7b7" : "#cbd5e1" }}>{msg}</div>}
    </Focusable>
  );
}

// ---- updates (inside System tab; subtle dot on System tab when available) -------------------------------------------
type Updates = ReturnType<typeof useUpdates>;
function useUpdates(visible: boolean) {
  const [st, setSt] = useState<UpdateState | null>(null);
  const [manual, setManual] = useState<"checking" | "done" | null>(null);
  const [phase, setPhase] = useState<"idle" | "preparing" | "confirm">("idle");
  const [msg, setMsg] = useState<string | null>(null);
  useEffect(() => {
    if (!visible) return;
    api.updateState(true).then(setSt).catch(() => undefined);
  }, [visible]);
  const checkNow = async () => {
    setManual("checking"); setMsg(null);
    try {
      setSt(await api.updateCheck());
    } catch (e: any) {
      setMsg(updateError(e?.message ?? String(e)));
    }
    setManual("done");
  };
  const enable = async (on: boolean) => {
    try { setSt(await api.updateEnable(on)); } catch { /* stored value returns on next open */ }
  };
  const install = async () => {
    if (phase === "preparing") return;
    setPhase("preparing"); setMsg(null);
    try {
      const p = await api.updatePrepare();
      const backend = (window as any).DeckyBackend;
      if (!backend?.call) throw new Error("no_decky");
      await backend.call("utilities/install_plugin", p.url, p.name, p.version, p.hash, p.install_type);
      setPhase("confirm");
    } catch (e: any) {
      setMsg(updateError(e?.message ?? String(e))); setPhase("idle");
    }
  };
  return { st, manual, phase, msg, checkNow, enable, install };
}

function UpdateBanner({ up }: { up: Updates }) {
  if (!up.st?.available || up.st?.managed_by_store) return null;
  return (
    <div style={{ borderRadius: 7, padding: "7px 9px", background: "rgba(26,159,255,0.16)", border: "1px solid rgba(56,189,248,0.34)" }}>
      <Focusable style={{ display: "flex", alignItems: "center", gap: 8 }} flow-children="row">
        <div style={{ fontSize: 12, fontWeight: 600, color: "#fff", flexGrow: 1 }}>{t("up.available", { v: up.st.latest ?? "" })}</div>
        <VelaBtn variant="primary" busy={up.phase === "preparing"} onClick={up.install}
          style={{ width: "auto", flexShrink: 0, padding: "5px 10px", fontSize: 11.5 }}>
          {up.phase === "preparing" ? t("up.preparing") : t("up.update")}
        </VelaBtn>
      </Focusable>
      {up.phase === "confirm" && <div style={{ ...SMALL, marginTop: 4 }}>{t("up.confirm")}</div>}
      {up.msg && <div style={{ ...SMALL, color: "#fcd34d", marginTop: 4 }}>{up.msg}</div>}
    </div>
  );
}

function npuJobError(job: NpuUpdateJob | undefined): string | null {
  if (!job || job.state !== "error") return null;
  const code = job.error_code || (job.error === "bad_password" ? "bad_password" : "");
  if (code === "bad_password") return t("npu_upd.errPw");
  if (code === "network") return t("npu_upd.errNet");
  if (code === "sha256_mismatch" || code === "checksum") return t("npu_upd.errHash");
  if (code === "no_space") return t("npu_upd.errSpace");
  if (code === "no_dsp_part" || code === "no_cdsp") return t("npu_upd.errDsp");
  if (code === "daemon_busy" || code === "cdsp_busy") return t("npu_upd.errBusy");
  if (code === "service_failed" || code === "service_start_failed") return t("npu_upd.errService");
  if (code === "graph_check_failed" || code === "selfcheck_failed") return t("npu_upd.errCheck");
  return t("npu_upd.errFail", { e: job.error ?? "?" });
}

function NpuUpdateCard({ visible, onDone }: { visible: boolean; onDone: () => void }) {
  const [st, setSt] = useState<NpuUpdateStatus | null>(null);
  const [askPw, setAskPw] = useState(false);
  const [migrateMode, setMigrateMode] = useState(false);
  const [pw, setPw] = useState("");
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [confirmUninstall, setConfirmUninstall] = useState(false);
  const [uninstalling, setUninstalling] = useState(false);
  const [infoMsg, setInfoMsg] = useState<string | null>(null);

  const pollStatus = (refreshRemote = false) => {
    api.npuUpdateStatus(refreshRemote).then((s) => {
      setSt((prev) => {
        if (prev?.job.state === "running" && (s.job.state === "ok" || s.job.state === "ok_npu_off")) {
          onDone();
        }
        return s;
      });
    }).catch(() => undefined);
  };

  useEffect(() => {
    if (!visible) return;
    setConfirmUninstall(false);
    pollStatus(false);
    api.checkNpuUpdate(3600).then((r) => {
      if (r?.has_update) pollStatus(false);
    }).catch(() => undefined);
  }, [visible]);

  const running = st?.job.state === "running";
  useEffect(() => {
    if (!visible || !running) return;
    const h = setInterval(() => pollStatus(false), 1200);
    return () => clearInterval(h);
  }, [visible, running]);

  const trigger = async (pass: string, isMigrate = migrateMode) => {
    setErrMsg(null);
    setInfoMsg(null);
    try {
      const r = isMigrate ? await api.npuMigrateUser(pass) : await api.npuUpdateStart(pass);
      if (r.need_password) {
        setMigrateMode(isMigrate);
        setAskPw(true);
        return;
      }
      if (!r.ok) {
        if (r.error === "game_running") setErrMsg(t("npu_upd.errGame"));
        else setErrMsg(t("npu_upd.errFail", { e: r.error ?? "?" }));
        return;
      }
      setPw("");
      setAskPw(false);
      setMigrateMode(false);
      pollStatus(false);
    } catch (e: any) {
      setErrMsg(t("npu_upd.errFail", { e: String(e?.message ?? e) }));
    }
  };

  const doUninstallUser = async () => {
    setErrMsg(null);
    setInfoMsg(null);
    setUninstalling(true);
    try {
      const r = await api.uninstallNpuUser();
      if (!r.ok) {
        if (r.error === "game_running") setErrMsg(t("npu_upd.errGame"));
        else setErrMsg(t("npu_upd.errFail", { e: r.error ?? "?" }));
      } else {
        setConfirmUninstall(false);
        setInfoMsg(t("npu_upd.uninstalled"));
        pollStatus(false);
        onDone();
      }
    } catch (e: any) {
      setErrMsg(t("npu_upd.errFail", { e: String(e?.message ?? e) }));
    } finally {
      setUninstalling(false);
    }
  };

  const inst = st?.installed_pkg;
  const latest = st?.latest_pkg;
  const stageKey = st?.job.stage ? `npu_upd.stage.${st.job.stage}` : "";
  const stageText = stageKey ? tOr(stageKey, t("npu_upd.running")) : t("npu_upd.running");
  let btnLabel = t("npu_upd.installAny");
  if (running) btnLabel = stageText;
  else if (inst == null) btnLabel = latest ? t("npu_upd.install", { v: latest }) : t("npu_upd.installAny");
  else if (st?.has_update && latest) btnLabel = t("npu_upd.update", { v: latest });
  else btnLabel = t("npu_upd.reinstall");

  const jobErr = npuJobError(st?.job);

  return (
    <Focusable style={{ ...CARD, display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12 }}>
        <span style={{ color: "#94a3b8" }}>{t("npu_upd.pkg")}</span>
        <span style={{ color: inst != null ? "#e2e8f0" : DOT_MUTED, fontFamily: "monospace", fontWeight: 600 }}>
          {inst != null ? t("npu_upd.installed", { v: inst }) : t("npu_upd.none")}
          {st?.has_update && latest ? ` → v${latest}` : ""}
        </span>
      </div>
      {!askPw ? (
        <VelaBtn
          variant={st?.has_update || inst == null ? "primary" : "action"}
          busy={running || uninstalling}
          onClick={() => trigger("", false)}
        >
          {btnLabel}
        </VelaBtn>
      ) : (
        <Focusable
          onCancelButton={() => { if (!running) { setAskPw(false); setMigrateMode(false); setPw(""); setErrMsg(null); } }}
          style={{ display: "flex", flexDirection: "column", gap: 6 }}
          flow-children="column"
        >
          <TextField
            label={t("npu_upd.pwLabel")}
            bIsPassword
            value={pw}
            disabled={running}
            onChange={(e: any) => setPw(String(e?.target?.value ?? "").slice(0, 128))}
          />
          <div style={{ ...SMALL, color: "#94a3b8" }}>{t("npu_upd.pwHint")}</div>
          <Focusable style={{ display: "flex", gap: 6 }} flow-children="row">
            <VelaBtn variant="primary" busy={running} onClick={() => trigger(pw, migrateMode)} style={{ flex: 1 }}>
              {t("npu_upd.confirm")}
            </VelaBtn>
            <VelaBtn onClick={() => { setAskPw(false); setMigrateMode(false); setPw(""); setErrMsg(null); }} style={{ flex: 1 }}>
              {t("npu_upd.cancel")}
            </VelaBtn>
          </Focusable>
        </Focusable>
      )}
      {st?.install_mode === "user" && !running && !askPw && (
        !confirmUninstall ? (
          <VelaBtn busy={uninstalling} onClick={() => setConfirmUninstall(true)} style={{ fontSize: 11.5, padding: "6px 10px" }}>
            {t("npu_upd.uninstallUser")}
          </VelaBtn>
        ) : (
          <Focusable style={{ display: "flex", gap: 6 }} flow-children="row">
            <VelaBtn variant="primary" busy={uninstalling} onClick={doUninstallUser} style={{ flex: 1, fontSize: 11.5 }}>
              {t("npu_upd.uninstallConfirm")}
            </VelaBtn>
            <VelaBtn busy={uninstalling} onClick={() => setConfirmUninstall(false)} style={{ flex: 1, fontSize: 11.5 }}>
              {t("npu_upd.cancel")}
            </VelaBtn>
          </Focusable>
        )
      )}
      {st?.can_migrate && st?.install_mode === "sysext" && !running && !askPw && (
        <Focusable style={{ display: "flex", flexDirection: "column", gap: 5 }} flow-children="column">
          <div style={{ ...SMALL, color: "#94a3b8" }}>{t("npu_upd.canMigrate")}</div>
          <VelaBtn busy={running} onClick={() => trigger("", true)} style={{ fontSize: 11.5, padding: "6px 10px" }}>
            {t("npu_upd.switchUser")}
          </VelaBtn>
        </Focusable>
      )}
      {running && st?.job.lines.length ? (
        <div style={{ ...SMALL, color: "#7dd3fc", fontFamily: "monospace", ...ELLIPSIS }}>
          {st.job.lines[st.job.lines.length - 1]}
        </div>
      ) : null}
      {st?.job.state === "ok" && <div style={{ ...SMALL, color: "#4ade80", fontWeight: 600 }}>✓ {t("npu_upd.done")}</div>}
      {st?.job.state === "ok_npu_off" && <div style={AMBER_PILL}>{t("npu_upd.doneGpuFallback")}</div>}
      {infoMsg && <div style={{ ...SMALL, color: "#6ee7b7" }}>{infoMsg}</div>}
      {(errMsg || jobErr) && (
        <Focusable style={{ display: "flex", flexDirection: "column", gap: 5 }} flow-children="column">
          <div style={{ ...SMALL, color: "#fcd34d" }}>{errMsg ?? jobErr}</div>
          {st?.job.rolled_back && <div style={{ ...SMALL, color: "#93c5fd" }}>{t("npu_upd.rolledBack")}</div>}
          {st?.job.state === "error" && !running && !askPw && (
            <VelaBtn onClick={() => trigger("", false)} style={{ fontSize: 11.5, padding: "5px 10px" }}>
              {t("npu_upd.tryAgain")}
            </VelaBtn>
          )}
        </Focusable>
      )}
    </Focusable>
  );
}

function UpdateSection({ up }: { up: Updates }) {
  const st = up.st;
  if (st?.managed_by_store) {
    return (
      <div style={{ ...CARD, display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12 }}>
        <span style={{ color: "#94a3b8" }}>{t("up.title")}</span>
        <span style={{ color: "#7dd3fc", fontWeight: 600 }}>{t("up.managedByStore")}</span>
      </div>
    );
  }
  const err = up.manual === "done" && st?.error ? updateError(st.error) : null;
  const upToDate = up.manual === "done" && !st?.available && !err && !up.msg;
  return (
    <Focusable style={{ display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
      <UpdateBanner up={up} />
      <VelaToggleRow
        label={t("up.auto")}
        checked={st?.enabled ?? true}
        disabled={!st}
        onChange={(on: boolean) => up.enable(on)}
      />
      <VelaBtn busy={up.manual === "checking"} onClick={up.checkNow}>
        {up.manual === "checking" ? t("up.checking") : upToDate ? t("ui.upToDate") : t("up.checkNow")}
      </VelaBtn>
      {err && <div style={{ ...SMALL, color: "#fcd34d" }}>{err}</div>}
      {!st?.available && up.msg && <div style={{ ...SMALL, color: "#fcd34d" }}>{up.msg}</div>}
    </Focusable>
  );
}

// ---- Main Tabbed Panel ----------------------------------------------------------------------------------------------
function Content() {
  const visible = useQuickAccessVisible();
  const up = useUpdates(visible);
  const [tab, setTab] = useState<TabId>("upscale");
  const [game, setGame] = useState(currentApp());
  const [res, setRes] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [gs, setGs] = useState<GameState | null>(null);
  const [gsApp, setGsApp] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [targetOpen, setTargetOpen] = useState(false);
  const [srResRestart, setSrResRestart] = useState<string | null>(null);
  const [lang, setLang] = useState<LangPref>(getLangPref());
  const [langOpen, setLangOpen] = useState(false);
  const [npuPower, setNpuPower] = useState<NpuPowerMode>("auto");
  const [autoEco, setAutoEco] = useState<boolean>(true);
  const [pausedAll, setPausedAll] = useState<boolean>(false);
  const [resetConfirm, setResetConfirm] = useState(false);
  const [resetDone, setResetDone] = useState(false);
  const [dismissedAdv, setDismissedAdv] = useState<string | null>(null);
  const [osWarn, setOsWarn] = useState<OsWarning | null>(null);
  const [dismissedOsWarn, setDismissedOsWarn] = useState<boolean>(false);
  const pollGenRef = useRef(0);
  const lastGsJsonRef = useRef("");

  useEffect(() => {
    if (!visible) return;
    if (currentApp()) return;
    api.getSettings().then((s) => {
      if (s?.lang) {
        setLangPref(s.lang);
        setLang(s.lang);
      }
      if (s?.npu_power_mode) setNpuPower(s.npu_power_mode);
      if (typeof s?.auto_eco_battery === "boolean") setAutoEco(s.auto_eco_battery);
      if (typeof s?.paused_all === "boolean") setPausedAll(s.paused_all);
      if ("os_warning" in (s ?? {})) setOsWarn(s.os_warning ?? null);
    }).catch(() => undefined);
  }, [visible]);

  useEffect(() => {
    if (!gs) return;
    if (gs.lang && gs.lang !== lang) {
      setLangPref(gs.lang);
      setLang(gs.lang);
    }
    if (gs.npu_power_mode && gs.npu_power_mode !== npuPower) setNpuPower(gs.npu_power_mode);
    if (typeof gs.auto_eco_battery === "boolean" && gs.auto_eco_battery !== autoEco) setAutoEco(gs.auto_eco_battery);
    if (typeof gs.paused_all === "boolean" && gs.paused_all !== pausedAll) setPausedAll(gs.paused_all);
    if ("os_warning" in gs) setOsWarn(gs.os_warning ?? null);
  }, [gs]);

  const pickLang = (next: LangPref) => {
    setLangPref(next);
    setLang(next);
    setLangOpen(false);
    api.setLang(next).catch(() => undefined);
  };
  const pickNpuPower = (mode: NpuPowerMode, nextAutoEco?: boolean) => {
    setNpuPower(mode);
    if (typeof nextAutoEco === "boolean") setAutoEco(nextAutoEco);
    api.setNpuPowerMode(mode, typeof nextAutoEco === "boolean" ? nextAutoEco : null).catch((e) => toast(e));
  };
  const togglePausedAll = (paused: boolean) => run(async () => {
    setPausedAll(paused);
    await api.setPausedAll(paused);
  });

  useEffect(() => {
    setTargetOpen(false);
    setResetConfirm(false);
    setResetDone(false);
    setDismissedAdv(null);
  }, [game?.appid]);
  useEffect(() => {
    if (srResRestart && (!gs?.running || game?.appid !== srResRestart)) {
      setSrResRestart(null);
    }
  }, [gs?.running, game?.appid, srResRestart]);

  const load = async () => {
    const g = currentApp();
    setGame((prev) => (prev?.appid === g?.appid && prev?.name === g?.name ? prev : g));
    if (!g) return;
    const gen = ++pollGenRef.current;
    try {
      const first = launchSeen !== g.appid;
      const [r, lo] = await Promise.all([
        steamResolution(g.appid),
        first ? launchOptions(g.appid, false) : Promise.resolve(null),
      ]);
      if (gen !== pollGenRef.current) return;
      setRes((prev) => (prev === r ? prev : r));
      if (first) { launchSeen = g.appid; launchKept = ""; }
      const s = await api.game(g.appid, r, lo);
      if (gen !== pollGenRef.current) return;
      const j = JSON.stringify(s);
      if (j !== lastGsJsonRef.current || gsApp !== g.appid) {
        lastGsJsonRef.current = j;
        setGs(s);
        setGsApp(g.appid);
      }
      setErr(null);
    } catch (e: any) {
      if (gen !== pollGenRef.current) return;
      setErr(e?.message ?? String(e));
      lastGsJsonRef.current = "";
      setGs(null);
    }
  };
  useEffect(() => {
    if (!visible) return;
    launchSeen = null;
    lastGsJsonRef.current = "";
    return makePoll(load, 1500);
  }, [visible]);

  const stepTab = (delta: number) => {
    setTab((cur) => {
      const idx = TABS.findIndex((x) => x.id === cur);
      return TABS[(idx + delta + TABS.length) % TABS.length].id;
    });
  };
  const onButtonDown = (evt: GamepadEvent) => {
    const b = evt?.detail?.button;
    if (b === GamepadButton.BUMPER_LEFT) {
      evt.stopPropagation?.();
      evt.preventDefault?.();
      stepTab(-1);
    } else if (b === GamepadButton.BUMPER_RIGHT) {
      evt.stopPropagation?.();
      evt.preventDefault?.();
      stepTab(1);
    }
  };

  // V06: nothing acts on a game until its own state has arrived
  const stale = !game || !gs || gsApp !== game.appid;
  const ready = !stale;
  const toast = (e: any) => toaster.toast({ title: NAME, body: e?.message ?? String(e) });
  const setLaunch = (o: string) => { if (game) setLaunchOptions(game.appid, o); };
  const setOverride = async (r: string | null | undefined) => {
    if (!r || !game) return;
    await SteamClient.Apps.SetAppResolutionOverride(Number(game.appid), r);
    setRes(r);
  };
  const refresh = async () => {
    if (!game) return;
    const gen = ++pollGenRef.current;
    const r = await steamResolution(game.appid);
    const s = await api.game(game.appid, r, null);
    if (gen !== pollGenRef.current) return;
    setRes(r);
    lastGsJsonRef.current = JSON.stringify(s);
    setGs(s);
    setGsApp(game.appid);
  };
  const run = (fn: () => Promise<void>, queued = true) => {
    if (!queued && serial.busy()) return Promise.resolve();
    return serial.run(async () => {
      pollGenRef.current++;
      setBusy(true);
      try {
        await fn();
        await refresh();
      } catch (e: any) {
        toast(e);
      } finally {
        setBusy(false);
      }
    });
  };
  const pick = (m: ModelId | "off", queued = true) => run(async () => {
    if (!game) return;
    const launch = await launchOptions(game.appid);
    const r = await api.applyModel(game.appid, m, launch, res);
    if (typeof r.launch_options === "string" && r.launch_options !== launch) await setLaunch(r.launch_options);
    await setOverride(r.resolution);
  }, queued);
  const pickFastGrid = (grid: number) => run(async () => {
    if (!game) return;
    await api.setFastGrid(game.appid, grid);
  });
  const setNpuExactLive = (exact: boolean) => run(async () => {
    if (!game) return;
    await api.setNpuExact(game.appid, exact);
  });
  const doResetGame = () => run(async () => {
    if (!game) return;
    const launch = await launchOptions(game.appid);
    const r = await api.resetGame(game.appid, launch);
    if (typeof r.launch_options === "string" && r.launch_options !== launch) await setLaunch(r.launch_options);
    if (r.resolution) await setOverride(r.resolution);
    setResetConfirm(false);
    setResetDone(true);
  });
  const pickNpuSr = (mode: SrModelId | null, srRes?: SrResId, srTemporal?: boolean, srSharp?: number, srInRes?: SrInResId | null, srEdgeAa?: number | null) => run(async () => {
    if (!game) return;
    const launch = await launchOptions(game.appid);
    const r = await api.applyNpuSr(game.appid, mode, launch, srRes ?? null, srTemporal ?? null, srSharp ?? null, srInRes ?? null, srEdgeAa ?? null);
    if (typeof r.launch_options === "string" && r.launch_options !== launch) await setLaunch(r.launch_options);
    if (r.resolution) await setOverride(r.resolution);
  });
  const toggleNpuFg = (fgOn: boolean, mult?: FgMultId, cap?: number, quality?: FgQualityId | null, lowfpsGuard?: boolean | null, targetFps?: number | null) => run(async () => {
    if (!game) return;
    const launch = await launchOptions(game.appid);
    const r = await api.applyNpuFg(game.appid, fgOn, launch, mult ?? null, cap ?? null, quality ?? null, lowfpsGuard ?? null, targetFps ?? null);
    if (typeof r.launch_options === "string" && r.launch_options !== launch) await setLaunch(r.launch_options);
  });
  const fixConflictTokens = (tokens: string[]) => run(async () => {
    if (!game || !tokens.length) return;
    const launch = await launchOptions(game.appid);
    const r = await api.fixConflict(game.appid, tokens, launch);
    if (typeof r.launch_options === "string" && r.launch_options !== launch) await setLaunch(r.launch_options);
  });
  const updateTarget = (nextExe: string | null, nextProxy: string | null) => run(async () => {
    if (!game) return;
    const launch = await launchOptions(game.appid);
    const r = await api.setTargetOverride(game.appid, nextExe, nextProxy, launch, res);
    if (typeof r.launch_options === "string" && r.launch_options !== launch) await setLaunch(r.launch_options);
    if (r.resolution) await setOverride(r.resolution);
  });

  // ---- silent one-time fixes of what an older Vela left (run in useEffect, never during render) ----
  useEffect(() => {
    if (!ready || !game || !gs || busy) return;
    if (gs.llfg_on && llfgFixed !== game.appid) {
      llfgFixed = game.appid;
      run(async () => {
        const launch = await launchOptions(game.appid);
        const r = await api.llfgOff(game.appid, launch);
        if (r.launch_options !== null && r.launch_options !== launch) setLaunchOptions(game.appid, r.launch_options);
      }, true);
    }
    if (gs.launch_fix && launchKept !== game.appid) {
      launchKept = game.appid;
      run(async () => {
        const launch = await launchOptions(game.appid);
        const r = await api.launchFix(game.appid, launch);
        if (r.launch_options !== null && r.launch_options !== launch) setLaunchOptions(game.appid, r.launch_options);
      }, true);
    }
    if (gs.window_fix && windowFixed !== game.appid) {
      windowFixed = game.appid;
      run(async () => setOverride((await api.windowFix(game.appid)).resolution), true);
    }
    if (gs.layer_on && !gs.running && layerFixed !== game.appid) {
      layerFixed = game.appid;
      pick("off", true);
    }
    if (gs.npu_extra && gs.npu_extra.fg && gs.npu_extra.fg_tokens_stale && fgTokensFixed !== game.appid) {
      fgTokensFixed = game.appid;
      const fgMult = gs.npu_extra.fg_mult ?? 2;
      const fgCap = gs.npu_extra.fg_cap ?? 0;
      const fgQual = gs.npu_extra.fg_quality ?? null;
      const fgTfps = typeof gs.npu_extra.fg_target_fps === "number" ? gs.npu_extra.fg_target_fps : null;
      run(async () => {
        const launch = await launchOptions(game.appid);
        const r = await api.applyNpuFg(game.appid, true, launch, fgMult, fgCap, fgQual, null, fgTfps);
        if (typeof r.launch_options === "string" && r.launch_options !== launch) setLaunchOptions(game.appid, r.launch_options);
      }, true);
    }
    if (gs.npu_extra && gs.npu_extra.sr !== "off" && gs.npu_extra.sr_tokens_stale && srTokensFixed !== game.appid) {
      srTokensFixed = game.appid;
      const srMode = gs.npu_extra.sr;
      const srRes = gs.npu_extra.sr_res ?? null;
      const srSharp = typeof gs.npu_extra.sr_sharp === "number" ? gs.npu_extra.sr_sharp : null;
      const wasRunning = !!gs.running;
      run(async () => {
        const launch = await launchOptions(game.appid);
        const r = await api.applyNpuSr(game.appid, srMode, launch, srRes, null, srSharp);
        if (typeof r.launch_options === "string" && r.launch_options !== launch) setLaunchOptions(game.appid, r.launch_options);
        if (r.resolution) {
          await setOverride(r.resolution);
          if (wasRunning && gs.npu_extra?.sr_res_stale) setSrResRestart(game.appid);
        }
      }, true);
    }
    if (gs.npu_extra && gs.npu_extra.sr !== "off" && gs.npu_extra.sr_res_stale && !gs.npu_extra.sr_tokens_stale && srResFixed !== game.appid) {
      srResFixed = game.appid;
      const wasRunning = !!gs.running;
      run(async () => {
        await setOverride("Default");
        if (wasRunning) setSrResRestart(game.appid);
      }, true);
    }
  }, [ready, game?.appid, gs, busy]);

  // ---- derived game state (memoized so Decky QAM opens/switches stay stutter-free) ----
  const derived = useMemo(() => {
    const s3 = ready && gs ? gs.sgsr3 : null;
    const npuSvc = s3?.npu?.service;
    const cdspMissing = !!(npuSvc?.cdsp_missing || npuSvc?.reason === "no_cdsp");
    const on = !!(s3 && s3.installed);
    const kind = ready && gs ? gs.check.kind : "none";
    const supported = !!(ready && gs && kind !== "none" && !gs.layer_on);
    const model: ModelId | "off" = on && gs ? gs.model : "off";
    const status = ready && gs ? statusOf(gs) : null;
    const nx = ready && gs ? gs.npu_extra ?? null : null;
    const blocked = !!(ready && gs && ["anticheat", "not_installed", "opengl"].includes(gs.check.reason ?? ""));
    const fsr1 = !!(ready && gs && kind === "none" && !["not_installed", "non_steam"].includes(gs.check.reason ?? ""));
    const offered = new Map((ready && gs ? gs.models : []).map((m) => [m.id, m.ok]));
    const why = new Map((ready && gs ? gs.models : []).map((m) => [m.id, m.why]));

    const kitNeedsRestart = !!(ready && gs && supported && on && gs.running && s3 && !s3.log);
    const srNeedsRestart = !!(ready && gs && gs.running && nx?.sr_needs_restart);
    const fgNeedsRestart = !!(ready && gs && gs.running && nx?.fg_needs_restart);
    const needRestart = kitNeedsRestart || srNeedsRestart || fgNeedsRestart;

    const srTel = nx?.sr_telemetry ?? null;
    const fgTel = nx?.fg_telemetry ?? null;
    const launchWarnings = (ready && gs ? gs.launch_warnings : null) ?? [];
    const allConflicts = nx?.conflicts ?? [];
    const srConflicts = allConflicts.filter((c) => c.scope === "sr" || c.scope === "both");
    const fgWarnExtra = launchWarnings.filter((w) => w.scope === "fg" || w.scope === "both");
    const fgConflicts = [
      ...allConflicts.filter((c) => c.scope === "fg" || c.scope === "both"),
      ...fgWarnExtra.filter((w) => !allConflicts.some((c) => c.id === w.id)),
    ];
    const hasConflict = allConflicts.length > 0 || launchWarnings.length > 0;
    const srModel: SrModelId = nx?.sr === "cunny_hq" ? "cunny_hq"
      : nx?.sr && nx.sr !== "off" ? "cunny" : "off";
    const srRes: SrResId = (nx?.sr_res && nx.sr_res !== ("auto" as any)) ? nx.sr_res : "game";
    const srSurfCap = !!(ready && gs?.running && nx && srModel !== "off" && !srNeedsRestart && srTel && srTel.state === "surf_cap");
    const srNpuErr = !!(ready && gs?.running && nx && srModel !== "off" && !srNeedsRestart && srTel && srTel.state === "npu_err");
    const srIdleRes = !!(ready && gs?.running && nx && srModel !== "off" && !srNeedsRestart && srTel && !srSurfCap && !srNpuErr && srTel.state === "idle_res");
    const srTelActive = !!(ready && gs?.running && nx && srModel !== "off" && !srNeedsRestart && srTel?.state === "active");
    const srWaiting = !!(ready && gs?.running && nx && srModel !== "off" && !srNeedsRestart && srConflicts.length === 0 && !srSurfCap && !srNpuErr && !srIdleRes && !srTelActive);
    const gsLim = nx?.gs_fps_limit ?? 0;
    const fgMultNow: FgMultId = nx?.fg_mult === "auto" ? "auto" : (nx?.fg_mult ?? 2) >= 4 ? 4 : (nx?.fg_mult ?? 2) >= 3 ? 3 : 2;
    const fgMultNum = fgMultNow === "auto" ? (fgTel?.mult && fgTel.mult >= 2 ? fgTel.mult : 2) : fgMultNow;
    const fgTelShown = fgTel?.state === "active" ? (fgTel.shownFps ?? 0) : 0;
    const fgTelBase = fgTel?.state === "active" ? (fgTel.baseFps ?? 0) : 0;
    // Suppress stale GAMESCOPE_FPS_LIMIT X11 atom when live telemetry proves the game is running above it (VELA-TTCPQX)
    const fgSteamCap = !!(ready && gs?.running && nx && nx.fg && gsLim > 0 && gsLim <= 60
      && !(fgTelShown > gsLim + 5) && !(fgTelBase > (gsLim / fgMultNum) + 5));
    let srPillText = t("ui.pill.srOff");
    let srPillTone: PillTone = "muted";
    if (ready && gs) {
      if (supported && model !== "off") {
        const mName = MODEL_NAME[model] ?? model;
        const npuSt = s3?.log?.npu?.state;
        const isF4 = model === "fsr4" || model === "fsr4fast" || model === "anf";
        const onNpu = !!(gs.running && s3?.log?.sgsr3 && (status?.text?.includes(t("st.onNpu")) || (isF4 && npuSt === "on" && status?.dot !== YELLOW)));
        const onGpu = !!(gs.running && s3?.log?.sgsr3 && !onNpu && (status?.text?.includes(t("st.onGpu")) || npuSt === "fallback"));
        const tag = kitNeedsRestart ? " ↻" : onNpu ? " · NPU" : onGpu ? " · GPU" : "";
        srPillText = `${mName}${tag}`;
        srPillTone = kitNeedsRestart || status?.dot === YELLOW || status?.dot === RED ? "amber" : "green";
      } else if (nx && srModel !== "off") {
        const srTitle = srModel === "cunny_hq" ? t("npu_extra.sr.cunnyHq") : srModel === "cunny" ? "CuNNy" : "QuickSRNet";
        const srShort = srModel === "cunny_hq" ? "CuNNy HQ" : srModel === "cunny" ? "CuNNy" : "QSR";
        const activeGraphShort = (srTel?.graph?.startsWith("cunny_8x32_") || srTel?.graph?.startsWith("cunny8x32_")) ? "CuNNy HQ"
          : (srTel?.graph?.startsWith("cunny_") || srTel?.graph?.startsWith("cunny4x32_")) ? "CuNNy"
          : srTel?.graph?.startsWith("qsr_") ? "QSR"
          : srTel?.graph?.startsWith("sesr_") ? "SESR" : srShort;
        if (srNeedsRestart) {
          srPillText = `${srTitle} ↻`;
          srPillTone = "amber";
        } else if (srConflicts.length > 0) {
          srPillText = `${srShort} · ${t("ui.pill.conflict")}`;
          srPillTone = "amber";
        } else if (srSurfCap) {
          srPillText = `${srShort} · ${t("ui.pill.surfCap")}`;
          srPillTone = "amber";
        } else if (srNpuErr) {
          srPillText = `${srShort} · ${t("ui.pill.npuErr")}`;
          srPillTone = "amber";
        } else if (srIdleRes && srTel) {
          srPillText = `${srShort} · ${t("ui.pill.srIdle", { h: srTel.inH })}`;
          srPillTone = "amber";
        } else if (srTelActive && srTel) {
          srPillText = `${activeGraphShort} · ${srTel.inH}→${srTel.outH}p`;
          srPillTone = "green";
        } else if (srWaiting) {
          srPillText = `${srShort} · ${t("ui.pill.srWait")}`;
          srPillTone = "amber";
        } else {
          srPillText = srRes === "game" ? srTitle : `${srShort} · ${srRes}`;
          srPillTone = "green";
        }
      } else if (srNeedsRestart) {
        srPillText = t("ui.pill.srOffRestart");
        srPillTone = "amber";
      }
    }

    const m = gs?.advisor_metrics ?? gs?.advisor?.metrics ?? null;
    let miniTelemetry: string | null = null;
    let miniHasFgFps = false;
    if (ready && gs?.running) {
      const segs: string[] = [];
      if (fgTel?.state === "active" && fgTel.baseFps > 0 && fgTel.shownFps > 0) {
        segs.push(`${Math.round(fgTel.baseFps)} → ${Math.round(fgTel.shownFps)} FPS`);
        miniHasFgFps = true;
      } else if (m && typeof m.base_fps === "number" && m.base_fps > 0) {
        segs.push(`${Math.round(m.base_fps)} FPS`);
      } else if (m && typeof m.s3_fps === "number" && m.s3_fps > 0) {
        segs.push(`${Math.round(m.s3_fps)} FPS`);
      }
      const nMs = (m && typeof m.npu_ms === "number" && m.npu_ms > 0)
        ? m.npu_ms
        : (fgTel?.state === "active" && fgTel.npuMs > 0)
          ? fgTel.npuMs
          : (srTel?.state === "active" && srTel.npuMs > 0)
            ? srTel.npuMs
            : (typeof s3?.npu?.layer?.htp_ms === "number" && s3.npu.layer.htp_ms > 0)
              ? s3.npu.layer.htp_ms
              : 0;
      if (nMs > 0) segs.push(`NPU ${nMs.toFixed(1)} ms`);
      if (m && typeof m.gpu_busy === "number" && m.gpu_busy > 0) segs.push(`GPU ${Math.round(m.gpu_busy)}%`);
      if (segs.length) miniTelemetry = segs.slice(0, 3).join(" · ");
    }

    const fgLowFps = !!(ready && gs?.running && nx && nx.fg && !fgNeedsRestart && fgTel?.state === "low_fps");
    let fgPillText = t("ui.pill.fgOff");
    let fgPillTone: PillTone = "muted";
    if (ready && gs && nx) {
      if (nx.fg) {
        const multLabel = fgMultNow === "auto"
          ? (gs.running && fgTel?.state === "active" && fgTel.mult >= 2 ? `${t("pic.auto")} (${fgTel.mult}×)` : t("pic.auto"))
          : `${fgMultNow}×`;
        if (fgNeedsRestart) {
          fgPillText = `FG ${multLabel} ↻`;
          fgPillTone = "amber";
        } else if (fgConflicts.length > 0) {
          fgPillText = `FG · ${t("ui.pill.conflict")}`;
          fgPillTone = "amber";
        } else if (fgLowFps && fgTel) {
          fgPillText = t("ui.pill.fgPaused", { fps: Math.round(fgTel.baseFps) });
          fgPillTone = "amber";
        } else if (gs.running && fgTel?.state === "active" && fgTel.shownFps > 0) {
          fgPillText = miniHasFgFps ? `FG ${multLabel}` : `FG ${multLabel} · ${Math.round(fgTel.shownFps)} FPS`;
          fgPillTone = "blue";
        } else {
          fgPillText = `FG ${multLabel}`;
          fgPillTone = "blue";
        }
      } else if (fgNeedsRestart) {
        fgPillText = t("ui.pill.fgOffRestart");
        fgPillTone = "amber";
      }
    }

    const srTabOn = !!(ready && gs && (supported ? model !== "off" : (nx && nx.sr !== "off") || srNeedsRestart));
    const fgTabOn = !!(ready && gs && nx && (nx.fg || fgNeedsRestart));

    let headerDot = DOT_MUTED;
    let headerStatus = t("ui.status.ready");
    if (ready && gs) {
      const anyActive = (supported && model !== "off") || !!(nx && (nx.sr !== "off" || nx.fg));
      if (needRestart) {
        headerDot = DOT_AMBER;
        headerStatus = t("ui.status.restart");
      } else if (status?.dot === RED) {
        headerDot = DOT_RED;
        headerStatus = t("ui.status.checkFiles");
      } else if (hasConflict) {
        headerDot = DOT_AMBER;
        headerStatus = t("ui.status.conflict");
      } else if (fgLowFps) {
        headerDot = DOT_AMBER;
        headerStatus = t("ui.status.paused");
      } else if ((supported && on && status?.dot === YELLOW) || srSurfCap || srNpuErr) {
        headerDot = DOT_AMBER;
        headerStatus = t("ui.status.attention");
      } else if (srIdleRes) {
        headerDot = DOT_AMBER;
        headerStatus = (nx?.fg && fgTel?.state === "active") ? t("ui.status.attention") : t("ui.status.paused");
      } else if (srWaiting && !(nx?.fg && fgTel?.state === "active")) {
        headerDot = DOT_AMBER;
        headerStatus = t("ui.status.waiting");
      } else if (gs.running) {
        headerDot = anyActive ? DOT_GREEN : DOT_MUTED;
        headerStatus = anyActive ? t("ui.status.active") : t("ui.status.running");
      } else {
        headerDot = anyActive ? DOT_GREEN : DOT_MUTED;
        headerStatus = t("ui.status.ready");
      }
    }

    return {
      s3, cdspMissing, on, supported, model, status, nx, blocked, fsr1, offered, why,
      kitNeedsRestart, srNeedsRestart, fgNeedsRestart, needRestart, hasConflict,
      srTel, fgTel, launchWarnings, srConflicts, fgConflicts, srModel, srRes,
      srSurfCap, srNpuErr, srIdleRes, srWaiting, fgSteamCap, fgLowFps, miniTelemetry,
      srPillText, srPillTone, fgPillText, fgPillTone, srTabOn, fgTabOn, headerDot, headerStatus,
    };
  }, [ready, gs, lang]);

  const {
    s3, cdspMissing, on, supported, model, status, nx, blocked, fsr1, offered, why,
    kitNeedsRestart, srNeedsRestart, fgNeedsRestart, needRestart, hasConflict,
    srTel, fgTel, launchWarnings, srConflicts, fgConflicts, srModel, srRes,
    srSurfCap, srNpuErr, srIdleRes, srWaiting, fgSteamCap, fgLowFps, miniTelemetry,
    srPillText, srPillTone, fgPillText, fgPillTone, srTabOn, fgTabOn, headerDot, headerStatus,
  } = derived;
  const sysBadge = !!(up.st?.available && !up.st?.managed_by_store)
    || !!(ready && gs?.report?.pending)
    || !!(ready && gs?.npu_has_update)
    || !!osWarn;

  const advisorActionLabel = (act: AdvisorAction): string => {
    if (act.type === "fg_quality" && act.value === "fast") return t("adv.act.fg_fast");
    if (act.type === "model" && act.value === "fsr4fast") return t("adv.act.fsr4fast");
    if (act.type === "sr_model" && act.value === "cunny") return t("adv.act.cunny");
    if (act.type === "fastgrid") {
      if (act.value === 648) return t("adv.act.grid_648");
      if (act.value === 720) return t("adv.act.grid_720");
      return t("adv.act.grid_auto");
    }
    if (act.type === "fg_enable") return t("adv.act.fg_on");
    return t("adv.act.fg_fast");
  };

  const applyAdvisorAction = (adv: AdvisorHint) => {
    const act = adv.action;
    if (!act || !game) return;
    if (act.type === "fg_quality") {
      toggleNpuFg(true, nx?.fg_mult ?? 2, nx?.fg_cap ?? 0, act.value as FgQualityId);
    } else if (act.type === "model") {
      pick(act.value as ModelId);
    } else if (act.type === "sr_model") {
      pickNpuSr(act.value as SrModelId, srRes);
    } else if (act.type === "fastgrid") {
      pickFastGrid(Number(act.value) || 0);
    } else if (act.type === "fg_enable") {
      toggleNpuFg(true);
    }
  };

  const renderConflicts = (list: NpuConflict[]): ReactNode => {
    if (!list.length) return null;
    return (
      <Focusable style={{ display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
        {list.map((c) => (
          <Focusable key={c.id} style={{ display: "flex", flexDirection: "column", gap: 5 }} flow-children="column">
            <div style={AMBER_PILL}>
              <div style={{ fontWeight: 700, marginBottom: 2 }}>{t("ui.conflict.title", { title: c.title })}</div>
              <div>{tOr(`warn.${c.id}`, c.detail)}</div>
              {gs?.running && c.tokens.length > 0 && (
                <div style={{ marginTop: 3, opacity: 0.9 }}>{t("ui.conflict.restart")}</div>
              )}
            </div>
            {c.tokens.length > 0 && (
              <VelaBtn busy={busy} onClick={() => fixConflictTokens(c.tokens)}>
                {t("ui.conflict.remove", { title: c.title })}
              </VelaBtn>
            )}
          </Focusable>
        ))}
      </Focusable>
    );
  };

  // ---- Tab 1: Upscale ----
  const renderUpscaleTab = (): ReactNode => {
    if (!game) {
      return <div style={{ ...CARD, textAlign: "center", fontSize: 12, color: "#94a3b8", padding: "14px 12px" }}>{t("ui.upscale.noGame")}</div>;
    }
    if (!ready || !gs) {
      return <div style={{ ...CARD, fontSize: 12, color: "#94a3b8" }}>{err ?? t("t.loading")}</div>;
    }
    const renderUniversalSr = (compact: boolean): ReactNode => {
      if (!nx) return null;
      const availModels: SrModelInfo[] = nx.sr_models && nx.sr_models.length > 0
        ? nx.sr_models.filter((m): m is SrModelInfo => m.id === "cunny" || m.id === "cunny_hq")
        : [
            { id: "cunny" as const, name: "CuNNy", tag: t("npu_extra.sr.cunnyTag"), ready: !!nx.sr_cunny_ready },
            ...(nx.sr_cunny_hq_ready ? [{ id: "cunny_hq" as const, name: t("npu_extra.sr.cunnyHq"), tag: t("npu_extra.sr.cunnyHqTag"), ready: true }] : []),
          ];
      const modelTiles: { id: SrModelId; name: string; tag: string; ok: boolean }[] = [
        { id: "off", name: t("off_title"), tag: modelTag("off"), ok: true },
        ...availModels.map((m) => ({
          id: m.id as SrModelId,
          name: m.id === "cunny_hq" ? t("npu_extra.sr.cunnyHq") : m.name,
          tag: m.id === "cunny" ? t("npu_extra.sr.cunnyTag") : m.id === "cunny_hq" ? t("npu_extra.sr.cunnyHqTag") : m.tag,
          ok: m.ready,
        })),
      ];
      const curSharp = typeof nx.sr_sharp === "number" ? nx.sr_sharp : 0;
      const curEdgeAa = typeof nx.sr_edge_aa === "number" ? nx.sr_edge_aa : 2;
      const sharpLevels: readonly number[] = [0, 1, 2, 3];
      const edgeAaLevels: readonly number[] = [0, 1, 2];
      const curInRes: SrInResId = nx.sr_in_res ?? "auto";
      const dispW = srTel?.outW || srTel?.inW || (typeof window !== "undefined" ? window.screen?.width : 0) || 1920;
      const dispH = srTel?.outH || srTel?.inH || (typeof window !== "undefined" ? window.screen?.height : 0) || 1080;
      const is1440 = dispH >= 1350;
      const is16x10 = dispW > 0 && dispH > 0 && (dispW / dispH) < 1.70;
      const quickInResOpts: readonly { id: SrInResId; label: string }[] = is1440
        ? [
            { id: "720p", label: "720p (2×)" },
            ...(is16x10 ? [{ id: "800p" as const, label: "800p (2×)" }] : []),
            { id: "960p", label: "960p (1.5×)" },
          ]
        : is16x10
          ? [{ id: "600p", label: "600p (2×)" }, { id: "800p", label: "800p (1.5×)" }]
          : [{ id: "540p", label: "540p (2×)" }, { id: "720p", label: "720p (1.5×)" }];
      const inResOpts: readonly { id: SrInResId; label: string }[] = [
        { id: "auto", label: t("pic.auto") },
        ...quickInResOpts,
        ...(curInRes !== "auto" && !quickInResOpts.some((o) => o.id === curInRes)
          ? [{ id: curInRes, label: curInRes }]
          : []),
      ];
      return (
        <Focusable style={{ display: "flex", flexDirection: "column", gap: compact ? 6 : 7 }} flow-children="column">
          {compact && (
            <div style={{ ...SECTION_LABEL, paddingTop: 6, borderTop: "1px solid rgba(255,255,255,0.08)" }}>
              {t("npu_extra.sr.fallbackHead")}
            </div>
          )}
          {chunkPairs(modelTiles).map((pair, idx) => (
            <Focusable key={idx} style={{ display: "flex", gap: 6 }} flow-children="row">
              {pair.map((m) => {
                const lit = srModel === m.id;
                return (
                  <VelaBtn key={m.id} variant="tile" active={lit} disabled={!m.ok} busy={busy}
                    preferredFocus={!compact && lit}
                    onClick={() => !lit && pickNpuSr(m.id, "game")}
                    style={{ padding: compact ? "7px 9px" : "9px 10px" }}>
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                      <span style={{ fontSize: compact ? 12 : 12.5, fontWeight: 700, color: "#fff", ...ELLIPSIS }}>{m.name}</span>
                      {lit && <span style={{ fontSize: 11, fontWeight: 700, color: "#7dd3fc", flexShrink: 0 }}>✓</span>}
                    </div>
                    <div style={{ fontSize: 10.5, color: lit ? "#e0f2fe" : "#94a3b8", marginTop: 2, ...ELLIPSIS }}>{m.tag}</div>
                  </VelaBtn>
                );
              })}
            </Focusable>
          ))}
          {srModel !== "off" && (
            <VelaToggleRow
              label={t("npu_extra.sr.temporal")}
              description={t("npu_extra.sr.temporalDesc")}
              checked={!!nx.sr_temporal}
              busy={busy}
              onChange={(v: boolean) => pickNpuSr(srModel, srRes, v)}
            />
          )}
          {srModel !== "off" && (
            <Focusable style={{ display: "flex", flexDirection: "column", gap: 4 }} flow-children="column">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "1px 2px 0" }}>
                <span style={SECTION_LABEL}>{t("npu_extra.sr.sharp")}</span>
                <span style={{ fontSize: 10.5, color: "#94a3b8" }}>{t("npu_extra.sr.sharpLive")}</span>
              </div>
              <Focusable style={{ display: "flex", gap: 4 }} flow-children="row">
                {sharpLevels.map((lvl) => {
                  const lit = curSharp === lvl;
                  return (
                    <VelaBtn key={lvl} variant="tile" active={lit} busy={busy}
                      onClick={() => !lit && pickNpuSr(srModel, srRes, !!nx.sr_temporal, lvl, nx.sr_in_res ?? "auto", curEdgeAa)}
                      style={{ padding: "6px 2px", textAlign: "center", fontSize: 11, fontWeight: lit ? 700 : 600 }}>
                      {t(`npu_extra.sr.sharp.${lvl}` as Key)}
                    </VelaBtn>
                  );
                })}
              </Focusable>
            </Focusable>
          )}
          {srModel !== "off" && !nx.sr_temporal && (
            <Focusable style={{ display: "flex", flexDirection: "column", gap: 4 }} flow-children="column">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "1px 2px 0" }}>
                <span style={SECTION_LABEL}>{t("npu_extra.sr.edgeAa")}</span>
                <span style={{ fontSize: 10.5, color: "#94a3b8" }}>{t("npu_extra.sr.sharpLive")}</span>
              </div>
              <Focusable style={{ display: "flex", gap: 4 }} flow-children="row">
                {edgeAaLevels.map((lvl) => {
                  const lit = curEdgeAa === lvl;
                  return (
                    <VelaBtn key={lvl} variant="tile" active={lit} busy={busy}
                      onClick={() => !lit && pickNpuSr(srModel, srRes, !!nx.sr_temporal, curSharp, nx.sr_in_res ?? "auto", lvl)}
                      style={{ padding: "6px 2px", textAlign: "center", fontSize: 11, fontWeight: lit ? 700 : 600 }}>
                      {t(`npu_extra.sr.edgeAa.${lvl}` as Key)}
                    </VelaBtn>
                  );
                })}
              </Focusable>
            </Focusable>
          )}
          {srModel !== "off" && (
            <Focusable style={{ display: "flex", flexDirection: "column", gap: 4 }} flow-children="column">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "1px 2px 0" }}>
                <span style={SECTION_LABEL}>{t("npu_extra.sr.inRes")}</span>
                <span style={{ fontSize: 10.5, color: "#94a3b8" }}>{t("npu_extra.sr.sharpLive")}</span>
              </div>
              <Focusable style={{ display: "flex", gap: 4 }} flow-children="row">
                {inResOpts.map((opt) => {
                  const lit = curInRes === opt.id;
                  return (
                    <VelaBtn key={opt.id} variant="tile" active={lit} busy={busy}
                      onClick={() => !lit && pickNpuSr(srModel, srRes, !!nx.sr_temporal, curSharp, opt.id, curEdgeAa)}
                      style={{ padding: "6px 2px", textAlign: "center", fontSize: 11, fontWeight: lit ? 700 : 600 }}>
                      {opt.label}
                    </VelaBtn>
                  );
                })}
              </Focusable>
            </Focusable>
          )}
          {busy ? (
            <div style={HINT_LINE}>{t("t.busy")}</div>
          ) : srNeedsRestart ? (
            <div style={AMBER_PILL}>↻ {srModel !== "off" ? t("npu_extra.sr.restartOn") : t("npu_extra.sr.restartOff")}</div>
          ) : srResRestart === game.appid && gs.running ? (
            <div style={AMBER_PILL}>↻ {t("npu_extra.sr.resReset")}</div>
          ) : !nx.sr_ready && srModel === "off" ? (
            <div style={AMBER_PILL}>
              {cdspMissing
                ? t("sys.npuNoCdspNote")
                : nx.sr_installed
                  ? t("npu_extra.sr.svcDown")
                  : t("npu_extra.sr.needPkg")}
            </div>
          ) : srSurfCap && srTel ? (
            <Focusable style={{ display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
              <div style={AMBER_PILL}>
                {t("npu_extra.sr.surfCap", { inW: srTel.inW, inH: srTel.inH, outW: srTel.outW, outH: srTel.outH })}
              </div>
              <VelaBtn busy={busy} onClick={() => run(async () => { await setOverride("Default"); })}>
                {t("npu_extra.sr.resetRes")}
              </VelaBtn>
            </Focusable>
          ) : srNpuErr ? (
            <div style={AMBER_PILL}>
              {t("npu_extra.sr.npuErr")}
            </div>
          ) : srIdleRes && srTel ? (
            <Focusable style={{ display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
              <div style={AMBER_PILL}>
                {t("npu_extra.sr.idleRes", { inW: srTel.inW, inH: srTel.inH })}
              </div>
              <Focusable style={{ display: "flex", gap: 5 }} flow-children="row">
                {quickInResOpts.map((q) => (
                  <VelaBtn key={q.id} variant="tile" busy={busy}
                    onClick={() => pickNpuSr(srModel, srRes, !!nx.sr_temporal, curSharp, q.id, curEdgeAa)}
                    style={{ padding: "6px 4px", textAlign: "center", fontSize: 11, fontWeight: 600 }}>
                    {q.label}
                  </VelaBtn>
                ))}
              </Focusable>
            </Focusable>
          ) : gs.running && srModel !== "off" && srTel?.state === "active" ? (
            <div style={{ ...HINT_LINE, color: "#6ee7b7", fontWeight: 500 }}>
              ● {t("npu_extra.sr.active")} · {(srTel.graph?.startsWith("cunny_8x32_") || srTel.graph?.startsWith("cunny8x32_")) ? t("npu_extra.sr.cunnyHq") : (srTel.graph?.startsWith("cunny_") || srTel.graph?.startsWith("cunny4x32_")) ? "CuNNy" : srTel.graph?.startsWith("qsr_") ? "QuickSRNet" : srModel === "cunny_hq" ? t("npu_extra.sr.cunnyHq") : srModel === "cunny" ? "CuNNy" : "QuickSRNet"} · {srTel.inW}×{srTel.inH} → {srTel.outW}×{srTel.outH} · {srTel.npuMs.toFixed(1)} ms
            </div>
          ) : srModel !== "off" ? (
            <div style={HINT_LINE}>
              {t("npu_extra.sr.hint")}
            </div>
          ) : null}
          {renderConflicts(srConflicts)}
        </Focusable>
      );
    };

    const renderTargetOverride = (): ReactNode => {
      const tg = s3?.target;
      if (!tg || blocked) return null;
      const cands = tg.candidates ?? [];
      const hasDllChoices = !tg.static_fsr2 && (tg.proxy_options?.length ?? 0) > 1;
      if (!cands.length && !hasDllChoices) return null;
      const custom = !!(tg.exe_override || tg.proxy_override);
      const exeShort = tg.exe ? (tg.exe.split("/").pop() ?? tg.exe) : t("target.none");
      const summary = tg.static_fsr2 ? exeShort : `${exeShort} · ${tg.proxy_dll}`;
      const autoCand = cands.find((c) => c.auto);
      const dllChoices: { id: string | null; label: string }[] = [
        { id: null, label: `${t("pic.auto")} (dxgi.dll)` },
        ...(tg.proxy_options ?? []).filter((d) => d !== "dxgi.dll").map((d) => ({ id: d, label: d })),
      ];
      const fmtSize = (sz: number) => sz >= 1024 * 1024 ? `${Math.round(sz / (1024 * 1024))} MB` : `${Math.max(1, Math.round(sz / 1024))} KB`;
      const locked = !!gs.running;
      return (
        <Focusable style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 2, paddingTop: 6, borderTop: "1px solid rgba(255,255,255,0.08)" }} flow-children="column">
          <VelaBtn
            variant="action"
            active={custom}
            onClick={() => setTargetOpen((o) => !o)}
            style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, padding: "6px 9px", fontSize: 11.5 }}
          >
            <span style={{ fontWeight: 600, flexShrink: 0 }}>{custom ? t("target.manual") : t("target.auto")}</span>
            <span style={{ fontSize: 10.5, color: custom ? "#e0f2fe" : "#94a3b8", ...ELLIPSIS }}>
              {summary} {targetOpen ? "▾" : "▸"}
            </span>
          </VelaBtn>
          {targetOpen && (
            <Focusable
              onCancelButton={() => setTargetOpen(false)}
              style={{ ...CARD, display: "flex", flexDirection: "column", gap: 7 }}
              flow-children="column"
            >
              {locked && (
                <div style={AMBER_PILL}>{t("target.closeFirst")}</div>
              )}
              {cands.length > 0 && (
                <Focusable style={{ display: "flex", flexDirection: "column", gap: 4 }} flow-children="column">
                  <div style={SECTION_LABEL}>{t("target.exe")}</div>
                  <VelaBtn
                    variant="tile"
                    active={!tg.exe_override}
                    disabled={locked}
                    busy={busy}
                    onClick={() => tg.exe_override && updateTarget(null, tg.proxy_override)}
                    style={{ padding: "6px 9px" }}
                  >
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                      <span style={{ fontSize: 11.5, fontWeight: 700, color: "#fff" }}>{t("pic.auto")}</span>
                      {!tg.exe_override && <span style={{ fontSize: 11, fontWeight: 700, color: "#7dd3fc" }}>✓</span>}
                    </div>
                    <div style={{ fontSize: 10, color: !tg.exe_override ? "#e0f2fe" : "#94a3b8", marginTop: 1, ...ELLIPSIS }}>
                      {autoCand ? autoCand.rel : t("target.autoDetect")}
                    </div>
                  </VelaBtn>
                  {cands.map((c) => {
                    const lit = tg.exe_override === c.rel;
                    const dir = c.rel.includes("/") ? c.rel.slice(0, c.rel.lastIndexOf("/")) : t("target.gameRoot");
                    return (
                      <VelaBtn
                        key={c.rel}
                        variant="tile"
                        active={lit}
                        disabled={locked}
                        busy={busy}
                        onClick={() => !lit && updateTarget(c.rel, tg.proxy_override)}
                        style={{ padding: "6px 9px" }}
                      >
                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                          <span style={{ fontSize: 11.5, fontWeight: 700, color: "#fff", ...ELLIPSIS }}>{c.name}</span>
                          {lit && <span style={{ fontSize: 11, fontWeight: 700, color: "#7dd3fc", flexShrink: 0 }}>✓</span>}
                        </div>
                        <div style={{ fontSize: 10, color: lit ? "#e0f2fe" : "#94a3b8", marginTop: 1, ...ELLIPSIS }}>
                          {dir} · {fmtSize(c.size)}{c.auto ? ` · ${t("pic.auto")}` : ""}
                        </div>
                      </VelaBtn>
                    );
                  })}
                </Focusable>
              )}
              {hasDllChoices && (
                <Focusable style={{ display: "flex", flexDirection: "column", gap: 4 }} flow-children="column">
                  <div style={SECTION_LABEL}>{t("target.proxyDll")}</div>
                  {chunkPairs(dllChoices).map((pair, idx) => (
                    <Focusable key={idx} style={{ display: "flex", gap: 5 }} flow-children="row">
                      {pair.map((d) => {
                        const lit = tg.proxy_override === d.id;
                        return (
                          <VelaBtn
                            key={d.id ?? "auto"}
                            variant="tile"
                            active={lit}
                            disabled={locked}
                            busy={busy}
                            onClick={() => !lit && updateTarget(tg.exe_override, d.id)}
                            style={{ padding: "6px 8px" }}
                          >
                            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                              <span style={{ fontSize: 11, fontWeight: 700, color: "#fff", ...ELLIPSIS }}>{d.label}</span>
                              {lit && <span style={{ fontSize: 10.5, fontWeight: 700, color: "#7dd3fc", flexShrink: 0 }}>✓</span>}
                            </div>
                          </VelaBtn>
                        );
                      })}
                    </Focusable>
                  ))}
                </Focusable>
              )}
            </Focusable>
          )}
        </Focusable>
      );
    };

    if (supported) {
      const offAct = model === "off";
      const offeredModels = MODEL_IDS.filter((m) => offered.has(m));
      let foot: ReactNode = null;
      if (busy) {
        foot = <div style={HINT_LINE}>{t("t.busy")}</div>;
      } else if (kitNeedsRestart) {
        foot = <div style={AMBER_PILL}>↻ {t("ui.restartApply")}</div>;
      } else if (on && gs.handoff) {
        foot = <div style={AMBER_PILL}>↻ {t("learned.launcherOpen")}</div>;
      } else if (on && gs.hint) {
        const isNpuSvcHint = ["npu_failed", "npu_service", "npu_unknown", "npu_install"].includes(gs.hint.id);
        foot = <div style={AMBER_PILL}>→ {cdspMissing && isNpuSvcHint ? t("hint.npu_no_cdsp") : hintText(gs.hint)}</div>;
      } else if (gs.learned && !gs.learned.confirmed && !on) {
        foot = <div style={AMBER_PILL}>{t("learned.folder", { folder: gs.learned.folder })}</div>;
      } else if (on && status && (status.dot === YELLOW || status.dot === RED)) {
        const extra = status.why ? ` · ${status.why}` : (status.sub && (s3?.intact === false || s3?.log?.fsr4_fallback) ? ` · ${status.sub}` : "");
        foot = <div style={AMBER_PILL}>{status.text}{extra}</div>;
      } else if (on && gs.running && s3?.log?.sgsr3 && status) {
        const htpMs = s3.npu?.layer?.htp_ms;
        const onNpu = status.text.includes(t("st.onNpu"));
        const parts = [status.text];
        if (status.sub) parts.push(status.sub);
        if (onNpu && typeof htpMs === "number" && htpMs > 0) parts.push(`${htpMs.toFixed(1)} ms`);
        if (onNpu && s3.log?.npu?.mode === "async") parts.push(t("fsr4.lowLat"));
        foot = <div style={{ ...HINT_LINE, color: "#6ee7b7", fontWeight: 500 }}>● {parts.join(" · ")}</div>;
      } else if (on && gs.vk_dlss) {
        foot = <div style={HINT_LINE}>{t("ui.pickDlss")}</div>;
      } else if (gs.check.dx11_only && gs.dx12_choice) {
        foot = <div style={HINT_LINE}>{t("ui.pickDx12")}</div>;
      } else if (on) {
        foot = <div style={HINT_LINE}>{menuHint(gs.scan?.inputs, s3?.menu_hint ?? "")}</div>;
      }
      return (
        <Focusable style={{ display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
          <VelaBtn variant="tile" active={offAct} busy={busy} preferredFocus={offAct}
            onClick={() => !offAct && pick("off")}
            style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "8px 11px" }}>
            <span style={{ fontSize: 13, fontWeight: 700, color: "#fff" }}>{t("off_title")}</span>
            <span style={{ fontSize: 11, fontWeight: offAct ? 600 : 400, color: offAct ? "#e0f2fe" : "#94a3b8" }}>
              {offAct ? `✓ ${modelTag("off")}` : modelTag("off")}
            </span>
          </VelaBtn>
          {chunkPairs(offeredModels).map((pair, idx) => (
            <Focusable key={idx} style={{ display: "flex", gap: 6 }} flow-children="row">
              {pair.map((m) => {
                const lit = model === m;
                const ok = !!offered.get(m);
                const sub = ok ? modelTag(m) : why.get(m) === "chip_no_fsr4" ? t("ui.needs8g2") : t("not_in_build");
                return (
                  <VelaBtn key={m} variant="tile" active={lit} disabled={!ok} busy={busy} preferredFocus={lit}
                    onClick={() => !lit && pick(m)}>
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                      <span style={{ fontSize: 12.5, fontWeight: 700, color: "#fff", ...ELLIPSIS }}>
                        {MODEL_NAME[m]}
                      </span>
                      {lit && <span style={{ fontSize: 11, fontWeight: 700, color: "#7dd3fc", flexShrink: 0 }}>✓</span>}
                    </div>
                    <div style={{ fontSize: 10.5, color: lit ? "#e0f2fe" : "#94a3b8", marginTop: 2, ...ELLIPSIS }}>{sub}</div>
                  </VelaBtn>
                );
              })}
            </Focusable>
          ))}
          {(model === "fsr4" || model === "fsr4fast") && !!s3?.live?.npu && (
            <VelaToggleRow
              label={t("fsr4.lowLat")}
              description={t("fsr4.lowLatDesc")}
              checked={s3?.live?.npuexact === 0}
              busy={busy}
              onChange={(lowLat: boolean) => setNpuExactLive(!lowLat)}
            />
          )}
          {model === "fsr4fast" && (() => {
            const outMatch = s3?.log?.output?.match(/x(\d+)$/);
            const outH = outMatch ? Number(outMatch[1]) : 1080;
            if (outH > 1080) return null;
            const curGrid = s3?.live?.fastgrid ?? 0;
            const gridOpts: { id: number; label: string; note: string }[] = outH <= 800
              ? [
                  { id: 0, label: t("fastgrid.auto"), note: t("fastgrid.autoNote") },
                  { id: 540, label: t("fastgrid.540"), note: t("fastgrid.540Note") },
                ]
              : [
                  { id: 0, label: t("fastgrid.auto"), note: t("fastgrid.autoNote") },
                  { id: 810, label: t("fastgrid.810"), note: t("fastgrid.810Note") },
                  { id: 720, label: t("fastgrid.720"), note: t("fastgrid.720Note") },
                  { id: 648, label: t("fastgrid.648"), note: t("fastgrid.648Note") },
                ];
            if (curGrid === 540 && !gridOpts.some((g) => g.id === 540)) {
              gridOpts.push({ id: 540, label: t("fastgrid.540"), note: t("fastgrid.540Note") });
            }
            return (
              <Focusable style={{ display: "flex", flexDirection: "column", gap: 5, paddingTop: 4 }} flow-children="column">
                <div style={SECTION_LABEL}>{t("fastgrid.label")}</div>
                {chunkPairs(gridOpts).map((pair, idx) => (
                  <Focusable key={idx} style={{ display: "flex", gap: 6 }} flow-children="row">
                    {pair.map((g) => {
                      const lit = curGrid === g.id;
                      return (
                        <VelaBtn key={g.id} variant="tile" active={lit} busy={busy}
                          onClick={() => !lit && pickFastGrid(g.id)}
                          style={{ padding: "6px 9px" }}>
                          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                            <span style={{ fontSize: 11.5, fontWeight: 700, color: "#fff", ...ELLIPSIS }}>{g.label}</span>
                            {lit && <span style={{ fontSize: 10.5, fontWeight: 700, color: "#7dd3fc", flexShrink: 0 }}>✓</span>}
                          </div>
                          <div style={{ fontSize: 10, color: lit ? "#e0f2fe" : "#94a3b8", marginTop: 1, ...ELLIPSIS }}>{g.note}</div>
                        </VelaBtn>
                      );
                    })}
                  </Focusable>
                ))}
              </Focusable>
            );
          })()}
          {foot}
          {renderConflicts(launchWarnings)}
          {model === "off" && nx && !blocked && (nx.sr_layer || nx.sr !== "off") && renderUniversalSr(true)}
          {model !== "off" && nx && nx.sr !== "off" && (
            <VelaBtn busy={busy} onClick={() => pickNpuSr("off")}>
              {t("ui.disableUniversal")}
            </VelaBtn>
          )}
          {renderTargetOverride()}
        </Focusable>
      );
    }

    if (gs.layer_on) {
      return <div style={AMBER_PILL}>{status?.text}{status?.sub ? ` — ${status.sub}` : ""}</div>;
    }

    const noBuiltinInputs = !blocked && gs.check.reason !== "non_steam" && (gs.check.reason === "no_inputs" || (gs.scan?.inputs?.length ?? 0) === 0);
    const bestUniversalModel: SrModelId = "cunny";
    const bestUniversalLabel = "CuNNy";

    if (!nx || blocked || (!nx.sr_layer && nx.sr === "off")) {
      return (
        <Focusable style={{ display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
          <div style={{ ...CARD, display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ fontSize: 12.5, fontWeight: 600, color: "#fff" }}>
              {noBuiltinInputs ? t("ui.noBuiltinTitle") : (status?.text ?? t("not_supported"))}
            </div>
            <div style={SMALL}>
              {noBuiltinInputs ? t("ui.noBuiltinDesc") : status?.sub}
            </div>
            {noBuiltinInputs && !blocked && (
              <VelaBtn variant="primary" onClick={() => setTab("system")}>
                {t("ui.openNpuSetup")}
              </VelaBtn>
            )}
            {fsr1 && !nx?.sr_ready && !nx?.fg_ready && (
              <div style={SMALL}>{t("ui.steamFsr1Short")}</div>
            )}
          </div>
          {renderConflicts(launchWarnings)}
          {renderTargetOverride()}
        </Focusable>
      );
    }

    // Any-Game Universal NPU Upscaler: show a friendly 1-click CTA when the game has no built-in upscaler DLLs (VELA-7DYZXK)
    return (
      <Focusable style={{ display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
        {noBuiltinInputs && srModel === "off" && (
          <Focusable style={{ ...CARD, display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
            <div style={{ fontSize: 12.5, fontWeight: 700, color: "#fff" }}>{t("ui.noBuiltinTitle")}</div>
            <div style={SMALL}>{t("ui.noBuiltinDesc")}</div>
            {nx.sr_ready ? (
              <VelaBtn
                variant="primary"
                busy={busy}
                preferredFocus={true}
                onClick={() => pickNpuSr(bestUniversalModel, "game")}
              >
                {t("ui.enableUniversalCta", { model: bestUniversalLabel })}
              </VelaBtn>
            ) : (
              <VelaBtn variant="primary" onClick={() => setTab("system")}>
                {t("ui.openNpuSetup")}
              </VelaBtn>
            )}
          </Focusable>
        )}
        {renderUniversalSr(false)}
        {renderConflicts(launchWarnings)}
        {renderTargetOverride()}
      </Focusable>
    );
  };

  // ---- Tab 2: FrameGen ----
  const renderFgTab = (): ReactNode => {
    if (!game) {
      return <div style={{ ...CARD, textAlign: "center", fontSize: 12, color: "#94a3b8", padding: "14px 12px" }}>{t("ui.fg.noGame")}</div>;
    }
    if (!ready || !gs) {
      return <div style={{ ...CARD, fontSize: 12, color: "#94a3b8" }}>{err ?? t("t.loading")}</div>;
    }
    if (!nx || blocked || (!nx.fg_layer && !nx.fg)) {
      return (
        <div style={{ ...CARD, display: "flex", flexDirection: "column", gap: 4 }}>
          <div style={{ fontSize: 12.5, fontWeight: 600, color: "#fff" }}>{status?.text ?? t("not_supported")}</div>
          {status?.sub && <div style={SMALL}>{status.sub}</div>}
        </div>
      );
    }
    const fgDesc = !(nx.fg_ready || nx.fg)
      ? (cdspMissing ? t("sys.npuNoCdsp") : nx.fg_installed ? t("npu_extra.fg.svcDown") : t("npu_extra.fg.needPkg"))
      : fgNeedsRestart
        ? t("npu_extra.fg.pendingRestart")
        : nx.fg
          ? (gs.running && fgTel?.state === "low_fps"
            ? t("npu_extra.fg.paused", { fps: Math.round(fgTel.baseFps) })
            : gs.running && fgTel?.state === "active" && fgTel.shownFps > 0
              ? `${Math.round(fgTel.baseFps)} → ${Math.round(fgTel.shownFps)} FPS · ${fgTel.npuMs.toFixed(1)} ms`
              : (gs.running ? t("npu_extra.fg.desc") : t("npu_extra.st.ready")))
          : t("npu_extra.fg.descLiveOff");
    const curMult: FgMultId = nx.fg_mult === "auto" ? "auto" : (nx.fg_mult ?? 2) >= 4 ? 4 : (nx.fg_mult ?? 2) >= 3 ? 3 : 2;
    const curMultNum = curMult === "auto" ? (fgTel?.mult && fgTel.mult >= 2 ? fgTel.mult : 2) : curMult;
    const curCap = nx.fg_cap ?? 0;
    const curTargetFps = nx.fg_target_fps ?? 0;
    const curQual: FgQualityId = nx.fg_quality === "fast" ? "fast" : nx.fg_quality === "ultra" ? "ultra" : "quality";
    const capOpts: readonly number[] = [0, 30, 36, 40, 45, 60];
    const targetFpsOpts: readonly number[] = [0, 60, 90, 120, 144];
    const showUltra = !!(nx.fg_ultra_ready || curQual === "ultra");
    const qualOpts: readonly { id: FgQualityId; title: string; note: string }[] = [
      ...(showUltra ? [{ id: "ultra" as const, title: t("npu_extra.fg.ultra"), note: t("npu_extra.fg.ultraNote") }] : []),
      { id: "quality", title: t("npu_extra.fg.quality"), note: t("npu_extra.fg.qualityNote") },
      { id: "fast", title: t("npu_extra.fg.fast"), note: t("npu_extra.fg.fastNote") },
    ];
    const multOpts: readonly { id: FgMultId; title: string; note: string }[] = [
      { id: "auto", title: t("npu_extra.fg.multAuto"), note: (nx.gs_refresh ?? 0) >= 120 ? t("npu_extra.fg.multAutoHz") : t("npu_extra.fg.multAutoNote") },
      { id: 2, title: "2×", note: t("npu_extra.fg.mult2") },
      { id: 3, title: "3×", note: t("npu_extra.fg.mult3") },
      { id: 4, title: "4×", note: t("npu_extra.fg.mult4") },
    ];
    return (
      <Focusable style={{ display: "flex", flexDirection: "column", gap: 7 }} flow-children="column">
        <VelaToggleRow
          label={t("npu_extra.fg.label")}
          description={fgDesc}
          checked={nx.fg}
          disabled={!nx.fg_ready && !nx.fg}
          busy={busy}
          preferredFocus={true}
          onChange={(v: boolean) => toggleNpuFg(v)}
        />
        {cdspMissing && !nx.fg_ready && !nx.fg && (
          <div style={AMBER_PILL}>{t("sys.npuNoCdspNote")}</div>
        )}
        {nx.fg && (
          <Focusable style={{ display: "flex", flexDirection: "column", gap: 5 }} flow-children="column">
            {chunkPairs(multOpts).map((pair, idx) => (
              <Focusable key={idx} style={{ display: "flex", gap: 5 }} flow-children="row">
                {pair.map((opt) => {
                  const lit = curMult === opt.id;
                  return (
                    <VelaBtn key={String(opt.id)} variant="tile" active={lit} busy={busy}
                      onClick={() => !lit && toggleNpuFg(true, opt.id)}
                      style={{ padding: "7px 8px" }}>
                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                        <span style={{ fontSize: 12.5, fontWeight: 700, color: "#fff", ...ELLIPSIS }}>{opt.title}</span>
                        {lit && <span style={{ fontSize: 11, fontWeight: 700, color: "#7dd3fc", flexShrink: 0 }}>✓</span>}
                      </div>
                      <div style={{ fontSize: 10, color: lit ? "#e0f2fe" : "#94a3b8", marginTop: 1, ...ELLIPSIS }}>
                        {opt.note}
                      </div>
                    </VelaBtn>
                  );
                })}
              </Focusable>
            ))}
          </Focusable>
        )}
        {nx.fg && (
          <Focusable style={{ display: "flex", flexDirection: "column", gap: 4 }} flow-children="column">
            <div style={SECTION_LABEL}>{t("npu_extra.fg.modeLabel")}</div>
            {chunkPairs(qualOpts).map((pair, idx) => (
              <Focusable key={idx} style={{ display: "flex", gap: 6 }} flow-children="row">
                {pair.map((q) => {
                  const lit = curQual === q.id;
                  return (
                    <VelaBtn key={q.id} variant="tile" active={lit} busy={busy}
                      onClick={() => !lit && toggleNpuFg(true, curMult, curCap, q.id)}
                      style={{ padding: "7px 9px" }}>
                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                        <span style={{ fontSize: 12.5, fontWeight: 700, color: "#fff", ...ELLIPSIS }}>{q.title}</span>
                        {lit && <span style={{ fontSize: 11, fontWeight: 700, color: "#7dd3fc", flexShrink: 0 }}>✓</span>}
                      </div>
                      <div style={{ fontSize: 10, color: lit ? "#e0f2fe" : "#94a3b8", marginTop: 2, lineHeight: 1.25 }}>
                        {q.note}
                      </div>
                    </VelaBtn>
                  );
                })}
              </Focusable>
            ))}
          </Focusable>
        )}
        {nx.fg && (
          <Focusable style={{ display: "flex", flexDirection: "column", gap: 4 }} flow-children="column">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "1px 2px 0" }}>
              <span style={SECTION_LABEL}>{t("npu_extra.fg.baseCap")}</span>
              <span style={{ fontSize: 11, color: curCap > 0 ? "#7dd3fc" : "#94a3b8", fontWeight: curCap > 0 ? 600 : 400 }}>
                {curCap > 0
                  ? (curMult === "auto" ? `${curCap} → ${curCap * 2}–${curCap * 3} FPS` : `${curCap} → ${curCap * curMult} FPS`)
                  : t("npu_extra.fg.uncapped")}
              </span>
            </div>
            <Focusable style={{ display: "flex", gap: 3 }} flow-children="row">
              {capOpts.map((c) => {
                const lit = curCap === c;
                return (
                  <VelaBtn key={c} variant="tile" active={lit} busy={busy}
                    onClick={() => !lit && toggleNpuFg(true, curMult, c, curQual, nx.fg_lowfps_guard ?? true, c > 0 ? 0 : curTargetFps)}
                    style={{ flex: c === 0 ? 1.35 : 1, padding: "6px 2px", textAlign: "center", fontSize: 11, fontWeight: lit ? 700 : 600, ...ELLIPSIS }}>
                    {c === 0 ? t("npu_extra.sr.sharp.0") : String(c)}
                  </VelaBtn>
                );
              })}
            </Focusable>
            <div style={HINT_LINE}>
              {t("npu_extra.fg.capHint")}
            </div>
          </Focusable>
        )}
        {nx.fg && (
          <Focusable style={{ display: "flex", flexDirection: "column", gap: 4 }} flow-children="column">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "1px 2px 0" }}>
              <span style={SECTION_LABEL}>{t("npu_extra.fg.targetFps")}</span>
              <span style={{ fontSize: 11, color: curTargetFps > 0 ? "#7dd3fc" : "#94a3b8", fontWeight: curTargetFps > 0 ? 600 : 400 }}>
                {curTargetFps > 0 ? `${curTargetFps} FPS` : t("npu_extra.sr.sharp.0")}
              </span>
            </div>
            <Focusable style={{ display: "flex", gap: 3 }} flow-children="row">
              {targetFpsOpts.map((tfps) => {
                const lit = curTargetFps === tfps;
                return (
                  <VelaBtn key={tfps} variant="tile" active={lit} busy={busy}
                    onClick={() => !lit && toggleNpuFg(true, curMult, tfps > 0 ? 0 : curCap, curQual, nx.fg_lowfps_guard ?? true, tfps)}
                    style={{ flex: tfps === 0 ? 1.25 : 1, padding: "6px 2px", textAlign: "center", fontSize: 11, fontWeight: lit ? 700 : 600, ...ELLIPSIS }}>
                    {tfps === 0 ? t("npu_extra.sr.sharp.0") : String(tfps)}
                  </VelaBtn>
                );
              })}
            </Focusable>
            <div style={HINT_LINE}>
              {t("npu_extra.fg.targetFpsHint")}
            </div>
          </Focusable>
        )}
        {fgSteamCap && (
          <div style={AMBER_PILL}>
            {(nx.gs_refresh ?? 0) > (nx.gs_fps_limit ?? 0)
              ? t("npu_extra.fg.steamCapHz", {
                  lim: nx.gs_fps_limit ?? 60,
                  hz: nx.gs_refresh ?? 60,
                  mult: curMultNum,
                  real: Math.round((nx.gs_fps_limit ?? 60) / curMultNum),
                  target: (nx.gs_refresh ?? 0) >= 90 ? String(nx.gs_refresh) : t("off_title"),
                })
              : t("npu_extra.fg.steamCap", {
                  lim: nx.gs_fps_limit ?? 60,
                  mult: curMultNum,
                  real: Math.round((nx.gs_fps_limit ?? 60) / curMultNum),
                  target: (nx.gs_refresh ?? 0) >= 90 ? String(nx.gs_refresh) : t("off_title"),
                })}
          </div>
        )}
        {gs.running && nx.fg && fgTel?.state === "low_fps" && (
          <Focusable style={{ display: "flex", flexDirection: "column", gap: 5 }} flow-children="column">
            <div style={AMBER_PILL}>
              {t("npu_extra.fg.pausedHintResume", {
                fps: Math.round(fgTel.baseFps),
                resume: Math.round(fgTel.resumeFps ?? 20),
              })}
            </div>
            <VelaBtn variant="primary" busy={busy} onClick={() => toggleNpuFg(true, curMult, curCap, curQual, false)}>
              {t("npu_extra.fg.keepRunning")}
            </VelaBtn>
          </Focusable>
        )}
        {nx.fg && nx.fg_lowfps_guard === false && (
          <VelaBtn busy={busy} onClick={() => toggleNpuFg(true, curMult, curCap, curQual, true)}
            style={{ fontSize: 11, padding: "5px 9px" }}>
            {t("npu_extra.fg.reenableGuard")}
          </VelaBtn>
        )}
        {(() => {
          const npuUpscalerActive = (supported && (model === "fsr4" || model === "fsr4fast" || model === "anf")) || srModel !== "off";
          const advAlreadyShown = gs.advisor?.id === "npu_try_fg_fast" && dismissedAdv !== `${game.appid}:${gs.advisor.id}` && !needRestart && !hasConflict;
          const showFastTip = !advAlreadyShown && !!(nx.fg && curQual !== "fast" && npuUpscalerActive && (
            fgTel?.state === "low_fps"
            || (gs.running && fgTel && fgTel.npuMs >= 3.5 && fgTel.baseFps > 0 && fgTel.baseFps < 35)
            || curMultNum >= 3
          ));
          if (!showFastTip) return null;
          return (
            <Focusable style={{ display: "flex", flexDirection: "column", gap: 5 }} flow-children="column">
              <div style={AMBER_PILL}>{t("npu_extra.fg.fastTip")}</div>
              <VelaBtn busy={busy} onClick={() => toggleNpuFg(true, curMult, curCap, "fast")}>
                {t("npu_extra.fg.switchFast")}
              </VelaBtn>
            </Focusable>
          );
        })()}
        {(() => {
          const lowLatStr = (s3?.log?.low_latency ?? "").toLowerCase();
          const showLfxTip = !!(gs.running && nx.fg && lowLatStr.includes("latencyflex") && (
            fgTel?.state === "low_fps" || (fgTel && fgTel.baseFps > 0 && fgTel.baseFps < 30)
          ));
          return showLfxTip ? <div style={AMBER_PILL}>{t("npu_extra.fg.latencyFlexTip")}</div> : null;
        })()}
        {renderConflicts(fgConflicts)}
        {busy && <div style={HINT_LINE}>{t("t.busy")}</div>}
        {fgNeedsRestart && (
          <div style={AMBER_PILL}>↻ {nx.fg ? t("npu_extra.fg.restartOn") : t("npu_extra.fg.restartOff")}</div>
        )}
      </Focusable>
    );
  };

  // ---- Tab 3: System ----
  const renderSystemTab = (): ReactNode => {
    const svc = s3?.npu?.service;
    const npuSelfcheck = !!(svc?.selfcheck_failed || svc?.reason === "selfcheck_failed");
    let npuLabel = `● ${t("sys.npuReady")}`;
    let npuColor = DOT_GREEN;
    if (cdspMissing) {
      npuLabel = `● ${t("sys.npuNoCdsp")}`;
      npuColor = DOT_AMBER;
    } else if (npuSelfcheck) {
      npuLabel = `● ${t("sys.npuGpuFallback")}`;
      npuColor = DOT_AMBER;
    } else if (svc?.unit_state === "failed" && !svc.running) {
      npuLabel = `● ${t("sys.npuFailed")}`;
      npuColor = DOT_AMBER;
    } else if (svc?.installed === false) {
      npuLabel = `● ${t("sys.npuNotInstalled")}`;
      npuColor = DOT_MUTED;
    } else if (ready && nx && !nx.sr_ready && !nx.fg_ready && svc?.running === false) {
      npuLabel = `● ${t("sys.npuUnavailable")}`;
      npuColor = DOT_AMBER;
    }
    const activeNative = langLabel(getActiveLang());
    const langSummary = lang === "auto" ? `${t("lang.auto")} · ${activeNative}` : langLabel(lang);
    const powerOpts: readonly { id: NpuPowerMode; label: string }[] = [
      { id: "auto", label: t("sys.npuPowerAuto") },
      { id: "eco", label: t("sys.npuPowerEco") },
      { id: "perf", label: t("sys.npuPowerPerf") },
    ];
    return (
      <Focusable style={{ display: "flex", flexDirection: "column", gap: 8 }} flow-children="column">
        <div style={{ ...CARD, display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ color: "#94a3b8" }}>NPU</span>
            <span style={{ color: npuColor, fontWeight: 600 }}>{npuLabel}</span>
          </div>
          {cdspMissing && (
            <div style={{ ...AMBER_PILL, fontSize: 11, marginTop: 2 }}>
              {t("sys.npuNoCdspNote")}
            </div>
          )}
          {!cdspMissing && npuSelfcheck && (
            <div style={{ ...AMBER_PILL, fontSize: 11, marginTop: 2 }}>
              {t("sys.npuSelfcheckNote")}
            </div>
          )}
          {osWarn && (
            <div style={{ ...AMBER_PILL, fontSize: 11, marginTop: 2 }}>
              {osWarn.mesa ? t("sys.outdatedOs", { os: osWarn.os, mesa: osWarn.mesa }) : t("sys.outdatedOsNoMesa", { os: osWarn.os })}
            </div>
          )}
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ color: "#94a3b8" }}>{t("sys.version")}</span>
            <span style={{ color: "#e2e8f0", fontFamily: "monospace" }}>{up.st?.current ?? VERSION}</span>
          </div>
        </div>
        <Focusable style={{ display: "flex", flexDirection: "column", gap: 5 }} flow-children="column">
          <div style={SECTION_LABEL}>{t("sys.npuPower")}</div>
          <Focusable style={{ display: "flex", gap: 5 }} flow-children="row">
            {powerOpts.map((opt) => {
              const lit = npuPower === opt.id;
              return (
                <VelaBtn
                  key={opt.id}
                  variant="tile"
                  active={lit}
                  onClick={() => !lit && pickNpuPower(opt.id)}
                  style={{ padding: "6px 6px", textAlign: "center", fontSize: 11, fontWeight: lit ? 700 : 600, ...ELLIPSIS }}
                >
                  {opt.label}
                </VelaBtn>
              );
            })}
          </Focusable>
          <VelaToggleRow
            label={t("sys.autoEcoBat")}
            description={t("sys.autoEcoBatDesc")}
            checked={autoEco}
            onChange={(v: boolean) => pickNpuPower(npuPower, v)}
          />
        </Focusable>
        <VelaToggleRow
          label={t("sys.pauseAll")}
          description={t("sys.pauseAllDesc")}
          checked={pausedAll}
          busy={busy}
          onChange={(v: boolean) => togglePausedAll(v)}
        />
        {ready && game && gs && (
          <Focusable style={{ display: "flex", flexDirection: "column", gap: 5 }} flow-children="column">
            {!resetConfirm ? (
              <VelaBtn busy={busy} onClick={() => { setResetConfirm(true); setResetDone(false); }}>
                {t("sys.resetGame")}
              </VelaBtn>
            ) : (
              <Focusable
                onCancelButton={() => setResetConfirm(false)}
                style={{ display: "flex", gap: 6 }}
                flow-children="row"
              >
                <VelaBtn variant="primary" busy={busy} onClick={doResetGame} style={{ flex: 1, fontSize: 11.5 }}>
                  {t("sys.resetGameConfirm")}
                </VelaBtn>
                <VelaBtn busy={busy} onClick={() => setResetConfirm(false)} style={{ flex: 1, fontSize: 11.5 }}>
                  {t("npu_upd.cancel")}
                </VelaBtn>
              </Focusable>
            )}
            {resetDone && <div style={{ ...SMALL, color: "#6ee7b7" }}>{t("sys.resetGameDone")}</div>}
          </Focusable>
        )}
        <Focusable style={{ display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
          <VelaBtn
            variant="action"
            active={langOpen}
            onClick={() => setLangOpen((o) => !o)}
            style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, padding: "7px 10px", fontSize: 12 }}
          >
            <span style={{ fontWeight: 600, flexShrink: 0 }}>{t("lang.label")}</span>
            <span style={{ fontSize: 11, color: langOpen ? "#e0f2fe" : "#94a3b8", ...ELLIPSIS }}>
              {langSummary} {langOpen ? "▾" : "▸"}
            </span>
          </VelaBtn>
          {langOpen && (
            <Focusable
              onCancelButton={() => setLangOpen(false)}
              style={{ ...CARD, display: "flex", flexDirection: "column", gap: 5 }}
              flow-children="column"
            >
              {chunkPairs(LANG_OPTIONS).map((pair, idx) => (
                <Focusable key={idx} style={{ display: "flex", gap: 5 }} flow-children="row">
                  {pair.map((opt) => {
                    const lit = lang === opt.id;
                    const label = opt.id === "auto" ? t("lang.auto") : opt.label;
                    return (
                      <VelaBtn
                        key={opt.id}
                        variant="tile"
                        active={lit}
                        onClick={() => pickLang(opt.id)}
                        style={{ padding: "6px 8px" }}
                      >
                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                          <span style={{ fontSize: 11, fontWeight: lit ? 700 : 600, color: "#fff", ...ELLIPSIS }}>{label}</span>
                          {lit && <span style={{ fontSize: 10.5, fontWeight: 700, color: "#7dd3fc", flexShrink: 0 }}>✓</span>}
                        </div>
                      </VelaBtn>
                    );
                  })}
                </Focusable>
              ))}
            </Focusable>
          )}
        </Focusable>
        <NpuUpdateCard visible={visible} onDone={() => { refresh().catch(() => undefined); }} />
        <UpdateSection up={up} />
        {ready && game && gs && (
          <ReportBox game={game} rp={gs.report} onDone={() => { refresh().catch(() => undefined); }} />
        )}
      </Focusable>
    );
  };

  const activeAdvisor = (ready && game && gs?.running && gs.advisor && tab !== "system" && !needRestart && !hasConflict && dismissedAdv !== `${game.appid}:${gs.advisor.id}`)
    ? gs.advisor
    : null;

  return (
    <Focusable onButtonDown={onButtonDown} flow-children="column" style={{ paddingBottom: 36 }}>
      <PanelSection>
        {/* Compact Persistent Header */}
        <PanelSectionRow>
          <div style={{ ...CARD, padding: "7px 9px", marginBottom: 6 }}>
            {!game ? (
              <div style={{ fontSize: 12.5, fontWeight: 600, color: "#fff" }}>{t("ui.noGame")}</div>
            ) : (
              <>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                  <div style={{ fontSize: 12.5, fontWeight: 700, color: "#fff", ...ELLIPSIS }}>
                    {game.name}
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 10.5, flexShrink: 0, color: needRestart ? "#fcd34d" : "#cbd5e1" }}>
                    <TabDot color={ready ? headerDot : DOT_MUTED} />
                    <span>{ready ? headerStatus : t("ui.loading")}</span>
                  </div>
                </div>
                {ready && (
                  <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 5, rowGap: 4, marginTop: 5 }}>
                    <StatusPill text={srPillText} tone={srPillTone} />
                    <StatusPill text={fgPillText} tone={fgPillTone} />
                  </div>
                )}
                {miniTelemetry && (
                  <div style={{ fontSize: 10.5, fontVariantNumeric: "tabular-nums", color: "#94a3b8", marginTop: 4, lineHeight: 1.25, ...ELLIPSIS }}>
                    {miniTelemetry}
                  </div>
                )}
              </>
            )}
          </div>
        </PanelSectionRow>

        {/* Top 3-Tab Bar (full width so labels never clip; LB / RB shortcuts still active) */}
        <PanelSectionRow>
          <Focusable style={{ display: "flex", gap: 5, marginBottom: 7 }} flow-children="row">
            {TABS.map((tb) => {
              const act = tab === tb.id;
              let dotColor: string | null = null;
              if (tb.id === "upscale" && srTabOn) dotColor = srNeedsRestart || kitNeedsRestart || status?.dot === YELLOW || status?.dot === RED || srSurfCap || srNpuErr || srIdleRes || srWaiting ? DOT_AMBER : DOT_GREEN;
              if (tb.id === "fg" && fgTabOn) dotColor = fgNeedsRestart || fgLowFps ? DOT_AMBER : DOT_BLUE;
              if (tb.id === "system" && sysBadge) dotColor = DOT_AMBER;
              return (
                <VelaBtn
                  key={tb.id}
                  variant="tab"
                  active={act}
                  onClick={() => setTab(tb.id)}
                  style={{ padding: "6px 6px", gap: 4 }}
                >
                  <span style={ELLIPSIS}>{t(tb.labelKey)}</span>
                  {dotColor && <TabDot color={dotColor} />}
                </VelaBtn>
              );
            })}
          </Focusable>
        </PanelSectionRow>

        {/* Outdated OS / Mesa Banner (dismissible on Upscale/FG tabs) */}
        {!dismissedOsWarn && osWarn && tab !== "system" && (
          <PanelSectionRow>
            <div style={{
              borderRadius: 8,
              padding: "6px 9px",
              marginBottom: 7,
              background: "rgba(245,158,11,0.14)",
              border: "1px solid rgba(245,158,11,0.32)",
            }}>
              <div style={{ fontSize: 11, fontWeight: 500, lineHeight: 1.32, color: "#fcd34d", wordBreak: "break-word" }}>
                {osWarn.mesa ? t("sys.outdatedOs", { os: osWarn.os, mesa: osWarn.mesa }) : t("sys.outdatedOsNoMesa", { os: osWarn.os })}
              </div>
              <Focusable style={{ display: "flex", gap: 6, marginTop: 5 }} flow-children="row">
                <VelaBtn
                  preferredFocus={false}
                  onClick={() => setDismissedOsWarn(true)}
                  style={{ width: "auto", flexShrink: 0, padding: "5px 8px", fontSize: 11 }}
                >
                  {t("ui.report.dismiss")}
                </VelaBtn>
              </Focusable>
            </div>
          </PanelSectionRow>
        )}

        {/* Actionable Live Advisor v2 Strip (placed below 3-Tab Bar so focus order stays clean) */}
        {activeAdvisor && (
          <PanelSectionRow>
            <div style={{
              borderRadius: 8,
              padding: "6px 9px",
              marginBottom: 7,
              background: activeAdvisor.tone === "amber" ? "rgba(245,158,11,0.14)" : "rgba(56,189,248,0.12)",
              border: activeAdvisor.tone === "amber" ? "1px solid rgba(245,158,11,0.32)" : "1px solid rgba(56,189,248,0.28)",
            }}>
              <div style={{ fontSize: 11, fontWeight: 500, lineHeight: 1.32, color: activeAdvisor.tone === "amber" ? "#fcd34d" : "#93c5fd", wordBreak: "break-word" }}>
                {tOr(`adv.${activeAdvisor.id}`, activeAdvisor.id, activeAdvisor.params ?? {})}
              </div>
              {activeAdvisor.action && (
                <Focusable style={{ display: "flex", gap: 6, marginTop: 5 }} flow-children="row">
                  <VelaBtn
                    variant="primary"
                    preferredFocus={false}
                    busy={busy}
                    onClick={() => applyAdvisorAction(activeAdvisor)}
                    style={{ flex: 1, padding: "5px 8px", fontSize: 11 }}
                  >
                    {advisorActionLabel(activeAdvisor.action)}
                  </VelaBtn>
                  <VelaBtn
                    preferredFocus={false}
                    onClick={() => game && setDismissedAdv(`${game.appid}:${activeAdvisor.id}`)}
                    style={{ width: "auto", flexShrink: 0, padding: "5px 8px", fontSize: 11 }}
                  >
                    {t("ui.report.dismiss")}
                  </VelaBtn>
                </Focusable>
              )}
            </div>
          </PanelSectionRow>
        )}

        {/* Active Tab Body */}
        <PanelSectionRow>
          {tab === "upscale" ? renderUpscaleTab() : tab === "fg" ? renderFgTab() : renderSystemTab()}
        </PanelSectionRow>
      </PanelSection>
    </Focusable>
  );
}

export default definePlugin(() => {
  const onPrompt = (p: Pending) => toaster.toast({ title: `${NAME} · ${appName(p?.appid ?? "")}`, body: t("rp.toast") });
  addEventListener<[Pending]>("vela_report_prompt", onPrompt);
  let styleEl: HTMLStyleElement | null = null;
  if (typeof document !== "undefined" && !document.getElementById("vela-qam-css")) {
    styleEl = document.createElement("style");
    styleEl.id = "vela-qam-css";
    styleEl.textContent = VELA_CSS;
    document.head?.appendChild(styleEl);
  }
  return {
    name: NAME,
    titleView: <div className={staticClasses.Title}>{NAME}</div>,
    content: <Content />,
    icon: <LuScanEye />,
    onDismount: () => {
      removeEventListener("vela_report_prompt", onPrompt);
      styleEl?.remove();
    },
  };
});

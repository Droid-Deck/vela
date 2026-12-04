import { addEventListener, callable, definePlugin, removeEventListener, toaster, useQuickAccessVisible } from "@decky/api";
import {
  DialogButton, Focusable, GamepadButton, GamepadEvent, PanelSection, PanelSectionRow, Router, staticClasses, TextField,
} from "@decky/ui";
import { CSSProperties, ReactNode, useEffect, useState } from "react";
import { LuScanEye } from "react-icons/lu";
import { makePoll, makeSerial } from "./serial";
import { Check, RED, S3State, statusOf, YELLOW } from "./status";
import {
  hintText, Key, MODEL_IDS, MODEL_NAME, MODEL_TAG, ModelId, NAME, REPORT_REASONS, ReportReason, reportWhy, t, updateError, VERSION,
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
  ts: number;
};
type FgTelemetry = {
  state: "active" | "standby" | "low_fps";
  W: number;
  H: number;
  mult: number;
  baseFps: number;
  shownFps: number;
  npuMs: number;
  fused?: number;
  ts: number;
};
type NpuConflict = {
  id: string;
  scope: "fg" | "sr" | "both";
  title: string;
  detail: string;
  tokens: string[];
};
type SrModelId = "off" | "cunny" | "qsr";
type SrResId = "game" | "480p" | "540p" | "648p" | "720p";
type SrModelInfo = { id: "cunny" | "qsr"; name: string; tag: string; ready: boolean };
type NpuExtraState = {
  sr: SrModelId | "sesr" | "quality" | "ultra" | "performance";
  sr_res?: SrResId;
  sr_models?: SrModelInfo[];
  fg: boolean;
  fg_mult?: number;
  fg_cap?: number;
  gs_fps_limit?: number;
  gs_refresh?: number;
  sr_layer: boolean;
  fg_layer: boolean;
  sr_installed: boolean;
  fg_installed: boolean;
  sr_ready: boolean;
  sr_cunny_ready?: boolean;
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
  run_secs?: number | null;
  vk_dlss?: boolean;
  dx12_choice?: boolean;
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
};
type Install = { url: string; name: string; version: string; hash: string; install_type: number };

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
  setTargetOverride: wrap<[appid: string, exe: string | null, proxyDll: string | null, launch: string | null, resolution: string | null], { launch_options: string | null; resolution?: string | null; changed: boolean; reapplied: boolean }>("set_target_override"),
  applyNpuSr: wrap<[appid: string, mode: string | null, launch: string | null, res?: string | null], { launch_options: string | null; npu_extra: NpuExtraState; resolution?: string | null }>("apply_npu_sr"),
  applyNpuFg: wrap<[appid: string, on: boolean, launch: string | null, mult?: number | null, cap?: number | null], { launch_options: string | null; npu_extra: NpuExtraState }>("apply_npu_fg"),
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
};

// one-time fixes of a game set up by an older Vela, once per game while the plugin is loaded
let llfgFixed = "";
const serial = makeSerial();
let launchSeen: string | null = null;
let launchKept = "";
let layerFixed = "";
let windowFixed = "";
let srTokensFixed = "";
let srResFixed = "";

// ---- Steam helpers --------------------------------------------------------------------------------------------------
const isShortcut = (appid: string) => Number(appid) >= 2 ** 31 || Number(appid) < 0;
function setLaunchOptions(appid: string, o: string) {
  if (isShortcut(appid)) SteamClient.Apps.SetShortcutLaunchOptions(Number(appid), o);
  else SteamClient.Apps.SetAppLaunchOptions(Number(appid), o);
}
function launchOptions(appid: string): Promise<string | null> {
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
const TABS: readonly { id: TabId; label: string }[] = [
  { id: "upscale", label: "Upscale" },
  { id: "fg", label: "FrameGen" },
  { id: "system", label: "System" },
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
function VelaBtn({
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
}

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
          <div style={{ fontSize: 12, fontWeight: 600, color: "#fcd34d" }}>Last run ended early ({name})</div>
          {p.why.length > 0 && <div style={{ fontSize: 11, color: "#cbd5e1", marginTop: 2 }}>{p.why.map(reportWhy).join(" · ")}</div>}
          <Focusable style={{ display: "flex", gap: 6, marginTop: 7 }} flow-children="row">
            <VelaBtn variant="primary" style={{ flex: 1 }}
              onClick={() => start({ appid: p.appid, name, log: p.key }, crashy ? "crash" : "fsr")}>
              Send log
            </VelaBtn>
            <VelaBtn style={{ width: "auto", flexShrink: 0 }} onClick={() => answer(false)}>
              Dismiss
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
    <div style={{ ...CARD, display: "flex", flexDirection: "column", gap: 7 }}>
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
    </div>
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
  if (!up.st?.available) return null;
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

function UpdateSection({ up }: { up: Updates }) {
  const st = up.st;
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
        {up.manual === "checking" ? t("up.checking") : upToDate ? "✓ Up to date" : t("up.checkNow")}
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

  useEffect(() => {
    setTargetOpen(false);
  }, [game?.appid]);
  useEffect(() => {
    if (srResRestart && (!gs?.running || game?.appid !== srResRestart)) {
      setSrResRestart(null);
    }
  }, [gs?.running, game?.appid, srResRestart]);

  const load = async () => {
    const g = currentApp();
    setGame(g);
    if (!g) return;
    const r = await steamResolution(g.appid);
    setRes(r);
    try {
      const first = launchSeen !== g.appid;
      const lo = first ? await launchOptions(g.appid) : null;
      if (first) { launchSeen = g.appid; launchKept = ""; }
      const s = await api.game(g.appid, r, lo);
      setGs(s);
      setGsApp(g.appid);
      setErr(null);
    } catch (e: any) {
      setErr(e?.message ?? String(e));
      setGs(null);
    }
  };
  useEffect(() => {
    if (!visible) return;
    launchSeen = null;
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
    const r = await steamResolution(game.appid);
    setRes(r);
    setGs(await api.game(game.appid, r, null));
    setGsApp(game.appid);
  };
  const run = (fn: () => Promise<void>, queued = false) => {
    if (!queued && serial.busy()) return Promise.resolve();
    return serial.run(async () => {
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
  const pick = (m: ModelId | "off", queued = false) => run(async () => {
    if (!game) return;
    const launch = await launchOptions(game.appid);
    const r = await api.applyModel(game.appid, m, launch, res);
    if (typeof r.launch_options === "string" && r.launch_options !== launch) await setLaunch(r.launch_options);
    await setOverride(r.resolution);
  }, queued);
  const pickNpuSr = (mode: SrModelId, srRes?: SrResId) => run(async () => {
    if (!game) return;
    const launch = await launchOptions(game.appid);
    const r = await api.applyNpuSr(game.appid, mode, launch, srRes ?? null);
    if (typeof r.launch_options === "string" && r.launch_options !== launch) await setLaunch(r.launch_options);
    if (r.resolution) await setOverride(r.resolution);
  });
  const toggleNpuFg = (fgOn: boolean, mult?: number, cap?: number) => run(async () => {
    if (!game) return;
    const launch = await launchOptions(game.appid);
    const r = await api.applyNpuFg(game.appid, fgOn, launch, mult ?? null, cap ?? null);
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

  // ---- silent one-time fixes of what an older Vela left (only when state matches current game) ----
  if (ready && game && gs) {
    if (gs.llfg_on && !busy && llfgFixed !== game.appid) {
      llfgFixed = game.appid;
      setTimeout(() => run(async () => {
        const launch = await launchOptions(game.appid);
        const r = await api.llfgOff(game.appid, launch);
        if (r.launch_options !== null && r.launch_options !== launch) await setLaunch(r.launch_options);
      }, true), 0);
    }
    if (gs.launch_fix && !busy && launchKept !== game.appid) {
      launchKept = game.appid;
      setTimeout(() => run(async () => {
        const launch = await launchOptions(game.appid);
        const r = await api.launchFix(game.appid, launch);
        if (r.launch_options !== null && r.launch_options !== launch) await setLaunch(r.launch_options);
      }, true), 0);
    }
    if (gs.window_fix && !busy && windowFixed !== game.appid) {
      windowFixed = game.appid;
      setTimeout(() => run(async () => setOverride((await api.windowFix(game.appid)).resolution), true), 0);
    }
    if (gs.layer_on && !gs.running && !busy && layerFixed !== game.appid) {
      layerFixed = game.appid;
      setTimeout(() => pick("off", true), 0);
    }
    if (gs.npu_extra && gs.npu_extra.fg && gs.npu_extra.fg_tokens_stale && !busy && srTokensFixed !== `${game.appid}:fg`) {
      srTokensFixed = `${game.appid}:fg`;
      const fgMult = gs.npu_extra.fg_mult ?? 2;
      const fgCap = gs.npu_extra.fg_cap ?? 0;
      setTimeout(() => run(async () => {
        const launch = await launchOptions(game.appid);
        const r = await api.applyNpuFg(game.appid, true, launch, fgMult, fgCap);
        if (typeof r.launch_options === "string" && r.launch_options !== launch) await setLaunch(r.launch_options);
      }, true), 0);
    }
    if (gs.npu_extra && gs.npu_extra.sr !== "off" && gs.npu_extra.sr_tokens_stale && !busy && srTokensFixed !== game.appid) {
      srTokensFixed = game.appid;
      const srMode = gs.npu_extra.sr;
      const srRes = gs.npu_extra.sr_res ?? null;
      const wasRunning = !!gs.running;
      setTimeout(() => run(async () => {
        const launch = await launchOptions(game.appid);
        const r = await api.applyNpuSr(game.appid, srMode, launch, srRes);
        if (typeof r.launch_options === "string" && r.launch_options !== launch) await setLaunch(r.launch_options);
        if (r.resolution) {
          await setOverride(r.resolution);
          if (wasRunning && gs.npu_extra?.sr_res_stale) setSrResRestart(game.appid);
        }
      }, true), 0);
    }
    if (gs.npu_extra && gs.npu_extra.sr !== "off" && gs.npu_extra.sr_res_stale && !gs.npu_extra.sr_tokens_stale && !busy && srResFixed !== game.appid) {
      srResFixed = game.appid;
      const wasRunning = !!gs.running;
      setTimeout(() => run(async () => {
        await setOverride("Default");
        if (wasRunning) setSrResRestart(game.appid);
      }, true), 0);
    }
  }

  // ---- derived game state ----
  const s3 = ready && gs ? gs.sgsr3 : null;
  const on = !!(s3 && s3.installed);
  const kind = ready && gs ? gs.check.kind : "none";
  const supported = !!(ready && gs && kind !== "none" && !gs.layer_on);
  const model: ModelId | "off" = on && gs ? gs.model : "off";
  const status = ready && gs ? statusOf(gs) : null;
  const nx = ready && gs ? gs.npu_extra ?? null : null;
  const blocked = !!(ready && gs && ["anticheat", "not_installed"].includes(gs.check.reason ?? ""));
  const fsr1 = !!(ready && gs && kind === "none" && !["not_installed", "non_steam"].includes(gs.check.reason ?? ""));
  const offered = new Map((ready && gs ? gs.models : []).map((m) => [m.id, m.ok]));
  const why = new Map((ready && gs ? gs.models : []).map((m) => [m.id, m.why]));

  const kitNeedsRestart = !!(ready && gs && supported && on && gs.running && s3 && !s3.log);
  const srNeedsRestart = !!(ready && gs && gs.running && nx?.sr_needs_restart);
  const fgNeedsRestart = !!(ready && gs && gs.running && nx?.fg_needs_restart);
  const needRestart = kitNeedsRestart || srNeedsRestart || fgNeedsRestart;

  // Header status pills
  const srTel = nx?.sr_telemetry ?? null;
  const fgTel = nx?.fg_telemetry ?? null;
  const allConflicts = nx?.conflicts ?? [];
  const srConflicts = allConflicts.filter((c) => c.scope === "sr" || c.scope === "both");
  const fgConflicts = allConflicts.filter((c) => c.scope === "fg" || c.scope === "both");
  const hasConflict = allConflicts.length > 0;
  const srModel: SrModelId = nx?.sr === "cunny" || nx?.sr === "sesr" || nx?.sr === "ultra" ? "cunny"
    : nx?.sr && nx.sr !== "off" ? "qsr" : "off";
  const srRes: SrResId = (nx?.sr_res && nx.sr_res !== ("auto" as any)) ? nx.sr_res : "game";
  const srSurfCap = !!(ready && gs?.running && nx && srModel !== "off" && !srNeedsRestart && srTel && srTel.state === "surf_cap");
  const srNpuErr = !!(ready && gs?.running && nx && srModel !== "off" && !srNeedsRestart && srTel && srTel.state === "npu_err");
  const srIdleRes = !!(ready && gs?.running && nx && srModel !== "off" && !srNeedsRestart && srTel && !srSurfCap && !srNpuErr && srTel.state === "idle_res");
  const gsLim = nx?.gs_fps_limit ?? 0;
  const fgMultNow = (nx?.fg_mult ?? 2) >= 3 ? 3 : 2;
  const fgTelShown = fgTel?.state === "active" ? (fgTel.shownFps ?? 0) : 0;
  const fgTelBase = fgTel?.state === "active" ? (fgTel.baseFps ?? 0) : 0;
  // Suppress stale GAMESCOPE_FPS_LIMIT X11 atom when live telemetry proves the game is running above it (VELA-TTCPQX)
  const fgSteamCap = !!(ready && gs?.running && nx && nx.fg && gsLim > 0 && gsLim <= 60
    && !(fgTelShown > gsLim + 5) && !(fgTelBase > (gsLim / fgMultNow) + 5));
  let srPillText = "Upscale: Off";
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
      const srTitle = srModel === "cunny" ? "CuNNy" : "QuickSRNet";
      const srShort = srModel === "cunny" ? "CuNNy" : "QSR";
      const activeGraphShort = srTel?.graph?.startsWith("cunny_") ? "CuNNy"
        : srTel?.graph?.startsWith("qsr_") ? "QSR"
        : srTel?.graph?.startsWith("sesr_") ? "SESR" : srShort;
      if (srNeedsRestart) {
        srPillText = `${srTitle} ↻`;
        srPillTone = "amber";
      } else if (srConflicts.length > 0) {
        srPillText = `${srShort} · Conflict`;
        srPillTone = "amber";
      } else if (srSurfCap) {
        srPillText = `${srShort} · Surface cap`;
        srPillTone = "amber";
      } else if (srNpuErr) {
        srPillText = `${srShort} · NPU error`;
        srPillTone = "amber";
      } else if (srIdleRes && srTel) {
        srPillText = `${srShort} · ${srTel.inH}p`;
        srPillTone = "amber";
      } else if (gs.running && srTel?.state === "active") {
        srPillText = `${activeGraphShort} · ${srTel.inH}→${srTel.outH}p`;
        srPillTone = "green";
      } else {
        srPillText = srRes === "game" ? srTitle : `${srShort} · ${srRes}`;
        srPillTone = "green";
      }
    } else if (srNeedsRestart) {
      srPillText = "Upscale: Off ↻";
      srPillTone = "amber";
    }
  }

  let fgPillText = "FG: Off";
  let fgPillTone: PillTone = "muted";
  if (ready && gs && nx) {
    if (nx.fg) {
      const mult = (nx.fg_mult ?? 2) >= 3 ? 3 : 2;
      if (fgNeedsRestart) {
        fgPillText = `FG ${mult}× ↻`;
        fgPillTone = "amber";
      } else if (fgConflicts.length > 0) {
        fgPillText = `FG · Conflict`;
        fgPillTone = "amber";
      } else if (gs.running && fgTel?.state === "low_fps") {
        fgPillText = `FG · Low FPS`;
        fgPillTone = "amber";
      } else if (gs.running && fgTel?.state === "active" && fgTel.shownFps > 0) {
        fgPillText = `FG ${mult}× · ${Math.round(fgTel.shownFps)} FPS`;
        fgPillTone = "blue";
      } else {
        fgPillText = `FG ${mult}×`;
        fgPillTone = "blue";
      }
    } else if (fgNeedsRestart) {
      fgPillText = "FG: Off ↻";
      fgPillTone = "amber";
    }
  }

  // Tab indicator dots
  const srTabOn = !!(ready && gs && (supported ? model !== "off" : (nx && nx.sr !== "off") || srNeedsRestart));
  const fgTabOn = !!(ready && gs && nx && (nx.fg || fgNeedsRestart));
  const sysBadge = !!(up.st?.available || (ready && gs?.report?.pending));

  // Header status indicator
  let headerDot = DOT_MUTED;
  let headerStatus = "Ready";
  if (ready && gs) {
    const anyActive = (supported && model !== "off") || !!(nx && (nx.sr !== "off" || nx.fg));
    if (needRestart) {
      headerDot = DOT_AMBER;
      headerStatus = "Restart game";
    } else if (status?.dot === RED) {
      headerDot = DOT_RED;
      headerStatus = "Check files";
    } else if (hasConflict) {
      headerDot = DOT_AMBER;
      headerStatus = "Conflict";
    } else if ((supported && on && status?.dot === YELLOW) || srSurfCap || srNpuErr) {
      headerDot = DOT_AMBER;
      headerStatus = "Attention";
    } else if (gs.running) {
      headerDot = anyActive ? DOT_GREEN : DOT_MUTED;
      headerStatus = anyActive ? "Active" : "Running";
    } else {
      headerDot = anyActive ? DOT_GREEN : DOT_MUTED;
      headerStatus = "Ready";
    }
  }

  const renderConflicts = (list: NpuConflict[]): ReactNode => {
    if (!list.length) return null;
    return (
      <Focusable style={{ display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
        {list.map((c) => (
          <Focusable key={c.id} style={{ display: "flex", flexDirection: "column", gap: 5 }} flow-children="column">
            <div style={AMBER_PILL}>
              <div style={{ fontWeight: 700, marginBottom: 2 }}>Conflict: {c.title}</div>
              <div>{c.detail}</div>
              {gs?.running && c.tokens.length > 0 && (
                <div style={{ marginTop: 3, opacity: 0.9 }}>Restart the game after removing it.</div>
              )}
            </div>
            {c.tokens.length > 0 && (
              <VelaBtn busy={busy} onClick={() => fixConflictTokens(c.tokens)}>
                Remove {c.title} from launch options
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
      return <div style={{ ...CARD, textAlign: "center", fontSize: 12, color: "#94a3b8", padding: "14px 12px" }}>Open a game or its library page to configure upscaling.</div>;
    }
    if (!ready || !gs) {
      return <div style={{ ...CARD, fontSize: 12, color: "#94a3b8" }}>{err ?? t("t.loading")}</div>;
    }
    const renderUniversalSr = (compact: boolean): ReactNode => {
      if (!nx) return null;
      const availModels: SrModelInfo[] = nx.sr_models && nx.sr_models.length > 0
        ? nx.sr_models
        : [
            ...(nx.sr_cunny_ready ? [{ id: "cunny" as const, name: "CuNNy", tag: "Recommended · ~1.6 ms", ready: true }] : []),
            { id: "qsr", name: "QuickSRNet", tag: "Extra sharp · ~2.4 ms", ready: !!nx.sr_ready },
          ];
      const modelTiles: { id: SrModelId; name: string; tag: string; ok: boolean }[] = [
        { id: "off", name: "Off", tag: "Native", ok: true },
        ...availModels.map((m) => ({ id: m.id as SrModelId, name: m.name, tag: m.tag, ok: m.ready })),
      ];
      return (
        <Focusable style={{ display: "flex", flexDirection: "column", gap: compact ? 6 : 7 }} flow-children="column">
          {compact && (
            <div style={{ ...SECTION_LABEL, paddingTop: 6, borderTop: "1px solid rgba(255,255,255,0.08)" }}>
              Universal NPU Upscale (DX11 / fallback)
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
          {busy ? (
            <div style={HINT_LINE}>{t("t.busy")}</div>
          ) : srNeedsRestart ? (
            <div style={AMBER_PILL}>↻ {srModel !== "off" ? t("npu_extra.sr.restartOn") : t("npu_extra.sr.restartOff")}</div>
          ) : srResRestart === game.appid && gs.running ? (
            <div style={AMBER_PILL}>↻ Steam resolution reset to Default — restart the game to fix display scaling.</div>
          ) : !nx.sr_ready && srModel === "off" ? (
            <div style={AMBER_PILL}>
              {nx.sr_installed
                ? "NPU service is not running — check the System tab."
                : t("npu_extra.sr.needPkg")}
            </div>
          ) : srSurfCap && srTel ? (
            <Focusable style={{ display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
              <div style={AMBER_PILL}>
                Display locked to {srTel.inW}×{srTel.inH} (max {srTel.outW}×{srTel.outH}) — reset Steam resolution to Default and pick a lower resolution in the game's settings.
              </div>
              <VelaBtn busy={busy} onClick={() => run(async () => { await setOverride("Default"); })}>
                Reset Steam resolution to Default
              </VelaBtn>
            </Focusable>
          ) : srNpuErr ? (
            <div style={AMBER_PILL}>
              NPU upscaler could not connect to the NPU service — check the System tab.
            </div>
          ) : srIdleRes && srTel ? (
            <div style={AMBER_PILL}>
              Game at {srTel.inW}×{srTel.inH} — lower the resolution in the game's video settings (use Fullscreen or Windowed, not Borderless) to start upscaling.
            </div>
          ) : gs.running && srModel !== "off" && srTel?.state === "active" ? (
            <div style={{ ...HINT_LINE, color: "#6ee7b7", fontWeight: 500 }}>
              ● Active · {srTel.graph?.startsWith("cunny_") ? "CuNNy" : srTel.graph?.startsWith("qsr_") ? "QuickSRNet" : srModel === "cunny" ? "CuNNy" : "QuickSRNet"} · {srTel.inW}×{srTel.inH} → {srTel.outW}×{srTel.outH} · {srTel.npuMs.toFixed(1)} ms
            </div>
          ) : srModel !== "off" ? (
            <div style={HINT_LINE}>
              Leave Steam resolution on Default and lower the resolution in the game's settings (Fullscreen/Windowed, e.g. 720p or 540p) — Vela will upscale it to native on the NPU.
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
      const exeShort = tg.exe ? (tg.exe.split("/").pop() ?? tg.exe) : "None";
      const summary = tg.static_fsr2 ? exeShort : `${exeShort} · ${tg.proxy_dll}`;
      const autoCand = cands.find((c) => c.auto);
      const dllChoices: { id: string | null; label: string }[] = [
        { id: null, label: "Auto (dxgi.dll)" },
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
            <span style={{ fontWeight: 600, flexShrink: 0 }}>{custom ? "Target · Manual" : "Target · Auto"}</span>
            <span style={{ fontSize: 10.5, color: custom ? "#e0f2fe" : "#94a3b8", ...ELLIPSIS }}>
              {summary} {targetOpen ? "▾" : "▸"}
            </span>
          </VelaBtn>
          {targetOpen && (
            <Focusable style={{ ...CARD, display: "flex", flexDirection: "column", gap: 7 }} flow-children="column">
              {locked && (
                <div style={AMBER_PILL}>Close the game to change the target executable or proxy DLL.</div>
              )}
              {cands.length > 0 && (
                <Focusable style={{ display: "flex", flexDirection: "column", gap: 4 }} flow-children="column">
                  <div style={SECTION_LABEL}>Game Executable</div>
                  <VelaBtn
                    variant="tile"
                    active={!tg.exe_override}
                    disabled={locked}
                    busy={busy}
                    onClick={() => tg.exe_override && updateTarget(null, tg.proxy_override)}
                    style={{ padding: "6px 9px" }}
                  >
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                      <span style={{ fontSize: 11.5, fontWeight: 700, color: "#fff" }}>Auto</span>
                      {!tg.exe_override && <span style={{ fontSize: 11, fontWeight: 700, color: "#7dd3fc" }}>✓</span>}
                    </div>
                    <div style={{ fontSize: 10, color: !tg.exe_override ? "#e0f2fe" : "#94a3b8", marginTop: 1, ...ELLIPSIS }}>
                      {autoCand ? autoCand.rel : "Automatic detection"}
                    </div>
                  </VelaBtn>
                  {cands.map((c) => {
                    const lit = tg.exe_override === c.rel;
                    const dir = c.rel.includes("/") ? c.rel.slice(0, c.rel.lastIndexOf("/")) : "Game root";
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
                          {dir} · {fmtSize(c.size)}{c.auto ? " · Auto" : ""}
                        </div>
                      </VelaBtn>
                    );
                  })}
                </Focusable>
              )}
              {hasDllChoices && (
                <Focusable style={{ display: "flex", flexDirection: "column", gap: 4 }} flow-children="column">
                  <div style={SECTION_LABEL}>Proxy DLL</div>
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
        foot = <div style={AMBER_PILL}>↻ Restart game to apply</div>;
      } else if (on && gs.handoff) {
        foot = <div style={AMBER_PILL}>↻ {t("learned.launcherOpen")}</div>;
      } else if (on && gs.hint) {
        foot = <div style={AMBER_PILL}>→ {hintText(gs.hint)}</div>;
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
        foot = <div style={{ ...HINT_LINE, color: "#6ee7b7", fontWeight: 500 }}>● {parts.join(" · ")}</div>;
      } else if (on && gs.vk_dlss) {
        foot = <div style={HINT_LINE}>Select <strong style={{ color: "#e2e8f0" }}>DLSS</strong> in game settings.</div>;
      } else if (gs.check.dx11_only && gs.dx12_choice) {
        foot = <div style={HINT_LINE}>Choose DirectX 12 at launch if available.</div>;
      } else if (on) {
        const hasXess = (gs.scan?.inputs ?? []).includes("XeSS");
        foot = hasXess
          ? <div style={HINT_LINE}>Select <strong style={{ color: "#e2e8f0" }}>DLSS</strong>, <strong style={{ color: "#e2e8f0" }}>XeSS</strong> or <strong style={{ color: "#e2e8f0" }}>FSR</strong> in game settings.</div>
          : <div style={HINT_LINE}>Select <strong style={{ color: "#e2e8f0" }}>DLSS</strong> or <strong style={{ color: "#e2e8f0" }}>FSR</strong> in game settings.</div>;
      }
      return (
        <Focusable style={{ display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
          <VelaBtn variant="tile" active={offAct} busy={busy} preferredFocus={offAct}
            onClick={() => !offAct && pick("off")}
            style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "8px 11px" }}>
            <span style={{ fontSize: 13, fontWeight: 700, color: "#fff" }}>{t("off_title")}</span>
            <span style={{ fontSize: 11, fontWeight: offAct ? 600 : 400, color: offAct ? "#e0f2fe" : "#94a3b8" }}>
              {offAct ? `✓ ${MODEL_TAG.off}` : MODEL_TAG.off}
            </span>
          </VelaBtn>
          {chunkPairs(offeredModels).map((pair, idx) => (
            <Focusable key={idx} style={{ display: "flex", gap: 6 }} flow-children="row">
              {pair.map((m) => {
                const lit = model === m;
                const ok = !!offered.get(m);
                const sub = ok ? MODEL_TAG[m] : why.get(m) === "chip_no_fsr4" ? "Needs 8 Gen 2+" : t("not_in_build");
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
          {foot}
          {model === "off" && nx && !blocked && (nx.sr_layer || nx.sr !== "off") && renderUniversalSr(true)}
          {model !== "off" && nx && nx.sr !== "off" && (
            <VelaBtn busy={busy} onClick={() => pickNpuSr("off")}>
              Disable Universal Upscale
            </VelaBtn>
          )}
          {renderTargetOverride()}
        </Focusable>
      );
    }

    if (gs.layer_on) {
      return <div style={AMBER_PILL}>{status?.text}{status?.sub ? ` — ${status.sub}` : ""}</div>;
    }

    if (!nx || blocked || (!nx.sr_layer && nx.sr === "off")) {
      return (
        <Focusable style={{ display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
          <div style={{ ...CARD, display: "flex", flexDirection: "column", gap: 4 }}>
            <div style={{ fontSize: 12.5, fontWeight: 600, color: "#fff" }}>{status?.text ?? t("not_supported")}</div>
            {status?.sub && <div style={SMALL}>{status.sub}</div>}
            {fsr1 && !nx?.sr_ready && !nx?.fg_ready && (
              <div style={SMALL}>Steam FSR 1: Quick Access → Performance → Scaling Filter.</div>
            )}
          </div>
          {renderTargetOverride()}
        </Focusable>
      );
    }

    // Any-Game Universal NPU Upscaler (2x2 grid)
    return (
      <Focusable style={{ display: "flex", flexDirection: "column", gap: 6 }} flow-children="column">
        {renderUniversalSr(false)}
        {renderTargetOverride()}
      </Focusable>
    );
  };

  // ---- Tab 2: FrameGen ----
  const renderFgTab = (): ReactNode => {
    if (!game) {
      return <div style={{ ...CARD, textAlign: "center", fontSize: 12, color: "#94a3b8", padding: "14px 12px" }}>Open a game to enable FrameGen.</div>;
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
      ? (nx.fg_installed ? "NPU service not running — check System tab" : t("npu_extra.fg.needPkg"))
      : fgNeedsRestart
        ? "Pending restart"
        : nx.fg
          ? (gs.running && fgTel?.state === "low_fps"
            ? `Paused (${Math.round(fgTel.baseFps)} base FPS)`
            : gs.running && fgTel?.state === "active" && fgTel.shownFps > 0
              ? `${Math.round(fgTel.baseFps)} → ${Math.round(fgTel.shownFps)} FPS · ${fgTel.npuMs.toFixed(1)} ms`
              : (gs.running ? "Active" : "Ready"))
          : "Off";
    const curMult = (nx.fg_mult ?? 2) >= 3 ? 3 : 2;
    const curCap = nx.fg_cap ?? 0;
    const capOpts: readonly number[] = [0, 30, 40, 45, 60];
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
        {nx.fg && (
          <Focusable style={{ display: "flex", gap: 6 }} flow-children="row">
            {([2, 3] as const).map((m) => {
              const lit = curMult === m;
              return (
                <VelaBtn key={m} variant="tile" active={lit} busy={busy}
                  onClick={() => !lit && toggleNpuFg(true, m)}
                  style={{ padding: "7px 10px" }}>
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                    <span style={{ fontSize: 13, fontWeight: 700, color: "#fff" }}>{m}×</span>
                    {lit && <span style={{ fontSize: 11, fontWeight: 700, color: "#7dd3fc" }}>✓</span>}
                  </div>
                  <div style={{ fontSize: 10.5, color: lit ? "#e0f2fe" : "#94a3b8", marginTop: 1, ...ELLIPSIS }}>
                    {m === 2 ? t("npu_extra.fg.mult2") : t("npu_extra.fg.mult3")}
                  </div>
                </VelaBtn>
              );
            })}
          </Focusable>
        )}
        {nx.fg && (
          <Focusable style={{ display: "flex", flexDirection: "column", gap: 4 }} flow-children="column">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "1px 2px 0" }}>
              <span style={SECTION_LABEL}>Base FPS Cap</span>
              <span style={{ fontSize: 11, color: curCap > 0 ? "#7dd3fc" : "#94a3b8", fontWeight: curCap > 0 ? 600 : 400 }}>
                {curCap > 0 ? `${curCap} → ${curCap * curMult} FPS` : "Uncapped"}
              </span>
            </div>
            <Focusable style={{ display: "flex", gap: 4 }} flow-children="row">
              {capOpts.map((c) => {
                const lit = curCap === c;
                return (
                  <VelaBtn key={c} variant="tile" active={lit} busy={busy}
                    onClick={() => !lit && toggleNpuFg(true, curMult, c)}
                    style={{ padding: "6px 2px", textAlign: "center", fontSize: 11.5, fontWeight: lit ? 700 : 600 }}>
                    {c === 0 ? "Off" : String(c)}
                  </VelaBtn>
                );
              })}
            </Focusable>
            <div style={HINT_LINE}>
              Set Steam FPS limit to 120/Off and cap here.
            </div>
          </Focusable>
        )}
        {fgSteamCap && (
          <div style={AMBER_PILL}>
            Steam Frame Limit is {nx.gs_fps_limit} FPS{(nx.gs_refresh ?? 0) > (nx.gs_fps_limit ?? 0) ? ` (${nx.gs_refresh} Hz screen)` : ""} — {curMult}× FrameGen is capped to ~{Math.round((nx.gs_fps_limit ?? 60) / curMult)} real FPS. Set Frame Limit to {(nx.gs_refresh ?? 0) >= 90 ? nx.gs_refresh : "Off"} in Steam Quick Access → Performance.
          </div>
        )}
        {gs.running && nx.fg && fgTel?.state === "low_fps" && (
          <div style={AMBER_PILL}>
            Paused ({Math.round(fgTel.baseFps)} base FPS) — needs 25+ base FPS (lower graphics or raise Steam FPS limit)
          </div>
        )}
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
    let npuLabel = "● Ready";
    let npuColor = DOT_GREEN;
    if (svc?.unit_state === "failed" && !svc.running) {
      npuLabel = "● Service failed";
      npuColor = DOT_AMBER;
    } else if (svc?.installed === false) {
      npuLabel = "● Not installed";
      npuColor = DOT_MUTED;
    } else if (ready && nx && !nx.sr_ready && !nx.fg_ready && svc?.running === false) {
      npuLabel = "● Unavailable";
      npuColor = DOT_AMBER;
    }
    return (
      <Focusable style={{ display: "flex", flexDirection: "column", gap: 8 }} flow-children="column">
        <div style={{ ...CARD, display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ color: "#94a3b8" }}>NPU</span>
            <span style={{ color: npuColor, fontWeight: 600 }}>{npuLabel}</span>
          </div>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ color: "#94a3b8" }}>Version</span>
            <span style={{ color: "#e2e8f0", fontFamily: "monospace" }}>{up.st?.current ?? VERSION}</span>
          </div>
        </div>
        <UpdateSection up={up} />
        {ready && game && gs && (
          <ReportBox game={game} rp={gs.report} onDone={() => { refresh().catch(() => undefined); }} />
        )}
      </Focusable>
    );
  };

  return (
    <Focusable onButtonDown={onButtonDown} flow-children="column" style={{ paddingBottom: 36 }}>
      <style>{VELA_CSS}</style>
      <PanelSection>
        {/* Compact Persistent Header */}
        <PanelSectionRow>
          <div style={{ ...CARD, padding: "7px 9px", marginBottom: 6 }}>
            {!game ? (
              <div style={{ fontSize: 12.5, fontWeight: 600, color: "#fff" }}>No game open</div>
            ) : (
              <>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                  <div style={{ fontSize: 12.5, fontWeight: 700, color: "#fff", ...ELLIPSIS }}>
                    {game.name}
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 10.5, flexShrink: 0, color: needRestart ? "#fcd34d" : "#cbd5e1" }}>
                    <TabDot color={ready ? headerDot : DOT_MUTED} />
                    <span>{ready ? headerStatus : "Loading"}</span>
                  </div>
                </div>
                {ready && (
                  <div style={{ display: "flex", flexWrap: "nowrap", alignItems: "center", gap: 5, marginTop: 5, overflow: "hidden" }}>
                    <StatusPill text={srPillText} tone={srPillTone} />
                    <StatusPill text={fgPillText} tone={fgPillTone} />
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
              if (tb.id === "upscale" && srTabOn) dotColor = srNeedsRestart || kitNeedsRestart || status?.dot === YELLOW || status?.dot === RED ? DOT_AMBER : DOT_GREEN;
              if (tb.id === "fg" && fgTabOn) dotColor = fgNeedsRestart ? DOT_AMBER : DOT_BLUE;
              if (tb.id === "system" && sysBadge) dotColor = DOT_AMBER;
              return (
                <VelaBtn
                  key={tb.id}
                  variant="tab"
                  active={act}
                  preferredFocus={act}
                  onClick={() => setTab(tb.id)}
                  style={{ padding: "6px 6px", gap: 4 }}
                >
                  <span style={ELLIPSIS}>{tb.label}</span>
                  {dotColor && <TabDot color={dotColor} />}
                </VelaBtn>
              );
            })}
          </Focusable>
        </PanelSectionRow>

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
  return {
    name: NAME,
    titleView: <div className={staticClasses.Title}>{NAME}</div>,
    content: <Content />,
    icon: <LuScanEye />,
    onDismount: () => removeEventListener("vela_report_prompt", onPrompt),
  };
});

import { addEventListener, callable, definePlugin, removeEventListener, toaster, useQuickAccessVisible } from "@decky/api";
import { DialogButton, Focusable, PanelSection, PanelSectionRow, Router, staticClasses, TextField, ToggleField } from "@decky/ui";
import { useEffect, useState } from "react";
import { LuScanEye } from "react-icons/lu";
import { makePoll, makeSerial } from "./serial";
import { Check, GREEN, S3State, statusOf, YELLOW } from "./status";
import {
  hintText, Key, MODEL_IDS, MODEL_NAME, modelNote, ModelId, NAME, REPORT_REASONS, ReportReason, reportWhy, t, updateError,
} from "./strings";

// Vela 0.8.15: ONE screen — the game and what runs now, then FSR 4 / FSR 3 / SGSR 2 / Off, switched live
// in the running game. Everything else is automatic: the files and launch options (NPU layer tokens always), FSR 4 on the NPU
// and exact, the window at the full 1920×1080, the render size from the game's own DLSS / FSR preset.

declare const SteamClient: any;
declare const appStore: any;

// ---- what the backend sends ------------------------------------------------------------------------------------------
type Res<T> = { ok: true; data: T } | { ok: false; error: string };
// the run's log, the check and the status card: src/status.ts
type Hint = { id: string; code?: string; got?: string; res?: string; soc?: string; chip?: string };
type NpuExtraState = {
  sr: "off" | "quality" | "ultra" | "performance";
  fg: boolean;
  fg_mult?: number;
  sr_layer: boolean;
  fg_layer: boolean;
  sr_installed: boolean;
  fg_installed: boolean;
  sr_ready: boolean;
  sr_ultra_ready?: boolean;
  fg_ready: boolean;
  active: boolean;
  fg_live?: boolean;
  fg_loaded?: boolean;
  fg_running?: boolean;
  fg_needs_restart?: boolean;
  sr_running?: "off" | "quality" | "ultra" | "performance";
  sr_needs_restart?: boolean;
};
type GameState = {
  appid: string; running: boolean; sgsr3: S3State; check: Check; scan?: { inputs?: string[] | null };
  models: { id: ModelId; ok: boolean; why?: string | null }[]; model: ModelId | "off"; hint: Hint | null;
  // a launcher's shortcut (Xodus Nexus ...): the game folder the backend learned while the game ran
  learned?: { folder: string; confirmed: boolean } | null; handoff?: boolean;
  llfg_on?: boolean; layer_on?: boolean; launch_fix?: boolean; window_fix?: boolean;
  not_in_launch?: "wrapped" | "left_out" | null;  // V03c: set up, but Vela is not in the game's launch
  report?: ReportPanel | null;
  npu_extra?: NpuExtraState | null;
  run_secs?: number | null;  // PANELWHY: how long this run has been going
  vk_dlss?: boolean;         // a native Vulkan game on a DLSS-path model (FSR 4): the player picks DLSS in the game's graphics settings
  dx12_choice?: boolean;     // PANELWHY: a DirectX 11 game whose own Steam launch entries offer DirectX 12
};
// 0.8.16: «Report a problem» (py_modules/report.py)
type Pending = { key: string; appid: string; why: string[] };
type ReportPanel = { configured: boolean; rate_left: number; auto_prompt: boolean; pending: Pending | null };
type Preview = { id: string; files: { name: string; bytes: number }[]; zip_bytes: number; status: string;
  report_id: string | null; configured: boolean; rate_left: number; path: string; why: string[] };
type Switched = { launch_options: string | null; resolution?: string | null };
// py_modules/updater.py
type UpdateState = { enabled: boolean; current: string; latest: string | null; available: boolean; checked_at: number | null;
  error: string | null };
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
  applyNpuSr: wrap<[appid: string, mode: string, launch: string | null], { launch_options: string | null; npu_extra: NpuExtraState }>("apply_npu_sr"),
  applyNpuFg: wrap<[appid: string, on: boolean, launch: string | null, mult?: number | null], { launch_options: string | null; npu_extra: NpuExtraState }>("apply_npu_fg"),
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
let llfgFixed = "";   // 0.8.9: Vela LL / FG removed
// V06 / V07 (audit 2026-11-09): everything the panel writes (clicks, one-time fixes, slider steps) goes through ONE queue, so each
// call reads Steam's launch options after the call before it wrote them
const serial = makeSerial();
let launchSeen: string | null = null;  // V03: the game whose Steam launch options went to the backend in this panel opening
let launchKept = "";  // 0.8.15: NPU layer tokens in, VELA_FSR2_ALGO out, our -dx12 out where the game has its own API entries
let layerFixed = "";  // 0.8.13: the any-game layer removed
let windowFixed = ""; // 0.8.15: Steam's window back to the full 1920×1080 (no «Game window» any more)

// ---- Steam -----------------------------------------------------------------------------------------------------------
// a non-Steam shortcut's appid has the top bit set (gamecheck.is_shortcut)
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
      // 0.8.17: only real details count (a callback without strLaunchOptions is not "no options": 0.8.16 took it for "" and
      // the backend wrote its own options over the player's); a slow Steam gets 10 s, then null = not read, nothing changes
      // 0.8.22: a non-Steam shortcut keeps its options in strShortcutLaunchOptions (SetShortcutLaunchOptions writes them)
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

// ---- the status card: src/status.ts (statusOf) ------------------------------------------------------------------------

const SMALL = { fontSize: 12, lineHeight: 1.4, opacity: 0.8 } as const;
const HEAD = { fontSize: 12, fontWeight: 600, opacity: 0.6, textTransform: "uppercase" as const, letterSpacing: 0.4, marginTop: 4 };
const LINE = { fontSize: 12, opacity: 0.75, marginTop: 2, lineHeight: 1.35 } as const;
const Small = ({ children }: { children: any }) => <PanelSectionRow><div style={SMALL}>{children}</div></PanelSectionRow>;

// ---- 0.8.16: «Report a problem»: reason + short text -> the file list -> «Send» (never sent by itself) ----
const appName = (appid: string, fallback?: string) => {
  try {
    return appStore?.GetAppOverviewByAppID?.(Number(appid))?.display_name ?? fallback ?? `App ${appid}`;
  } catch {
    return fallback ?? `App ${appid}`;
  }
};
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
  if (!open && p) {
    const name = appName(p.appid);
    const answer = async (never: boolean) => {
      try { await api.reportDismiss(p.key, never); } catch { /* the next refresh shows it again */ }
      onDone();
    };
    const crashy = p.why.some((w) => w === "gpu_hang" || w === "short_run");
    return (
      <PanelSectionRow>
        <div style={{ borderRadius: 6, padding: "10px 12px", background: "rgba(224,176,64,0.12)", marginTop: 6 }}>
          <div style={{ fontSize: 13, fontWeight: 600 }}>{t("rp.askTitle")}: {name}</div>
          <div style={LINE}>{p.why.map(reportWhy).join(" · ")}</div>
          <div style={{ fontSize: 13, marginTop: 6 }}>{t("rp.ask")}</div>
          <Focusable style={{ display: "flex", flexDirection: "column", marginTop: 6 }} flow-children="vertical">
            <DialogButton style={{ marginBottom: 6 }} onClick={() => start({ appid: p.appid, name, log: p.key }, crashy ? "crash" : "fsr")}>
              {t("rp.askYes")}
            </DialogButton>
            <DialogButton style={{ marginBottom: 6 }} onClick={() => answer(false)}>{t("rp.askNo")}</DialogButton>
            <DialogButton onClick={() => answer(true)}>{t("rp.askNever")}</DialogButton>
          </Focusable>
        </div>
      </PanelSectionRow>
    );
  }
  if (!open) return (
    <PanelSectionRow>
      <DialogButton style={{ marginTop: 8, padding: "6px 12px", fontSize: 13 }}
        onClick={() => start({ appid: game.appid, name: game.name, log: null }, "crash")}>{t("rp.button")}</DialogButton>
    </PanelSectionRow>
  );
  const busy = phase === "collecting" || phase === "sending";
  return (<>
    <PanelSectionRow><div style={HEAD}>{t("rp.title")} · {target?.name ?? game.name}</div></PanelSectionRow>
    {phase === "form" || phase === "collecting" ? (<>
      <PanelSectionRow>
        <Focusable style={{ display: "flex", flexDirection: "column" }} flow-children="vertical">
          {REPORT_REASONS.map((r) => (
            <DialogButton key={r} disabled={busy} onClick={() => setReason(r)} style={{ minWidth: 0, padding: "6px 12px",
              textAlign: "left", marginBottom: 4, ...(reason === r ? { background: "#1a9fff", color: "white" } : {}) }}>
              {reason === r ? "✓ " : ""}{t(`rp.reason.${r}` as Key)}
            </DialogButton>
          ))}
        </Focusable>
      </PanelSectionRow>
      <PanelSectionRow>
        <TextField label={t("rp.textLabel")} value={text} disabled={busy}
          onChange={(e: any) => setText(String(e?.target?.value ?? "").slice(0, 500))} />
      </PanelSectionRow>
      <PanelSectionRow>
        <Focusable style={{ display: "flex", gap: 6 }} flow-children="horizontal">
          <DialogButton disabled={busy} onClick={collect}>{phase === "collecting" ? t("rp.collecting") : t("rp.collect")}</DialogButton>
          <DialogButton disabled={busy} onClick={reset}>{t("rp.cancel")}</DialogButton>
        </Focusable>
      </PanelSectionRow>
    </>) : (<>
      {pv && phase !== "done" && (
        <PanelSectionRow>
          <div style={SMALL}>
            <div>{t("rp.files", { n: pv.files.length, kb: Math.max(1, Math.round(pv.zip_bytes / 1024)) })}</div>
            {pv.files.map((f) => <div key={f.name}>• {f.name} · {Math.max(1, Math.round(f.bytes / 1024))} KB</div>)}
          </div>
        </PanelSectionRow>
      )}
      <PanelSectionRow>
        <Focusable style={{ display: "flex", gap: 6 }} flow-children="horizontal">
          {phase !== "done" && pv?.configured && (
            <DialogButton disabled={busy} onClick={send}>{phase === "sending" ? t("rp.sending") : msg ? t("rp.retry") : t("rp.send")}</DialogButton>)}
          <DialogButton disabled={busy} onClick={reset}>{phase === "done" ? "OK" : t("rp.cancel")}</DialogButton>
        </Focusable>
      </PanelSectionRow>
    </>)}
    {msg && <Small>{msg}</Small>}
  </>);
}

// ---- updates: a newer release on GitHub -> «Vela X.Y.Z is available» + Update; Decky installs it after its own confirm ----
type Updates = ReturnType<typeof useUpdates>;
function useUpdates(visible: boolean) {
  const [st, setSt] = useState<UpdateState | null>(null);
  // the in-place answer of «Check now»: null until pressed in this panel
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
    try { setSt(await api.updateEnable(on)); } catch { /* the switch shows the stored value on the next open */ }
  };
  const install = async () => {
    if (phase === "preparing") return;
    setPhase("preparing"); setMsg(null);
    try {
      const p = await api.updatePrepare();
      // Decky's own install-from-URL: it shows its confirm window, checks the sha256, replaces and reloads Vela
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

function UpdateButton({ up }: { up: Updates }) {
  return (
    <DialogButton disabled={up.phase === "preparing"} onClick={up.install}
      style={{ minWidth: 0, padding: "4px 14px", fontSize: 13, width: "auto", flexShrink: 0 }}>
      {up.phase === "preparing" ? t("up.preparing") : t("up.update")}
    </DialogButton>
  );
}
function UpdateOffer({ up }: { up: Updates }) {
  return (<>
    <Focusable style={{ display: "flex", alignItems: "center", gap: 8 }} flow-children="horizontal">
      <div style={{ fontSize: 13, fontWeight: 600, flexGrow: 1 }}>{t("up.available", { v: up.st?.latest ?? "" })}</div>
      <UpdateButton up={up} />
    </Focusable>
    {up.phase === "confirm" && <div style={LINE}>{t("up.confirm")}</div>}
    {up.msg && <div style={LINE}>{up.msg}</div>}
  </>);
}
// the line at the top, after the automatic check found a newer version
function UpdateLine({ up }: { up: Updates }) {
  if (!up.st?.available || !up.st.enabled || up.manual) return null;
  return (
    <PanelSection>
      <PanelSectionRow>
        <div style={{ borderRadius: 6, padding: "8px 12px", background: "rgba(26,159,255,0.14)" }}><UpdateOffer up={up} /></div>
      </PanelSectionRow>
    </PanelSection>
  );
}
// the switch and «Check now» at the bottom; the manual answer shows here
function UpdateSection({ up }: { up: Updates }) {
  const st = up.st;
  let result: any = null;
  if (up.manual === "checking") result = <div style={SMALL}>{t("up.checking")}</div>;
  else if (up.manual === "done") {
    const err = st?.error ? updateError(st.error) : null;
    result = (<>
      {err && <div style={SMALL}>{err}</div>}
      {st?.available ? <UpdateOffer up={up} /> : !err && !up.msg && <div style={SMALL}>{t("up.latest", { v: st?.current ?? "" })}</div>}
      {!st?.available && up.msg && <div style={SMALL}>{up.msg}</div>}
    </>);
  }
  return (
    <PanelSection title={t("up.title")}>
      <PanelSectionRow>
        <ToggleField label={t("up.auto")} description={t("up.autoDesc")} checked={st?.enabled ?? true} disabled={!st}
          onChange={(on: boolean) => up.enable(on)} />
      </PanelSectionRow>
      <PanelSectionRow>
        <DialogButton disabled={up.manual === "checking"} onClick={up.checkNow}
          style={{ padding: "6px 12px", fontSize: 13 }}>{up.manual === "checking" ? t("up.checking") : t("up.checkNow")}</DialogButton>
      </PanelSectionRow>
      {result && <PanelSectionRow>{result}</PanelSectionRow>}
    </PanelSection>
  );
}

function Content() {
  const visible = useQuickAccessVisible();
  const up = useUpdates(visible);
  return (<>
    <UpdateLine up={up} />
    <GameContent visible={visible} />
    <UpdateSection up={up} />
  </>);
}

function GameContent({ visible }: { visible: boolean }) {
  const [game, setGame] = useState(currentApp());
  const [res, setRes] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [gs, setGs] = useState<GameState | null>(null);
  const [gsApp, setGsApp] = useState<string | null>(null);  // V06: the game `gs` is the state of
  const [busy, setBusy] = useState(false);

  const load = async () => {
    const g = currentApp();
    setGame(g);
    if (!g) return;
    const r = await steamResolution(g.appid);
    setRes(r);
    try {
      // V03: Steam's launch options go with the first state of a game per panel opening, so the backend sees when they
      // lost Vela's launcher / tokens (pasted over, reset) and answers launch_fix; later polls send none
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
    launchSeen = null;  // V03: each opening reads Steam's launch options once
    // V16: the next poll starts 1.5 s after the previous one came back (setInterval started one every 1.5 s whether or not the
    // last had answered: with a slow state the calls piled up and clicks waited behind them)
    return makePoll(load, 1500);
  }, [visible]);

  if (!game) return <PanelSection><Small>{t("t.noGame")}</Small></PanelSection>;
  // V06: until the new game's own state has arrived nothing is shown or fixed from the previous game's state (its window_fix /
  // layer_on flags acted on the new appid: Steam's window set to Default or Vela switched off in the wrong game)
  if (!gs || gsApp !== game.appid) return <PanelSection><PanelSectionRow>{err ?? t("t.loading")}</PanelSectionRow></PanelSection>;

  const toast = (e: any) => toaster.toast({ title: NAME, body: e?.message ?? String(e) });
  const s3 = gs.sgsr3;
  const on = !!s3.installed;
  const kind = gs.check.kind;
  const supported = kind !== "none" && !gs.layer_on;
  const model: ModelId | "off" = on ? gs.model : "off";
  const setLaunch = (o: string) => setLaunchOptions(game.appid, o);
  const setOverride = async (r: string | null | undefined) => {
    if (!r) return;
    await SteamClient.Apps.SetAppResolutionOverride(Number(game.appid), r);
    setRes(r);
  };
  const refresh = async () => {
    const r = await steamResolution(game.appid);
    setRes(r);
    setGs(await api.game(game.appid, r, null));
    setGsApp(game.appid);
  };
  // V06: jobs run one after another through the module's queue, not behind the render's `busy` (two fixes scheduled in one render
  // both saw false). A click while something runs is dropped, as before; the one-time fixes are queued (queued = true).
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
  // the one click: the backend sets the files (first time), launch options, the live model and the NPU
  const pick = (m: ModelId | "off", queued = false) => run(async () => {
    const launch = await launchOptions(game.appid);
    const r = await api.applyModel(game.appid, m, launch, res);
    if (typeof r.launch_options === "string" && r.launch_options !== launch) await setLaunch(r.launch_options);
    await setOverride(r.resolution);
  }, queued);
  const pickNpuSr = (mode: "off" | "quality" | "ultra" | "performance") => run(async () => {
    const launch = await launchOptions(game.appid);
    const r = await api.applyNpuSr(game.appid, mode, launch);
    if (typeof r.launch_options === "string" && r.launch_options !== launch) await setLaunch(r.launch_options);
  });
  const toggleNpuFg = (fgOn: boolean, mult?: number) => run(async () => {
    const launch = await launchOptions(game.appid);
    const r = await api.applyNpuFg(game.appid, fgOn, launch, mult ?? null);
    if (typeof r.launch_options === "string" && r.launch_options !== launch) await setLaunch(r.launch_options);
  });

  // ---- silent one-time fixes of what an older Vela left ----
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

  const status = statusOf(gs);
  const speed = ["fsr4", "sgsr2", "static"].includes(kind) ? t(`speed.${kind}` as Key) : null;
  const fsr1 = kind === "none" && !["not_installed", "non_steam"].includes(gs.check.reason ?? "");
  const offered = new Map(gs.models.map((m) => [m.id, m.ok]));
  const why = new Map(gs.models.map((m) => [m.id, m.why])); // "chip_no_fsr4" = the chip, not the build
  const modelButton = (m: ModelId | "off") => {
    const lit = model === m;
    const ok = m === "off" || !!offered.get(m);
    return (
      <DialogButton key={m} disabled={busy || !ok} onClick={() => !lit && pick(m)}
        style={{ minWidth: 0, padding: "8px 12px", textAlign: "left", marginBottom: 6,
          ...(lit ? { background: "#1a9fff", color: "white" } : {}) }}>
        <div style={{ fontSize: 14, fontWeight: 600 }}>{lit ? "✓ " : ""}{m === "off" ? t("off_title") : MODEL_NAME[m]}</div>
        <div style={{ fontSize: 12, opacity: lit ? 0.95 : 0.7, marginTop: 2 }}>{ok ? modelNote(m) : why.get(m) === "chip_no_fsr4" ? t("model.why.chip_no_fsr4") : t("not_in_build")}</div>
      </DialogButton>
    );
  };

  return (
    <PanelSection>
      <PanelSectionRow>
        <div style={{ borderRadius: 6, padding: "10px 12px", background: "rgba(255,255,255,0.06)" }}>
          <div style={{ fontSize: 14, fontWeight: 600, marginBottom: 4 }}>{game.name}</div>
          <div style={{ fontSize: 13 }}><span style={{ color: status.dot }}>●</span> {status.text}</div>
          {status.sub && <div style={LINE}>{status.sub}</div>}
          {status.why && <div style={LINE}>{status.why}</div>}
          {gs.learned && <div style={LINE}>{t("learned.folder", { folder: gs.learned.folder })}</div>}
          {gs.learned && !gs.learned.confirmed && !on && supported && <div style={{ ...LINE, opacity: 1, color: YELLOW }}>{t("learned.confirm")}</div>}
          {on && gs.handoff && <div style={{ ...LINE, opacity: 1, color: YELLOW, marginTop: 6 }}>→ {t("learned.launcherOpen")}</div>}
          {on && gs.hint && <div style={{ ...LINE, opacity: 1, color: YELLOW, marginTop: 6 }}>→ {hintText(gs.hint)}</div>}
          {gs.running && gs.npu_extra?.fg_needs_restart && <div style={{ ...LINE, opacity: 1, color: YELLOW, marginTop: 6 }}>→ {t("npu_extra.fg.topRestart")}</div>}
          {gs.running && gs.npu_extra?.sr_needs_restart && <div style={{ ...LINE, opacity: 1, color: YELLOW, marginTop: 6 }}>→ {t("npu_extra.sr.topRestart")}</div>}
          {fsr1 && <div style={{ ...LINE, marginTop: 6 }}>{t("steam_fsr1")}</div>}
        </div>
      </PanelSectionRow>
      {(supported || (fsr1 && !gs.npu_extra?.sr_ready && !gs.npu_extra?.fg_ready)) && (<>
        <PanelSectionRow><div style={HEAD}>{t("t.sectionModel")}</div></PanelSectionRow>
        <PanelSectionRow>
          <Focusable style={{ display: "flex", flexDirection: "column" }} flow-children="vertical">
            {/* PL4 (owner 2026-11-06): Off first, above the upscalers, for every kind of game */}
            {modelButton("off")}
            {supported && MODEL_IDS.filter((m) => offered.has(m)).map(modelButton)}
          </Focusable>
        </PanelSectionRow>
        {/* VK allow-list: an allow-listed native Vulkan game on FSR 4 (npu.VK_ALLOW) */}
        {on && gs.vk_dlss && <Small>{t("vk.dlss")}</Small>}
        {/* PANELWHY: a DirectX 11 game: the DX12 start only when its own launch entries offer one (DX11FSR: every model runs in DX11) */}
        {gs.check.dx11_only && gs.dx12_choice && !(on && gs.hint?.id === "dx12_choice") && <Small>{t("dx11.dx12Entry")}</Small>}
        {busy && <Small>{t("t.busy")}</Small>}
        {supported && !busy && (model === "off" ? offered.size > 0 && <Small>{t("t.pickHint")}</Small> : speed && <Small>{speed}</Small>)}
      </>)}
      {gs.npu_extra && !["anticheat", "not_installed"].includes(gs.check.reason ?? "") && (<>
        {(gs.npu_extra.fg_layer || gs.npu_extra.fg) && (<>
          <PanelSectionRow><div style={HEAD}>{t("npu_extra.head")}</div></PanelSectionRow>
          <PanelSectionRow>
            <ToggleField
              label={t("npu_extra.fg.label")}
              description={
                !(gs.npu_extra.fg_ready || gs.npu_extra.fg)
                  ? t("npu_extra.fg.needPkg")
                  : gs.running && !gs.npu_extra.fg && gs.npu_extra.fg_live
                    ? t("npu_extra.fg.descLiveOff")
                    : t("npu_extra.fg.desc")
              }
              checked={gs.npu_extra.fg}
              disabled={busy || (!gs.npu_extra.fg_ready && !gs.npu_extra.fg)}
              onChange={(v: boolean) => toggleNpuFg(v)}
            />
          </PanelSectionRow>
          {gs.npu_extra.fg && (
            <PanelSectionRow>
              <Focusable style={{ display: "flex", gap: 6, marginBottom: 4 }} flow-children="horizontal">
                {([2, 3] as const).map((m) => {
                  const cur = (gs.npu_extra!.fg_mult ?? 2) >= 3 ? 3 : 2;
                  const lit = cur === m;
                  return (
                    <DialogButton key={m} disabled={busy} onClick={() => !lit && toggleNpuFg(true, m)}
                      style={{ minWidth: 0, flex: 1, padding: "6px 8px", fontSize: 12, fontWeight: 600,
                        ...(lit ? { background: "#1a9fff", color: "white" } : {}) }}>
                      {lit ? "✓ " : ""}{m === 2 ? t("npu_extra.fg.mult2") : t("npu_extra.fg.mult3")}
                    </DialogButton>
                  );
                })}
              </Focusable>
            </PanelSectionRow>
          )}
          {gs.running && gs.npu_extra.fg_needs_restart && (
            <PanelSectionRow>
              <div style={{ borderRadius: 6, padding: "8px 10px", background: "rgba(224,176,64,0.14)" }}>
                <div style={{ fontSize: 12, fontWeight: 600, color: YELLOW }}>
                  ● {gs.npu_extra.fg ? t("npu_extra.fg.restartOn") : t("npu_extra.fg.restartOff")}
                </div>
                <div style={{ ...LINE, opacity: 0.9 }}>
                  {gs.npu_extra.fg ? t("npu_extra.fg.restartOnSub") : t("npu_extra.fg.restartOffSub")}
                </div>
              </div>
            </PanelSectionRow>
          )}
          {gs.running && gs.npu_extra.fg && !gs.npu_extra.fg_needs_restart && (
            <PanelSectionRow>
              <div style={{ fontSize: 12, color: GREEN }}>
                ● {gs.npu_extra.fg_live
                    ? t("npu_extra.fg.activeLive", { mult: (gs.npu_extra.fg_mult ?? 2) >= 3 ? "3×" : "2×" })
                    : t("npu_extra.fg.active", { mult: (gs.npu_extra.fg_mult ?? 2) >= 3 ? "3×" : "2×" })}
              </div>
            </PanelSectionRow>
          )}
          {!gs.running && gs.npu_extra.fg && (
            <PanelSectionRow>
              <div style={{ fontSize: 12, color: GREEN }}>
                ● {t("npu_extra.fg.onIdle", { mult: (gs.npu_extra.fg_mult ?? 2) >= 3 ? "3×" : "2×" })}
              </div>
            </PanelSectionRow>
          )}
        </>)}
        {(!supported || gs.npu_extra.sr !== "off") && (gs.npu_extra.sr_layer || gs.npu_extra.sr !== "off") && (<>
          <PanelSectionRow><div style={HEAD}>{t("npu_extra.sr.head")}</div></PanelSectionRow>
          <PanelSectionRow>
            <Focusable style={{ display: "flex", flexDirection: "column" }} flow-children="vertical">
              {(["off", "quality", "ultra", "performance"] as const).map((m) => {
                const lit = gs.npu_extra!.sr === m;
                const ok = m === "off" || (m === "ultra" ? !!(gs.npu_extra!.sr_ultra_ready ?? gs.npu_extra!.sr_ready) : !!gs.npu_extra!.sr_ready);
                const title = m === "off" ? t("npu_extra.sr.off")
                  : m === "quality" ? t("npu_extra.sr.quality")
                  : m === "ultra" ? t("npu_extra.sr.ultra")
                  : t("npu_extra.sr.perf");
                const note = m === "off" ? null
                  : m === "quality" ? t("npu_extra.sr.qualityNote")
                  : m === "ultra" ? t("npu_extra.sr.ultraNote")
                  : t("npu_extra.sr.perfNote");
                return (
                  <DialogButton key={m} disabled={busy || !ok} onClick={() => !lit && pickNpuSr(m)}
                    style={{ minWidth: 0, padding: "8px 12px", textAlign: "left", marginBottom: 6,
                      ...(lit ? { background: "#1a9fff", color: "white" } : {}) }}>
                    <div style={{ fontSize: 14, fontWeight: 600 }}>{lit ? "✓ " : ""}{title}</div>
                    {note && <div style={{ fontSize: 12, opacity: lit ? 0.95 : 0.7, marginTop: 2 }}>{note}</div>}
                  </DialogButton>
                );
              })}
            </Focusable>
          </PanelSectionRow>
          {gs.running && gs.npu_extra.sr_needs_restart && (
            <PanelSectionRow>
              <div style={{ borderRadius: 6, padding: "8px 10px", background: "rgba(224,176,64,0.14)" }}>
                <div style={{ fontSize: 12, fontWeight: 600, color: YELLOW }}>
                  ● {gs.npu_extra.sr !== "off" ? t("npu_extra.sr.restartOn") : t("npu_extra.sr.restartOff")}
                </div>
                <div style={{ ...LINE, opacity: 0.9 }}>
                  {gs.npu_extra.sr !== "off" ? t("npu_extra.sr.restartOnSub") : t("npu_extra.sr.restartOffSub")}
                </div>
              </div>
            </PanelSectionRow>
          )}
          {gs.running && gs.npu_extra.sr !== "off" && !gs.npu_extra.sr_needs_restart && (
            <PanelSectionRow>
              <div style={{ fontSize: 12, color: GREEN }}>● {t("npu_extra.sr.active")}</div>
            </PanelSectionRow>
          )}
          {!gs.running && gs.npu_extra.sr !== "off" && (
            <PanelSectionRow>
              <div style={{ fontSize: 12, color: GREEN }}>● {t("npu_extra.sr.onIdle")}</div>
            </PanelSectionRow>
          )}
          <Small>{gs.npu_extra.sr_ready || gs.npu_extra.sr !== "off" ? t("npu_extra.sr.note") : t("npu_extra.sr.needPkg")}</Small>
        </>)}
      </>)}
      <ReportBox game={game} rp={gs.report} onDone={() => { refresh().catch(() => undefined); }} />
    </PanelSection>
  );
}

export default definePlugin(() => {
  // 0.8.16: a run that looked bad -> one toast; the question itself is in the panel (opt-in, nothing is sent alone)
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

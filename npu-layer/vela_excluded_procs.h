#pragma once
// Shared excluded launcher / helper process detector for all Vela Vulkan layers
// (VK_LAYER_VELA_npu, VK_LAYER_VELA_npusr, VK_LAYER_VELA_mlfifg).
// Runner-aware: inspects argv0 (skipping Wine / FEX / bwrap / reaper wrappers)
// and /proc/self/comm (supporting Linux 15-char comm truncation).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>

namespace vela_proc {

inline const char* base_name(const char* s) {
  const char* p = s;
  for (const char* q = s; *q; ++q) {
    if (*q == '/' || *q == '\\') p = q + 1;
  }
  return p;
}

inline bool is_runner_name(const char* name) {
  static const char* const kRun[] = {
    "wine", "wine64", "wine-preloader", "wine64-preloader",
    "fexinterpreter", "fex", "pressure-vessel", "reaper", "srt-bwrap",
    "proton", "python", "python3"
  };
  if (!name || !*name) return false;
  for (const char* r : kRun) {
    if (strcasecmp(name, r) == 0) return true;
  }
  return false;
}

inline bool match_excluded_name(const char* name, bool allowCommTrunc) {
  static const char* const kExcl[] = {
    // CDPR
    "REDprelauncher.exe", "REDlauncher.exe",
    // Larian
    "LariLauncher.exe",
    // Rockstar
    "PlayRDR2.exe", "PlayGTAV.exe", "PlayGTAIV.exe", "PlayRDR.exe",
    "Launcher.exe", "LauncherPatcher.exe", "SocialClubHelper.exe",
    "RockstarService.exe", "RockstarErrorHandler.exe",
    // EA / Origin
    "EADesktop.exe", "EADesktop", "EALauncher.exe", "EAApp.exe",
    "Link2EA.exe", "EABackgroundService.exe", "EACefSubProcess.exe",
    "EALocalHostSvc.exe", "Origin.exe", "OriginWebHelperService.exe",
    "OriginClientService.exe",
    // Ubisoft
    "UbisoftConnect.exe", "UbisoftConnect", "upc.exe", "UplayWebCore.exe",
    "UbisoftGameLauncher.exe", "UbisoftGameLauncher64.exe",
    // 2K / Take-Two
    "2KLauncher.exe", "T2GP.exe", "TakeTwoLauncher.exe",
    // Paradox
    "dowser.exe", "Paradox Launcher.exe", "bootstrapper-v2.exe",
    // Bethesda
    "SkyrimSELauncher.exe", "Fallout4Launcher.exe", "OblivionLauncher.exe",
    "FalloutNVLauncher.exe", "BethesdaNetLauncher.exe",
    // Epic / GOG / Battle.net / MMO / Strategy launchers
    "EpicGamesLauncher.exe", "EpicWebHelper.exe",
    "GalaxyClient.exe", "GalaxyClient Helper.exe", "GalaxyCommunication.exe",
    "Battle.net.exe", "Battle.net", "Battle.net Launcher.exe",
    "ffxivlauncher64.exe", "ffxivboot64.exe",
    "TotalWarLauncher.exe", "CA_Launcher.exe",
    // Embedded browsers, Steam / Wine installers & crash reporters
    "CefSharp.BrowserSubprocess.exe", "QtWebEngineProcess.exe",
    "steamwebhelper", "steamwebhelper.exe", "iscriptevaluator.exe",
    "CrashReportClient.exe", "CrashReportClient",
    "crs-handler.exe", "crs-handler",
    "UnityCrashHandler64.exe", "UnityCrashHandler32.exe",
    "CrashHandler.exe", "BsSndRpt64.exe", "BsSndRpt.exe"
  };
  if (!name || !*name) return false;
  const size_t nlen = strlen(name);
  for (const char* x : kExcl) {
    if (strcasecmp(name, x) == 0) return true;
    if (allowCommTrunc && nlen == 15) {
      const size_t xlen = strlen(x);
      if (xlen > 15 && strncasecmp(name, x, 15) == 0) return true;
    }
  }
  return false;
}

// Returns true if the current process is a known 2D launcher / helper / crash handler.
// Pass an optional layer-specific force-enable env var name (e.g. "VELA_NPU_FORCE_ENABLE").
inline bool is_excluded_process(const char* forceEnv = nullptr) {
  if (forceEnv) {
    const char* f = getenv(forceEnv);
    if (f && strcmp(f, "1") == 0) return false;
  }
  if (const char* f = getenv("VELA_FORCE_ENABLE")) {
    if (strcmp(f, "1") == 0) return false;
  }
  char buf[4096];
  if (FILE* f = fopen("/proc/self/cmdline", "rb")) {
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = '\0';
    if (n > 0) {
      const char* tok0 = buf;
      const char* bn0 = base_name(tok0);
      if (match_excluded_name(bn0, false)) return true;
      if (is_runner_name(bn0)) {
        size_t pos = strlen(tok0) + 1;
        while (pos < n) {
          const char* tok = buf + pos;
          size_t len = strlen(tok);
          pos += len + 1;
          if (!len || tok[0] == '-' || strchr(tok, '=')) continue;
          const char* bn = base_name(tok);
          if (is_runner_name(bn)) continue;
          if (match_excluded_name(bn, false)) return true;
          break;
        }
      }
    }
  }
  if (FILE* f = fopen("/proc/self/comm", "r")) {
    char comm[64] = {};
    if (fgets(comm, sizeof(comm), f)) {
      size_t l = strlen(comm);
      while (l && (comm[l - 1] == '\n' || comm[l - 1] == '\r')) comm[--l] = '\0';
      if (match_excluded_name(comm, true)) {
        fclose(f);
        return true;
      }
    }
    fclose(f);
  }
  return false;
}

}  // namespace vela_proc

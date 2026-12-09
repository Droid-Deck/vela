// SPDX-License-Identifier: GPL-3.0-or-later WITH AdditionRef-Vela-Qualcomm-QNN-linking-exception
#pragma once

#include <cerrno>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

#ifdef __ANDROID__
inline constexpr bool kAndroidBuild = true;
#else
inline constexpr bool kAndroidBuild = false;
#endif

inline bool validAlloc(std::string_view name, bool android) {
    return name == "auto" || name == "rpcmem" || name == "vk" || name == "memfd" ||
           (android && name == "ahb");
}

inline bool heapUnavailable(int error) {
    return error == EACCES || error == ENOENT;
}

static const struct { const char* n; uint32_t v; } kCorner[] = {{"max", DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER},
  {"turbo_l3", DCVS_VOLTAGE_VCORNER_TURBO_L3}, {"turbo_l2", DCVS_VOLTAGE_VCORNER_TURBO_L2}, {"turbo_plus", DCVS_VOLTAGE_VCORNER_TURBO_PLUS},
  {"turbo", DCVS_VOLTAGE_VCORNER_TURBO}, {"nom_plus", DCVS_VOLTAGE_VCORNER_NOM_PLUS}, {"nom", DCVS_VOLTAGE_VCORNER_NOM}, {"svs_plus", DCVS_VOLTAGE_VCORNER_SVS_PLUS},
  {"svs", DCVS_VOLTAGE_VCORNER_SVS}, {"svs2", DCVS_VOLTAGE_VCORNER_SVS2}, {"dcvs", DCVS_VOLTAGE_CORNER_DISABLE}};
// HMX_V2 takes the "expanded" corners (QnnHtpPerfInfrastructure_ExpVoltageCorner_t). The --power-corner names map to them as HAP does
// (svs2 = LOW_SVS, svs_plus = SVS_L1, nom_plus = NOM_L1, turbo_plus = TUR_L1); the expanded names themselves are accepted too.
static const struct { const char* n; uint32_t v; } kExpCorner[] = {{"max", DCVS_EXP_VCORNER_MAX}, {"turbo_plus", DCVS_EXP_VCORNER_TUR_L1}, {"turbo", DCVS_EXP_VCORNER_TUR},
  {"nom_plus", DCVS_EXP_VCORNER_NOM_L1}, {"nom", DCVS_EXP_VCORNER_NOM}, {"svs_plus", DCVS_EXP_VCORNER_SVS_L1}, {"svs", DCVS_EXP_VCORNER_SVS}, {"svs2", DCVS_EXP_VCORNER_LOW_SVS},
  {"min", DCVS_EXP_VCORNER_MIN}, {"low_svs_d2", DCVS_EXP_VCORNER_LOW_SVS_D2}, {"low_svs_d1", DCVS_EXP_VCORNER_LOW_SVS_D1}, {"low_svs", DCVS_EXP_VCORNER_LOW_SVS},
  {"low_svs_l0", DCVS_EXP_VCORNER_LOW_SVS_L0}, {"svs_l0", DCVS_EXP_VCORNER_SVS_L0}, {"svs_l1", DCVS_EXP_VCORNER_SVS_L1}, {"svs_l2", DCVS_EXP_VCORNER_SVS_L2},
  {"nom_l1", DCVS_EXP_VCORNER_NOM_L1}, {"nom_l2", DCVS_EXP_VCORNER_NOM_L2}, {"tur", DCVS_EXP_VCORNER_TUR}, {"tur_l1", DCVS_EXP_VCORNER_TUR_L1},
  {"tur_l2", DCVS_EXP_VCORNER_TUR_L2}, {"tur_l3", DCVS_EXP_VCORNER_TUR_L3}};
static const struct { const char* n; uint32_t v; } kMode[] = {{"perf", QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE}, {"duty", QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_DUTY_CYCLE_MODE},
  {"updown", QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN}, {"uponly", QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_ONLY_UP},
  {"saver", QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE}, {"saver_aggr", QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_AGGRESSIVE_MODE}};
enum { HMX_OFF = -1, HMX_DEFAULT = -2 };   // off: no HMX_V2 config at all (package 15); default: hmxPickDefault 1 (HMX scales with the DCVS corner)
struct PowerSet { uint32_t core, bus, coreMin, busMin; int sleep; uint32_t sleepLat; int dcvs; uint32_t mode; bool modePinned = false; int hmx; int hmxLow;
  int gov; int govAuto; uint32_t govMin; int govDown, govUp, govQ, govRails, govFloor; };   // R4/auto governor: on, auto occupancy/boost mode, lowest corner, margins (us), gap percentile, 0 core / 1 core+bus, floor us (0 = auto)

inline const char* cName(uint32_t v) { for (auto& t : kCorner) if (t.v == v) return t.n; return "?"; }

// Parses the control file text into o (missing keys = start values). Returns "" when valid, else the reason.
inline std::string parsePower(const std::string& txt, const PowerSet& defaults, PowerSet& o) {
  PowerSet s = defaults; bool seen[18] = {}; static const char* K[] = {"core", "bus", "coremin", "busmin", "sleep", "sleeplat", "dcvs", "mode", "hmx", "hmxperf",
    "gov", "govmin", "govdown", "govup", "govq", "govrails", "govfloor", "preset"};
  size_t i = 0, n = txt.size();
  while (i < n) {
    if (txt[i] == '#') { while (i < n && txt[i] != '\n') i++; continue; }
    if (isspace((unsigned char)txt[i])) { i++; continue; }
    size_t j = i; while (j < n && !isspace((unsigned char)txt[j]) && txt[j] != '#') j++;
    std::string tok = txt.substr(i, j - i); i = j; size_t eq = tok.find('=');
    if (eq == std::string::npos || eq == 0) return "token '" + tok.substr(0, 40) + "' is not key=value";
    std::string k = tok.substr(0, eq), v = tok.substr(eq + 1); int ki = -1; for (int q = 0; q < 18; q++) if (k == K[q]) ki = q;
    if (ki < 0) return "unknown key '" + k.substr(0, 40) + "'";
    if (seen[ki]) return "key '" + k + "' given twice"; seen[ki] = true;
    if (ki == 17) {
      if (v == "auto") { s.core = s.coreMin = s.bus = s.busMin = DCVS_VOLTAGE_VCORNER_TURBO; s.sleep = 1; s.sleepLat = 1000; s.dcvs = 0; s.gov = 1; s.govAuto = 1; s.govMin = DCVS_VOLTAGE_VCORNER_SVS; s.govRails = 1; }
      else if (v == "eco") { s.core = s.coreMin = s.bus = s.busMin = DCVS_VOLTAGE_VCORNER_TURBO; s.sleep = 1; s.sleepLat = 1000; s.dcvs = 0; s.gov = 1; s.govAuto = 0; s.govMin = DCVS_VOLTAGE_VCORNER_SVS; s.govRails = 1; s.govDown = 300; }
      else if (v == "perf") { s.core = s.coreMin = DCVS_VOLTAGE_VCORNER_TURBO; s.bus = s.busMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER; s.sleep = 0; s.dcvs = 0; s.gov = 0; s.govAuto = 0; }
      else if (v == "max" || v == "burst") { s.core = s.coreMin = s.bus = s.busMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER; s.sleep = 0; s.dcvs = 0; s.gov = 0; s.govAuto = 0; }
      else return "preset=" + v.substr(0, 40) + ": must be auto, eco, perf or max";
    }
    else if (ki <= 3) { bool ok = false; uint32_t cv = 0; for (auto& t : kCorner) if (v == t.n) { ok = true; cv = t.v; } if (!ok) return k + "=" + v.substr(0, 40) + ": not a corner (max turbo_plus turbo nom_plus nom svs_plus svs svs2 dcvs)";
      if (ki == 0) s.core = cv; else if (ki == 1) s.bus = cv; else if (ki == 2) s.coreMin = cv; else s.busMin = cv; }
    else if (ki == 4 || ki == 6) { if (v != "0" && v != "1") return k + "=" + v.substr(0, 40) + ": must be 0 or 1"; (ki == 4 ? s.sleep : s.dcvs) = v[0] - '0'; }
    else if (ki == 5) { if (v.empty() || v.size() > 5 || v.find_first_not_of("0123456789") != std::string::npos) return "sleeplat=" + v.substr(0, 40) + ": must be 1..65535 (us)";
      unsigned long u = strtoul(v.c_str(), nullptr, 10); if (u < 1 || u > 65535) return "sleeplat=" + v + ": must be 1..65535 (us)"; s.sleepLat = (uint32_t)u; }
    else if (ki == 7) { bool ok = false; for (auto& t : kMode) if (v == t.n) { ok = true; s.mode = t.v; } if (!ok) return "mode=" + v.substr(0, 40) + ": must be perf, duty, updown, uponly, saver or saver_aggr"; }
    else if (ki == 8) { if (v == "off") s.hmx = HMX_OFF; else if (v == "default") s.hmx = HMX_DEFAULT;
      else { bool ok = false; for (auto& t : kExpCorner) if (v == t.n) { ok = true; s.hmx = (int)t.v; } if (!ok) return "hmx=" + v.substr(0, 40) + ": not a corner name, default or off"; } }
    else if (ki == 9) { if (v != "high" && v != "low") return "hmxperf=" + v.substr(0, 40) + ": must be high or low"; s.hmxLow = v == "low"; }
    else if (ki == 10) { if (v != "0" && v != "1") return "gov=" + v.substr(0, 40) + ": must be 0 or 1"; s.gov = v[0] - '0'; }
    else if (ki == 11) { bool ok = false; for (auto& t : kCorner) if (v == t.n && t.v >= DCVS_VOLTAGE_VCORNER_SVS && t.v != DCVS_VOLTAGE_CORNER_DISABLE) { ok = true; s.govMin = t.v; }
      if (!ok) return "govmin=" + v.substr(0, 40) + ": must be svs, svs_plus, nom, nom_plus, turbo, turbo_plus or max (never below svs)"; }
    else if (ki == 15) { if (v != "core" && v != "both") return "govrails=" + v.substr(0, 40) + ": must be core or both"; s.govRails = v == "both"; }
    else { if (v.empty() || v.size() > 5 || v.find_first_not_of("0123456789") != std::string::npos) return k + "=" + v.substr(0, 40) + ": must be a number";
      const int u = atoi(v.c_str()); if (ki == 14) { if (u < 1 || u > 50) return "govq=" + v + ": must be 1..50"; s.govQ = u; }
      else if (u > 50000) return k + "=" + v + ": must be 0..50000 (us)"; else if (ki == 12) s.govDown = u; else if (ki == 13) s.govUp = u; else s.govFloor = u; }
  }
  // follow-ups of the given keys: a min not given = its target; DCVS on when a rail has no corner vote (dcvs), unless dcvs= says so
  const uint32_t DIS = DCVS_VOLTAGE_CORNER_DISABLE;
  if (!seen[2]) s.coreMin = s.core; if (!seen[3]) s.busMin = s.bus;
  if ((s.core == DIS) != (s.coreMin == DIS)) return "core and coremin: dcvs (no corner vote) must be on both or neither";
  if ((s.bus == DIS) != (s.busMin == DIS)) return "bus and busmin: dcvs (no corner vote) must be on both or neither";
  if (s.core != DIS && s.coreMin > s.core) return std::string("coremin ") + cName(s.coreMin) + " is above core " + cName(s.core);
  if (s.bus != DIS && s.busMin > s.bus) return std::string("busmin ") + cName(s.busMin) + " is above bus " + cName(s.bus);
  const bool anyDis = s.core == DIS || s.bus == DIS;
  if (!seen[6]) s.dcvs = (anyDis || defaults.dcvs) ? 1 : 0; else if (anyDis && !s.dcvs) return "dcvs=0 with a rail at dcvs (no corner vote): nothing would set its clock";
  if (!seen[7]) { s.mode = s.dcvs ? QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN : QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE; s.modePinned = false; }
  else s.modePinned = true;
  if (seen[9] && s.hmx < 0) return "hmxperf needs hmx=<corner>";
  if (!seen[17] && seen[0]) s.govAuto = 0;
  if (s.gov && (s.core == DIS || s.dcvs)) { if (seen[10]) return "gov=1 needs a core corner and dcvs=0 (the governor pins the corner itself)"; s.gov = 0; }   // gov from the start values: off for such a file
  if (!s.gov) s.govAuto = 0;
  o = s; return ""; }

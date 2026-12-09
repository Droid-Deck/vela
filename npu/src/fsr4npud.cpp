// SPDX-License-Identifier: GPL-3.0-or-later WITH AdditionRef-Vela-Qualcomm-QNN-linking-exception
// Copyright (C) 2026 the Vela author
//
// This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License
// as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
// warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License along with this program (the file LICENSE at the top
// of the Vela repository). If not, see <https://www.gnu.org/licenses/>.
//
// Additional permission under GNU GPL version 3 section 7
//
// If you modify this Program, or any covered work, by linking or combining it with the Qualcomm AI Engine Direct (QNN)
// runtime libraries or the Qualcomm AI Engine Direct SDK header files (or a modified version of them), containing parts
// covered by the terms of the Qualcomm AI Stack License, the licensors of this Program grant you additional permission to
// convey the resulting work. This includes loading those libraries at run time (for example with dlopen()).
//
// fsr4npud: native aarch64 NPU helper daemon for the FSR 4 networks (Hexagon HTP). Runs as vela-npu.service (systemd Type=notify).
// One process serves every graph, so all of them share one cDSP fastrpc session (the cDSP has only 7). It listens on one abstract
// AF_UNIX SOCK_SEQPACKET socket per graph (protocol: fsr4npu_proto.h). Clients pass dma-buf fds (or ask the daemon to allocate one
// shared buffer), the daemon registers them with QNN as QNN_HTP_MEM_SHARED_BUFFER (the zero-copy path) and runs QnnGraph_execute per
// frame request, one at a time.
// Graph life cycle: every socket exists from the start. HELLO and ALLOC answer from the sizes in the graph file (no context needed), so
// connecting never waits for a load. The first client starts QnnContext_createFromBinary on the loader thread; the client's mem handles
// are registered and its kick is read when the load ends, so until then it sees a slow execute and its frames run on the GPU network. A
// graph without a client stays loaded for --graph-idle-ms, at most --max-loaded stay loaded (least recently used goes first), and a
// graph with a client is never unloaded. A bad or missing file fails only its own socket and is tried again after --graph-retry-ms.
// Features: --alloc auto (rpcmem on the kernel system dma-heap, else a Vulkan-exported buffer); a CDSP power vote held only
// while a client is connected; a soft and a hard execute timeout (a slow execute drops that client, only a stuck one restarts
// the daemon); ping-pong input and output slots (ALLOC F_PINGPONG / F_PINGPONG_OUT; kick bit 32 / 33, RUN v[0] bit 0 / 1);
// clean SIGTERM; --allow-gid; a listener health check.
// --backend stub: no QNN, no fastrpc; copies the input tensor into every output (exercises the full IPC/fence/dma-buf path
// without root). A stub graph file is one line: stub BYTES NOUT [EXEC_DELAY_US] [LOAD_MS]. Allocation in stub mode uses the daemon's
// own Turnip device (exportable dma-buf), in qnn mode rpcmem; --alloc memfd is for IPC tests on a machine without dma-bufs.
// Usage: fsr4npud --graphs a,b,c --graph-dir DIR [--socket-prefix fsr4npud_] [--max-loaded 3] [--graph-idle-ms 120000] [--graph-retry-ms 10000]
//                 [--load-hard-timeout-ms 20000]            (or one graph, loaded at the start: --name N --ctx lite_x.bin)
//                 [--backend stub|qnn] [--alloc auto|rpcmem|vk|memfd] [--exec-timeout-ms 2000]
//                 [--exec-hard-timeout-ms 10000] [--power-grace-ms 2000] [--power-corner turbo] [--stub-bytes 8294400] [--stub-nout 1]
//                 [--stub-delay-us 0] [--stub-load-ms 0] [--max-clients 4] [--allow-uid U]... [--exit-after-clients K] [--max-seconds S] [--qnn-log L]
//                 [--power-live PATH|off] [--power-stats-jobs N] [--graph-set auto|released|low] [--auto-chip-dir]
// Governor: the daemon steps the core corner by the measured slack between the start corner (--power-corner, default turbo) and
// svs_plus (see "R4 governor" below). FSR4NPUD_POWER_GOV=0 or the control-file key gov=0: the fixed vote of package 15.
// Control-file keys: gov=0|1 govmin=<corner >= svs_plus> govdown=<us> govup=<us> govq=<1..50> govrails=core|both govfloor=<us, 0 = auto>.
// PACKAGE 16: the core power corner follows the frame chain's slack (governor, on by default; FSR4NPUD_POWER_GOV=0 turns it off).
// For tests the power vote can be changed while a client runs, through a control file (env FSR4NPUD_POWER_LIVE or
// --power-live <absolute path>; off by default). Keys: core= bus= coremin= busmin= (voltage corners, the
// --power-corner names), sleep=0|1, sleeplat=<us>, dcvs=0|1, mode=perf|duty|updown|uponly|saver|saver_aggr, hmx=<corner>|default|off,
// hmxperf=high|low. Missing keys = the start values (--power-corner, sleep disabled, latency 40, no HMX vote = package 15).
// The file is stat()ed at most every 200 ms; a change re-sends the vote while voted ON and logs "power_vote LIVE ...". A bad
// file is ignored (one "power_live BAD" line) and the settings stay. Every --power-stats-jobs executes (and at each change) a
// "power_win" line gives the execute times of that window next to the settings it ran with. See NPUPWR/NOTES.md.
#define _GNU_SOURCE 1
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#ifdef FSR4NPUD_CLEAN_QNN_ABI
#include "qnn_abi_minimal.h"
#else
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpContext.h"
#include "HTP/QnnHtpPerfInfrastructure.h"
#include "HTP/QnnHtpMem.h"
#endif
#ifdef FSR4NPUD_AS_LIBRARY
#include "fsr4npud_lib.h"
#endif
extern "C" {
#include "fsr4npu_proto.h"
}
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <cctype>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <dlfcn.h>
#ifdef __ANDROID__
#include <android/hardware_buffer.h>
#include <android/log.h>
#include <linux/memfd.h>
#elif !defined(FSR4NPUD_AS_LIBRARY)
#include <execinfo.h>
#include <sys/wait.h>
#endif
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/futex.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/inotify.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#include "fsr4npud_options.h"
#include "vwp2_index.h"
using namespace std;

static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static double T0;
static string optDiagDir, optPowerModeFile;
static std::mutex gDiagMu;
static deque<string> gDiagRing;
static size_t gDiagRingBytes = 0;
static constexpr size_t kDiagRingCap = 65536;
static double gDiagLastLogFlushMs = 0.0, gDiagLastStatusMs = 0.0;
static string gDiagLastErr;
static std::atomic<int> gConsecQnnErr{0};
static uint64_t gTotalJobs = 0, gTotalErrors = 0, gSoftTotal = 0;
static string gPowerModeName = "auto";
static void diagSetLastErr(const string& e) { std::lock_guard<std::mutex> l(gDiagMu); gDiagLastErr = e; }
static bool diagWriteAtomic(const string& path, const char* data, size_t len) {
  char tmp[512];
  snprintf(tmp, sizeof tmp, "%s.tmp.%ld", path.c_str(), (long)getpid());
  int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) return false;
  (void)fchmod(fd, 0644);
  size_t off = 0; bool ok = true;
  while (off < len) {
    ssize_t w = write(fd, data + off, len - off);
    if (w < 0) { if (errno == EINTR) continue; ok = false; break; }
    off += (size_t)w;
  }
  close(fd);
  if (!ok || rename(tmp, path.c_str()) != 0) { unlink(tmp); return false; }
  return true;
}
static void diagFlushLog(bool force = false) {
  if (optDiagDir.empty()) return;
  string snap;
  {
    std::lock_guard<std::mutex> l(gDiagMu);
    const double tn = now_ms();
    if (!force && tn - gDiagLastLogFlushMs < 2000.0) return;
    gDiagLastLogFlushMs = tn;
    snap.reserve(gDiagRingBytes + 64);
    for (const string& ln : gDiagRing) snap += ln;
  }
  diagWriteAtomic(optDiagDir + "/daemon.log", snap.data(), snap.size());
}
static void logf(const char* fmt, ...) {
  char msg[1024];
  va_list a; va_start(a, fmt); vsnprintf(msg, sizeof msg, fmt, a); va_end(a);
  char line[1088];
  int n = snprintf(line, sizeof line, "[%9.3f] %s\n", (now_ms() - T0) / 1e3, msg);
  if (n < 0) return;
  size_t len = (size_t)min(n, (int)sizeof(line) - 1);
#ifdef __ANDROID__
  __android_log_write(ANDROID_LOG_INFO, "fsr4npud", line);
#else
  fwrite(line, 1, len, stderr);
#endif
  {
    std::lock_guard<std::mutex> l(gDiagMu);
    gDiagRing.emplace_back(line, len);
    gDiagRingBytes += len;
    while (gDiagRingBytes > kDiagRingCap && gDiagRing.size() > 1) {
      gDiagRingBytes -= gDiagRing.front().size();
      gDiagRing.pop_front();
    }
  }
}
static void demoteToSchedOther() {
  struct sched_param sp{};
  sp.sched_priority = 0;
  (void)sched_setscheduler(0, SCHED_OTHER, &sp);
}
static uint64_t fnv64(const uint8_t* p, size_t n) { uint64_t h = 1469598103934665603ULL; for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; } return h; }
#ifdef FSR4NPUD_AS_LIBRARY
static void sdNotify(const char*) {}   // never notify the host process's supervisor
static std::atomic<bool> gStop{false};
#else
static void sdNotify(const char* msg) {   // systemd Type=notify, no libsystemd dependency
  const char* e = getenv("NOTIFY_SOCKET"); if (!e || !*e || (e[0] != '/' && e[0] != '@')) return;
  int s = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0); if (s < 0) return;
  sockaddr_un a{}; a.sun_family = AF_UNIX; size_t n = strlen(e); if (n >= sizeof a.sun_path) { close(s); return; }
  memcpy(a.sun_path, e, n); if (a.sun_path[0] == '@') a.sun_path[0] = 0;
  if (sendto(s, msg, strlen(msg), MSG_NOSIGNAL, (sockaddr*)&a, (socklen_t)(offsetof(sockaddr_un, sun_path) + n)) < 0) {}
  close(s); }
static volatile sig_atomic_t gStop = 0;
#ifdef __ANDROID__
static volatile sig_atomic_t gSignalWakeFd = -1;
#endif
static void onSig(int) {
  gStop = 1;
#ifdef __ANDROID__
  const int saved = errno;
  const int fd = gSignalWakeFd;
  const uint64_t one = 1;
  if (fd >= 0 && write(fd, &one, sizeof one) < 0) {}
  errno = saved;
#endif
}
#endif

// ---------------- options
static string optName = FSR4NPU_DEFAULT_NAME, optBackend = "stub", optCtx;
static uint64_t optStubBytes = 8294400; static int optStubNout = 1, optStubDelayUs = 0, optStubLoadMs = 0, optMaxClients = 4, optExitAfter = 0, optMaxSec = 0, optQnnLog = 0;
static vector<uid_t> allowUid; static vector<gid_t> allowGid;
// 3 loaded graphs: a game uses the Performance and Ultra Performance graphs of one output size and may pass through a second size.
static string optGraphs, optGraphDir, optSocketPrefix = "fsr4npud_"; static int optMaxLoaded = 3, optGraphIdleMs = 120000, optGraphRetryMs = 10000, optLoadHardMs = 20000; static bool optAutoChipDir = false;
static string optWpackDir, optCacheDir, optCompilerBin; static int optCompileTimeoutMs = 30000;
static std::unordered_map<std::string, Vwp2EntryInfo> gWpackMap;
static bool gUseLow4 = false;
static std::mutex gCompileMu;
// --alloc vk|rpcmem. Without /dev/dma_heap, rpcmem is FASTRPC_IOCTL_ALLOC_DMA_BUFF: the dma-buf's release
// (fastrpc_release -> fastrpc_buf_free) dereferences buf->fl->cctx, and buf->fl is freed with the fastrpc session -> a client
// or GPU import outliving the daemon's session is a use-after-free (seen as a kernel Oops). vk = a Turnip-exported
// dma-buf (msm GEM), mapped into the DSP by QNN's SHARED_BUFFER registration: its lifetime no longer depends on fastrpc.
// Default auto = rpcmem when /dev/dma_heap/system is openable (libcdsprpc then allocates from the kernel system dma-heap;
// in testing: deterministic output, 0 of 119 reruns differed, no Oops in 10 teardowns), verified by the dma-buf exporter name; else vk.
static string optAlloc = "auto";
#ifdef __ANDROID__
static bool gAllocAhb = false;
#endif
static bool gAllocVk = false, gAllocReady = true, gMemfd = false; static string gAllocName = "?";
// Hung-HTP watchdog. A QnnGraph_execute blocked in the fastrpc ioctl cannot be cancelled in-process (a graph can wedge the
// DSP session), so on timeout the daemon tells the in-flight client (M_ERROR E_TIMEOUT / done eventfd 2+11), logs, and
// _exits 75; process exit closes the fastrpc fd so the kernel tears the DSP session down, and systemd (Restart=on-failure)
// starts a fresh daemon + QNN context. Clients see E_TIMEOUT/E_DISCONNECTED and fall back.
// Two stages. Soft (--exec-timeout-ms): the in-flight client is told E_TIMEOUT at once (falls back to the GPU); if the
// execute then returns, only that client is dropped (its late result can no longer be matched) and the daemon keeps its
// DSP session (no teardown, no restart). Hard (--exec-hard-timeout-ms): the execute never returned -> _exit 75.
// 3 soft timeouts within 120 s = a sick session -> ordered exit 75 (fresh session via systemd).
static int optExecTimeoutMs = 2000, optExecHardMs = 10000, gExitCode = 0;
static std::atomic<uint64_t> gExecId{0}, gExecTimedOutId{0}; static double gSoftT[3] = {-1e18, -1e18, -1e18}; static int gSoftN = 0;
// Power vote: the --power-corner voltage corner (default turbo 0x80) + DSP sleep disabled only while >= 1 client is connected;
// released --power-grace-ms after the last client left (a layer reconnect on swapchain re-creation does not flap the vote).
static int optPowerGraceMs = 2000; static bool gVoted = false; static double gIdleSince = 0; static double gLastJobDoneMs = 0; static constexpr double kConnIdleVoteMs = 3000.0; static uint32_t gPcid = 0; static bool gPcidValid = false;
static QnnHtpDevice_PerfInfrastructure_t* gPerf = nullptr;
// --power-corner (or env FSR4NPUD_POWER_CORNER; the option wins): the core+bus voltage corner of the ON vote, one of max (0xA0, the vote
// of packages <= 14), turbo_l3, turbo_l2, turbo_plus, turbo, nom_plus, nom, svs_plus, svs, svs2 or dcvs; dcvs = no corner vote (DCVS_VOLTAGE_CORNER_DISABLE),
// DCVS on, mode ADJUST_UP_DOWN (the header has no BALANCED); sleep disabled + latency 40 as for every corner.
// Default turbo, not max: RP6 (SM8550) DRG 1080p FSR 4 +6.5 % fps (HTP 8.92 -> 9.66 ms, GPU keeps a higher clock, less SoC heat), Manor Lords 720p no loss.
static string optPowerCorner = "turbo"; static uint32_t gCornerVal = DCVS_VOLTAGE_VCORNER_TURBO; static bool gCornerDcvs = false;
static bool powerCornerParse(const string& n) {
  static const struct { const char* n; uint32_t v; } T[] = {{"max", DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER},
    {"turbo_l3", DCVS_VOLTAGE_VCORNER_TURBO_L3}, {"turbo_l2", DCVS_VOLTAGE_VCORNER_TURBO_L2}, {"turbo_plus", DCVS_VOLTAGE_VCORNER_TURBO_PLUS},
    {"turbo", DCVS_VOLTAGE_VCORNER_TURBO}, {"nom_plus", DCVS_VOLTAGE_VCORNER_NOM_PLUS}, {"nom", DCVS_VOLTAGE_VCORNER_NOM}, {"svs_plus", DCVS_VOLTAGE_VCORNER_SVS_PLUS},
    {"svs", DCVS_VOLTAGE_VCORNER_SVS}, {"svs2", DCVS_VOLTAGE_VCORNER_SVS2}, {"dcvs", DCVS_VOLTAGE_CORNER_DISABLE}};
  for (auto& t : T) if (n == t.n) { optPowerCorner = n; gCornerVal = t.v; gCornerDcvs = n == "dcvs"; return true; } return false; }

// ---------------- NPUPWR: live power settings (main thread only: the control file is read, and the vote sent, between two executes)
static PowerSet gPS, gPS0; static bool gPSFile = false;   // gPS0 = the start values; gPSFile: gPS came from the control file
static unsigned gPSGen = 0; static unsigned long gPSRc = 0; static bool gPSRcKnown = false; static bool gHmxVoted = false;
static string optPowerLive = ""; static int optPowerStatsJobs = -1;   // package 16: no control file by default; statistics: -1 = 600 with a control file, else off
static const char* eName(int v) { if (v == HMX_OFF) return "off"; if (v == HMX_DEFAULT) return "default"; for (auto& t : kExpCorner) if ((int)t.v == v) return t.n; return "?"; }
static const char* mName(uint32_t v) { for (auto& t : kMode) if (t.v == v) return t.n; return "?"; }
// R4/v19 governor start values (env FSR4NPUD_POWER_GOV, _GOV_DOWN_US, _GOV_UP_US, _GOV_Q, _GOV_RAILS, _GOV_FLOOR_US, _GOV_MIN, _POWER_SLEEP, _POWER_SLEEPLAT)
static int optGov = 1, optGovDownUs = 500, optGovUpUs = 150, optGovQ = 25, optGovRails = 1, optGovFloorUs = 0; static uint32_t optGovMin = DCVS_VOLTAGE_VCORNER_SVS;
static int optPowerSleep = 1; static uint32_t optPowerSleepLat = 1000; static int optHmxSleepUs = 0;
static PowerSet powerDefaults() {   // package-19 defaults: --power-corner (turbo), DSP sleep allowed (1000 us), governor core+bus down to svs
  PowerSet s; s.core = s.bus = s.coreMin = s.busMin = gCornerVal; s.sleep = optPowerSleep; s.sleepLat = optPowerSleepLat; s.dcvs = gCornerDcvs ? 1 : 0;
  s.mode = gCornerDcvs ? QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN : QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE; s.modePinned = false; s.hmx = HMX_OFF; s.hmxLow = 0;
  s.gov = (optGov && !gCornerDcvs) ? 1 : 0; s.govAuto = 0; s.govMin = optGovMin; s.govDown = optGovDownUs; s.govUp = optGovUpUs; s.govQ = optGovQ; s.govRails = optGovRails; s.govFloor = optGovFloorUs; return s; }
static bool psEq(const PowerSet& a, const PowerSet& b) { return a.core == b.core && a.bus == b.bus && a.coreMin == b.coreMin && a.busMin == b.busMin && a.sleep == b.sleep
  && a.sleepLat == b.sleepLat && a.dcvs == b.dcvs && a.mode == b.mode && a.modePinned == b.modePinned && a.hmx == b.hmx && a.hmxLow == b.hmxLow
  && a.gov == b.gov && (!a.gov || (a.govAuto == b.govAuto && a.govMin == b.govMin && a.govDown == b.govDown && a.govUp == b.govUp && a.govQ == b.govQ && a.govRails == b.govRails && a.govFloor == b.govFloor)); }
static string psDesc(const PowerSet& s) {
  char b[480]; char cm[40] = "", bm[40] = "";
  if (s.coreMin != s.core) snprintf(cm, sizeof cm, " (min %s 0x%X)", cName(s.coreMin), s.coreMin);
  if (s.busMin != s.bus) snprintf(bm, sizeof bm, " (min %s 0x%X)", cName(s.busMin), s.busMin);
  snprintf(b, sizeof b, "core %s 0x%X%s bus %s 0x%X%s sleep %d sleeplat %u dcvs %d mode %s hmx %s%s", cName(s.core), s.core, cm, cName(s.bus), s.bus, bm, s.sleep, s.sleepLat, s.dcvs,
           mName(s.mode), eName(s.hmx), s.hmx >= 0 ? (s.hmxLow ? " hmxperf low" : " hmxperf high") : "");
  if (s.gov) { size_t L = strlen(b); snprintf(b + L, sizeof b - L, " gov 1 (%smin %s down %d up %d q %d rails %s floor %d)", s.govAuto ? "auto " : "", cName(s.govMin), s.govDown, s.govUp, s.govQ, s.govRails ? "both" : "core", s.govFloor); }
  return b; }
// ---------------- R4 governor (AUDIT/REPORT3 A1, AUDIT/REPORT4 part 2): the core corner follows the slack. Main thread only.
// On by default (package 16); off with env FSR4NPUD_POWER_GOV=0 or the control-file key gov=0.
// Signal: the idle gap of each job, gap(N) = kick(N+1) read - done(N) written, both on this daemon's clock (onKick / onRun).
// In the layer's exact mode the GPU runs WAIT HTP(N) -> K2(N) -> pre(N+1) -> E1 -> kick(N+1), so
//   gap = (GPU chain K2 + pre, the "floor") + (how long the result lay unused before the GPU asked for it, the "slack").
// A gap at the floor = the GPU waited for the NPU (a lower corner makes the frame longer); a gap above it = free time.
// The daemon cannot see the floor (it is GPU time), so it learns it:
//   - any gap ever seen is an upper bound (ring of the last 20 windows' p10: "low gap");
//   - a step whose exec change shows up in the kick period (down: period grows, up: period shrinks) proves a stall; the gap of
//     the stalled window IS the floor ("learned", kept 120 s);
//   - until then a prior: FSR4NPUD_POWER_GOV_FLOOR_PCT (40) % of the exec time at the top corner, or govfloor=<us>.
// Rules per window (>= 20 jobs and >= 500 ms): slack = gap p<govq> - floor.
//   down one corner: slack - predicted exec growth >= govdown us in 4 windows in a row; the window after the step is checked:
//                    kick period grew by more than max(0.3 ms, half the exec growth) -> back up at once, floor learned, hold-off doubles (2..60 s);
//   up one corner:   floor learned and slack < govup us; or floor not learned and the gap sits at its recent minimum below the
//                    level last seen without a stall -> an "up probe" (period shrinks = it was a stall; else come back down later).
// Limits: never below svs_plus (govmin=), never above the start corner (--power-corner, the package default) or the file's core=.
// One client only (two clients, a pause > 2 s or a new client: top corner, start again). One "power_gov STEP" line per step.
static int optGovLog = 0, optGovFloorPct = 40, optGovWinJobs = 20, optGovWinMs = 500, optGovDownWins = 4;   // the other governor options are defined above powerDefaults()
static const uint32_t kGovLadder[] = {DCVS_VOLTAGE_VCORNER_SVS, DCVS_VOLTAGE_VCORNER_SVS_PLUS, DCVS_VOLTAGE_VCORNER_NOM, DCVS_VOLTAGE_VCORNER_NOM_PLUS, DCVS_VOLTAGE_VCORNER_TURBO,
  DCVS_VOLTAGE_VCORNER_TURBO_PLUS, DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER};
static constexpr int GOV_SVS = 0, GOV_SVS_PLUS = 1, GOV_NOM = 2, GOV_NOM_PLUS = 3, GOV_TURBO = 4, GOV_TURBO_PLUS = 5, GOV_MAX = 6;
enum { GOV_NL = 7, GOV_RING = 20 };
// exec time at ladder[i-1] / exec time at ladder[i]: measured on RP6 SM8550 (v73) and calibrated for v79/v81 with core = bus.
static int effectiveHtpArch();
static const double kGovRatioV73[GOV_NL] = {0, 1.18, 1.15, 1.08, 1.08, 1.04, 1.04};
static const double kGovRatioV79[GOV_NL] = {0, 1.25, 1.20, 1.12, 1.10, 1.05, 1.04};
static inline double govRatio(int k) {
  if (k <= 0 || k >= GOV_NL) return 1.0;
  return (effectiveHtpArch() >= 79) ? kGovRatioV79[k] : kGovRatioV73[k];
}
static int govIdx(uint32_t corner) { for (int i = 0; i < GOV_NL; i++) if (kGovLadder[i] == corner) return i; return -1; }
struct Gov {
  bool active = false; int lo = 0, hi = 0, k = 0, client = -1, skip = 0, okWins = 0, lowN = 0, lowI = 0; double lastKick = 0, lastDone = 0, winT0 = 0;
  vector<double> vG, vP, vH; double H[GOV_NL] = {}, Ht[GOV_NL] = {}, low[GOV_RING] = {};
  double floorEx = 0, floorExT = -1e18;                       // the floor learned at a proven stall
  double verG[GOV_NL] = {}, verT[GOV_NL] = {};                 // per corner: a gap level (window p10) seen without a stall (and when)
  double holdUntil = 0, backoffMs = 2000, lastUpT = -1e18;    // after a failed step down
  double upProbeAt = 0, upBackoffMs = 4000;                   // after an up probe that found no stall
  int probe = 0; double pP = 0, pPm = 0, pH = 0, pG = 0, pGlo = 0;               // -1 / +1: the last step is checked in the next window against these
  int mcDownCnt = 0, spikeCnt = 0; double mcLastT = 0;                          // multi-client Auto-Eco & instant spike guard
  double mcLastDownT = -1e18, mcHoldMs = 4000.0;                                // hysteresis backoff against turbo <-> nom_plus oscillation
  int scDownCnt = 0; double scLastT = 0, scLastDownT = -1e18, scHoldMs = 3000.0; // single-client --power-preset auto occupancy scaling
  bool sleepForcedOff = false; double sleepHoldUntil = 0.0;                     // hysteresis for HTP sleep=0/1 policy
  bool lowFpsCap = false; int workloadLo = 0;                                   // V36 cadence-cap state & per-workload floor
  int emFloor = 0; double emFloorUntil = 0;                                     // avoid re-entering a corner that triggered >14.5 ms spike
  bool thermProbe = false; int thermJobs = 0; double thermPreEx = 0.0, thermSumEx = 0.0, thermCapUntil = 0.0;  // thermal-cap guard (don't fight thermal governor at MAX)
  int hmxSleepTier = 2, hmxMinTier = 0; double hmxMinTierUntil = 0.0, hmxTierHoldUntil = 0.0;                  // 3-tier cadence/multi-client inter-frame HMX sleep (0=500us, 1=4000us, 2=50000us)
  bool hmxWakeProbe = false; int hmxProbeJobs = 0, hmxProbeK = -1; double hmxProbePreEx = 0.0, hmxProbeSumEx = 0.0; // closed-loop wake-penalty guard for tier 0
  unsigned nStep = 0, nWin = 0; };
static Gov gGov;
struct OccSample { double tDone; double exMs; };
static deque<OccSample> gOccWin;
static double gOccSumMs = 0.0;
static uint32_t gOccRecomputeCnt = 0;
static int gLastActiveClients = 0;
static int gGovDeferCnt = 0;
static int gGovLastSleep = -1;
static uint32_t gGovLastBus = 0;
static uint32_t gGovLastMode = UINT32_MAX;
static bool gGovInSrJob = false;
static double gGovSleepRetryAt = 0.0;
static void govReset() {   // new settings, a new ON vote, a new client: top corner, nothing learned
  Gov n; n.nStep = gGov.nStep; n.nWin = gGov.nWin; gGov = n;
  gOccWin.clear(); gOccSumMs = 0.0; gOccRecomputeCnt = 0; gLastActiveClients = 0; gGovDeferCnt = 0; gGovLastSleep = -1; gGovLastBus = 0; gGovLastMode = UINT32_MAX; gGovInSrJob = false; gGovSleepRetryAt = 0.0;
  if (!gPS.gov || gPS.core == DCVS_VOLTAGE_CORNER_DISABLE) return;
  const uint32_t top = (gPS0.core != DCVS_VOLTAGE_CORNER_DISABLE && gPS0.core < gPS.core) ? gPS0.core : gPS.core;   // never above the start corner
  gGov.hi = govIdx(top); if (gGov.hi < 0) return;   // the top is below svs_plus: nothing to steer
  gGov.lo = govIdx(gPS.govMin); if (gGov.lo < 0) gGov.lo = 0; if (gGov.lo > gGov.hi) gGov.lo = gGov.hi;
  gGov.active = true; gGov.k = gGov.hi; }
// The vote actually sent: the control-file settings, with the core corner (rails both: and a smoothed bus corner) replaced by the governor's.
static PowerSet psEff() {
  PowerSet e = gPS; if (!gGov.active) return e;
  e.core = e.coreMin = kGovLadder[gGov.k];
  if (e.bus != DCVS_VOLTAGE_CORNER_DISABLE) {
    if (gPS.govRails) {
      // V36 asymmetric bus rail:
      // - preset=eco or low-FPS (<=45 FPS) cap in auto: bus matches core down to svs_plus/svs for full battery savings.
      // - uncapped / 60 FPS auto: bus = min(TURBO, core + 1 step) so DDR/HTP transfers never starve (k2npw1);
      //   TURBO_PLUS/MAX burst gets full MAX bus bandwidth.
      const bool isEco = !gPS.govAuto && gPS.govDown <= 350;
      const bool matchCore = isEco || (gPS.govAuto && gGov.lowFpsCap);
      uint32_t wantBus = e.core;
      if (e.core >= DCVS_VOLTAGE_VCORNER_TURBO_PLUS) wantBus = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
      else if (!matchCore) {
        if (gPS.govAuto) {
          wantBus = kGovLadder[min(GOV_TURBO, gGov.k + 1)];
        } else {
          if (e.core == DCVS_VOLTAGE_VCORNER_TURBO) wantBus = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
          else if (e.core == DCVS_VOLTAGE_VCORNER_NOM_PLUS) wantBus = DCVS_VOLTAGE_VCORNER_TURBO;
          else if (e.core == DCVS_VOLTAGE_VCORNER_NOM) wantBus = DCVS_VOLTAGE_VCORNER_NOM_PLUS;
        }
      }
      e.bus = e.busMin = wantBus;
    } else if (e.bus < e.core) {
      e.bus = e.busMin = e.core;
    }
  }
  // Allow HTP sleep=1 at 30/40 FPS in Auto/Eco modes (saves 0.4-0.8 W); only force sleep=0 under sustained high occupancy/boost.
  if (gGov.sleepForcedOff) {
    e.sleep = 0;
  }
  // When in relaxed Tier 0 inter-frame sleep (single client, ample frame slack, sleep=1) and the user did not pin mode=,
  // switch DCVS_V3 powerMode to POWER_SAVER_MODE so idle HTP/HMX rails gate aggressively between frames.
  if (!e.modePinned && !e.dcvs) {
    e.mode = (e.sleep && gGov.k <= gGov.hi && gGov.hmxSleepTier == 0)
      ? QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE
      : QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
  }
  return e; }
static void govLogCfg(const char* src);
// stub backend only: the stub's execute delay scales with the effective core corner, so the governor can be tested off-device.
// FSR4NPUD_STUB_CORNER_PCT="turbo=100,nom_plus=106,..." replaces entries of the table (percent of --stub-delay-us).
static constexpr std::array<int, GOV_NL + 1> kStubPct = {160, 135, 112, 106, 100, 96, 92, 200};
static auto gStubPct = kStubPct;   // ladder order (svs..max), then svs2
static int stubCornerPct() { const uint32_t c = psEff().core; const int i = govIdx(c); if (i >= 0) return gStubPct[i];
  return c == DCVS_VOLTAGE_VCORNER_SVS2 ? gStubPct[GOV_NL] : 100; }
// ---------------- NPUPWR: per-window execute statistics with the settings they ran under
static vector<double> gWinEx, gWinSvc; static double gWinT0 = 0; static unsigned gWinN = 0;
static double wall_s() { timespec t; clock_gettime(CLOCK_REALTIME, &t); return t.tv_sec + t.tv_nsec / 1e9; }
static std::atomic<double> gCachedBatW{-1.0};
static std::atomic<int> gHasClients{0};
static double readSysfsDouble(const char* path, double scale) {
  FILE* f = fopen(path, "r"); if (!f) return -1.0;
  long long v = 0; bool ok = (fscanf(f, "%lld", &v) == 1); fclose(f);
  return ok ? (double)v * scale : -1.0;
}
static double readBatteryWatts() {
  double iA = readSysfsDouble("/sys/class/power_supply/battery/current_now", 1e-6);
  double vV = readSysfsDouble("/sys/class/power_supply/battery/voltage_now", 1e-6);
  if (iA != -1.0 && vV > 0.5) return (iA < 0 ? -iA : iA) * vV;
  return readSysfsDouble("/sys/class/power_supply/battery/power_now", 1e-6);
}
static void winFlush(const char* why) {
  if (gWinEx.empty()) { gWinT0 = now_ms(); return; }
  vector<double> e = gWinEx, v = gWinSvc; sort(e.begin(), e.end()); sort(v.begin(), v.end()); double sum = 0; for (double x : e) sum += x; const double dur = (now_ms() - gWinT0) / 1e3;
  char rc[32]; if (gPSRcKnown) snprintf(rc, sizeof rc, "0x%lx", gPSRc); else snprintf(rc, sizeof rc, "n/a");
  char pwr[48] = "";
  double batW = gCachedBatW.load(std::memory_order_relaxed);
  if (batW >= 0.0) snprintf(pwr, sizeof pwr, " | bat %.2f W", batW);
  logf("power_win %u gen %u jobs %zu over %.2f s (%.1f /s) exec mean %.3f p50 %.3f p90 %.3f max %.3f ms service p50 %.3f p90 %.3f ms | %s%s | %s rc %s | end %s | wall %.3f",
       ++gWinN, gPSGen, e.size(), dur, dur > 0 ? e.size() / dur : 0.0, sum / e.size(), e[e.size() / 2], e[e.size() * 9 / 10], e.back(), v.empty() ? 0.0 : v[v.size() / 2], v.empty() ? 0.0 : v[v.size() * 9 / 10],
       psDesc(psEff()).c_str(), pwr, gPSFile ? "file" : "start values", rc, why, wall_s());
  gWinEx.clear(); gWinSvc.clear(); gWinT0 = now_ms(); }
static void winAdd(double ex, double svc) {
  if (optPowerStatsJobs <= 0) return; if (gWinEx.empty() && gWinT0 == 0) gWinT0 = now_ms();
  gWinEx.push_back(ex); gWinSvc.push_back(svc); if ((int)gWinEx.size() >= optPowerStatsJobs) winFlush("window full"); }
static std::atomic<double> gExecStart{0}; static std::atomic<int> gExecSock{-1}, gExecDone{-1}; static std::atomic<uint64_t> gExecSeq{0};
static std::mutex gExecNotifyMu;
static std::mutex gWdMu; static std::condition_variable gWdCv; static std::atomic<bool> gWdActive{false};
static bool gWdQuit = false;   // guarded by gWdMu
static void wdWake(bool active) {
  if (gWdActive.exchange(active, std::memory_order_acq_rel) != active && active) {
    std::lock_guard<std::mutex> lock(gWdMu);
    gWdCv.notify_one();
  }
}

// ---------------- graphs (both backends)
struct Graph {
  string sock, path, key, name = "stub"; int ls = -1; bool keep = false;   // keep: --name mode, loaded at the start and never unloaded
  string wpackPath, wpackEntry; uint64_t wpackTag = 0; bool fromWpack = false;
  enum State { IDLE, LOADING, LOADED, UNLOADING, FAILED } st = IDLE; bool infoReady = false, reload = false, evictRetried = false; double retryAt = 0, lastUse = 0;
  uint32_t nt = 0; uint64_t bytes[FSR4NPU_MAXT] = {}; int stubDelayUs = -1; int pins = 0;   // pins: connected clients
  // valid while LOADED; the loader thread owns them during LOADING and UNLOADING
  Qnn_GraphHandle_t G = nullptr; Qnn_ContextHandle_t CTX = nullptr; QnnSystemContext_Handle_t sc = nullptr; vector<uint8_t> bin; Qnn_Tensor_t T[FSR4NPU_MAXT];
  // ANF graph family (one context holding graphs <name>_p0 .. _p<ng-1>): ng > 1; the phase of a frame picks GP[phase] / TP[phase]. ng == 1: unused.
  int ng = 1; Qnn_GraphHandle_t GP[64] = {}; Qnn_Tensor_t TP[64][2];
};
static vector<Graph*> graphs; static bool isQnn = false;
static bool optLoadConc = true;    // concurrent context load/free without blocking gQnnMu (FSR4NPUD_LOAD_CONCURRENT=0 disables)

// ---------------- QNN state
// gQnnMu serializes per-frame execute / memRegister / memDeRegister / power votes on the main thread;
// gCtxLifeMu serializes background contextCreateFromBinary / contextFree on the loader thread so 100-650 ms
// lazy graph loads (e.g. mlfi_s3_320, anf*s32) never stall active SR+FG frames.
static QNN_INTERFACE_VER_TYPE Q{}; static QNN_SYSTEM_INTERFACE_VER_TYPE S{}; static Qnn_BackendHandle_t BE = nullptr; static Qnn_DeviceHandle_t DV = nullptr;
static std::mutex gQnnMu, gCtxLifeMu;
typedef void (*RInit)(); typedef void (*RDeinit)(); typedef void* (*RAlloc)(int, uint32_t, int); typedef int (*RFd)(void*); typedef void (*RFree)(void*);
typedef int (*RegDma)(int, uint32_t);
#ifdef FSR4NPUD_AS_LIBRARY
static void* gQnnSystemSo = nullptr;
static void* gQnnHtpSo = nullptr;
static void* gRpcSo = nullptr;
static Qnn_LogHandle_t gQnnLog = nullptr;
#endif
static RAlloc rAlloc = nullptr; static RFd rToFd = nullptr; static RFree rFree = nullptr; static RDeinit rDeinit = nullptr; static RegDma rRegDma = nullptr;

static int dtypeBytes(Qnn_DataType_t d) { unsigned x = (unsigned)d & 0xff; int bits = ((x >> 4) & 0xf) * 10 + (x & 0xf); return bits >= 8 ? bits / 8 : 1; }
static uint64_t tensorBytes(const Qnn_Tensor_t& t) { uint64_t n = dtypeBytes(t.v1.dataType); for (uint32_t k = 0; k < t.v1.rank; k++) n *= t.v1.dimensions[k]; return n; }

// ---------------- HTP architecture & capability flags (probed safely once at qnnOpen)
static int gHtpArch = 0;   // 73 (SM8550), 75 (SM8650), 79 (SM8750), 81 (SM8850), 0 = unknown
static bool gHmxV2Auto = false;   // auto-enabled on HTP v75/v79/v81 when HMX_V2 probe succeeds
static bool gHmxV2ProbedOk = false;   // true once HMX_V2 succeeded on gPcid -> safe to batch {&dcvsV3, &hmxV2, nullptr}
static bool gOptRpcLatOk = true, gOptAdaptPollOk = true, gOptAdaptNeedsRpcPoll = true, gOptHmxTmoOk = true;
static uint32_t gLastRpcLat = UINT32_MAX, gLastAdaptPoll = UINT32_MAX, gLastHmxTmo = UINT32_MAX;
static std::atomic<int> gShareResSupport{1};   // QNN_HTP_CONTEXT_CONFIG_OPTION_SHARE_RESOURCES (graceful fallback to nullptr)

static int detectHtpArchSysfs() {
  FILE* f = fopen("/sys/devices/soc0/soc_id", "r");
  if (f) {
    int sid = 0;
    if (fscanf(f, "%d", &sid) == 1) {
      fclose(f);
      if (sid == 519 || sid == 536 || sid == 603) return 73;
      if (sid == 557 || sid == 577 || sid == 657 || sid == 658) return 75;
      if (sid == 618 || sid == 639 || sid == 706) return 79;
      if (sid == 660 || sid == 661) return 81;
    } else fclose(f);
  }
  f = fopen("/proc/device-tree/compatible", "rb");
  if (f) {
    char buf[512]; size_t n = fread(buf, 1, sizeof buf - 1, f); fclose(f); buf[n] = 0;
    for (size_t i = 0; i < n; ) {
      const char* s = buf + i;
      if (!strcmp(s, "qcom,sm8550") || !strcmp(s, "qcom,qcs8550")) return 73;
      if (!strcmp(s, "qcom,sm8650") || !strcmp(s, "qcom,qcs8650") || !strcmp(s, "qcom,sm8650p")) return 75;
      if (!strcmp(s, "qcom,sm8750") || !strcmp(s, "qcom,sun") || !strcmp(s, "qcom,sunp")) return 79;
      if (!strcmp(s, "qcom,sm8850") || !strcmp(s, "qcom,kaanapali") || !strcmp(s, "qcom,canoe") || !strcmp(s, "qcom,canoep")) return 81;
      i += strlen(s) + 1;
    }
  }
  return 0;
}

static int effectiveHtpArch() {
  if (!isQnn) { if (const char* ea = getenv("FSR4NPUD_STUB_HTP_ARCH")) { const int a = atoi(ea); if (a > 0) return a; } }
  if (gHtpArch > 0) return gHtpArch;
  const int a = detectHtpArchSysfs();
  if (a > 0) return a;
  char lnk[256];
  const ssize_t n = readlink("/run/vela-npu/graphs", lnk, sizeof lnk - 1);
  if (n > 0) {
    lnk[n] = 0;
    if (strstr(lnk, "/v79")) return 79;
    if (strstr(lnk, "/v81")) return 81;
  }
  return 0;
}

static QnnHtpPerfInfrastructure_ExpVoltageCorner_t cornerToExp(uint32_t c) {
  switch (c) {
    case DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER: return DCVS_EXP_VCORNER_MAX;
    case DCVS_VOLTAGE_VCORNER_TURBO_L3: return DCVS_EXP_VCORNER_TUR_L3;
    case DCVS_VOLTAGE_VCORNER_TURBO_L2: return DCVS_EXP_VCORNER_TUR_L2;
    case DCVS_VOLTAGE_VCORNER_TURBO_PLUS: return DCVS_EXP_VCORNER_TUR_L1;
    case DCVS_VOLTAGE_VCORNER_TURBO: return DCVS_EXP_VCORNER_TUR;
    case DCVS_VOLTAGE_VCORNER_NOM_PLUS: return DCVS_EXP_VCORNER_NOM_L1;
    case DCVS_VOLTAGE_VCORNER_NOM: return DCVS_EXP_VCORNER_NOM;
    case DCVS_VOLTAGE_VCORNER_SVS_PLUS: return DCVS_EXP_VCORNER_SVS_L1;
    case DCVS_VOLTAGE_VCORNER_SVS: return DCVS_EXP_VCORNER_SVS;
    case DCVS_VOLTAGE_VCORNER_SVS2: return DCVS_EXP_VCORNER_LOW_SVS;
    default: return DCVS_EXP_VCORNER_DISABLE;
  }
}

#define QK(x) do { Qnn_ErrorHandle_t e_ = (x); if (e_ != QNN_SUCCESS) { logf("FAIL %s = 0x%lx", #x, (unsigned long)e_); return false; } } while (0)
static bool qnnOpen() {   // backend, device, power id, rpcmem: the fastrpc session of this process; no graph
  double t0 = now_ms();
  void* hs = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL); void* hb = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL); void* hr = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_GLOBAL);
#ifdef FSR4NPUD_AS_LIBRARY
  gQnnSystemSo = hs; gQnnHtpSo = hb; gRpcSo = hr;
#endif
  if (!hs || !hb || !hr) { const char* err = dlerror(); logf("FAIL dlopen %s", err ? err : "QNN or FastRPC library unavailable"); return false; }
  typedef Qnn_ErrorHandle_t (*SysProv)(const QnnSystemInterface_t***, uint32_t*); typedef Qnn_ErrorHandle_t (*Prov)(const QnnInterface_t***, uint32_t*);
  const QnnSystemInterface_t** sp = nullptr; const QnnInterface_t** ip = nullptr; uint32_t ns = 0, ni = 0;
  auto sysProviders = (SysProv)dlsym(hs, "QnnSystemInterface_getProviders");
  auto providers = (Prov)dlsym(hb, "QnnInterface_getProviders");
  if (!sysProviders || !providers) { logf("FAIL QNN provider symbols missing"); return false; }
  QK(sysProviders(&sp, &ns)); QK(providers(&ip, &ni));
  if (!ns || !ni || !sp || !ip || !sp[0] || !ip[0]) { logf("FAIL no QNN providers"); return false; }
#ifdef FSR4NPUD_CLEAN_QNN_ABI
  const auto& system = sp[0]->systemApiVersion;
  const auto& core = ip[0]->apiVersion.coreApiVersion;
  if (system.major != 1 || system.minor < 11 || core.major != 2 || core.minor < 36) {
    logf("FAIL incompatible QNN providers: core %u.%u, system %u.%u", core.major, core.minor, system.major, system.minor);
    return false;
  }
#endif
  S = sp[0]->QNN_SYSTEM_INTERFACE_VER_NAME; Q = ip[0]->QNN_INTERFACE_VER_NAME;
  Qnn_LogHandle_t lgh = nullptr;
  if (optQnnLog > 0) Q.logCreate([](const char* fmt, QnnLog_Level_t lv, uint64_t, va_list a) { fprintf(stderr, "QNNLOG%d ", (int)lv); vfprintf(stderr, fmt, a); size_t L = strlen(fmt); if (!L || fmt[L - 1] != '\n') fputc('\n', stderr); }, (QnnLog_Level_t)optQnnLog, &lgh);
#ifdef FSR4NPUD_AS_LIBRARY
  gQnnLog = lgh;
#endif
  QK(Q.backendCreate(lgh, nullptr, &BE)); Q.deviceCreate(nullptr, nullptr, &DV);
  // Detect HTP arch from QNN platform info first, fallback to sysfs/device-tree
  gHtpArch = 0;
  if (Q.deviceGetPlatformInfo) {
    const QnnDevice_PlatformInfo_t* pi = nullptr;
    if (Q.deviceGetPlatformInfo(lgh, &pi) == QNN_SUCCESS && pi && pi->version == QNN_DEVICE_PLATFORM_INFO_VERSION_1) {
      for (uint32_t i = 0; i < pi->v1.numHwDevices; i++) {
        if (pi->v1.hwDevices[i].version == QNN_DEVICE_HARDWARE_DEVICE_INFO_VERSION_1 && pi->v1.hwDevices[i].v1.deviceInfoExtension) {
          const auto* ext = (const QnnHtpDevice_DeviceInfoExtension_t*)pi->v1.hwDevices[i].v1.deviceInfoExtension;
          if (ext->devType == QNN_HTP_DEVICE_TYPE_ON_CHIP && ext->onChipDevice.arch != QNN_HTP_DEVICE_ARCH_NONE && ext->onChipDevice.arch != QNN_HTP_DEVICE_ARCH_UNKNOWN) {
            gHtpArch = (int)ext->onChipDevice.arch; break;
          }
        }
      }
      if (Q.deviceFreePlatformInfo) Q.deviceFreePlatformInfo(lgh, pi);
    }
  }
  if (!gHtpArch) gHtpArch = detectHtpArchSysfs();
  if (const char* sr = getenv("FSR4NPUD_SHARE_RESOURCES")) { if (sr[0] == '0') gShareResSupport.store(0); }
  { QnnDevice_Infrastructure_t inf = nullptr;   // create the power config id only; the vote follows the clients (powerVote)
    if (Q.deviceGetInfrastructure(&inf) == QNN_SUCCESS && inf) { gPerf = &((QnnHtpDevice_Infrastructure_t*)inf)->perfInfra; QK(gPerf->createPowerConfigId(0, 0, &gPcid)); gPcidValid = true;
      // Arm auto-HMX_V2 on HTP v75/v79/v81: QNN requires DCVS_V3 params to be set on gPcid BEFORE
      // HMX_V2 (otherwise rc 0x32c9), so powerSendOn() probes HMX_V2 separately once and then
      // batches {&dcvsV3, &hmxV2, nullptr} into a single FastRPC setPowerConfig call.
      const bool allowAutoHmx = !(getenv("FSR4NPUD_HMX_V2") && atoi(getenv("FSR4NPUD_HMX_V2")) == 0);
      gHmxV2Auto = (allowAutoHmx && gHtpArch >= 75);
      if (gHtpArch >= 75) {
        logf("power: HTP v%d auto-HMX_V2 %s (floor >= NOM on v79+, batched after probe)", gHtpArch, gHmxV2Auto ? "armed" : "off");
      }
      logf("power: config id %u (HTP v%d), no vote until a client connects", gPcid, gHtpArch); } else logf("power: no HTP perf infrastructure, no votes"); }
  auto rpcInit = (RInit)dlsym(hr, "rpcmem_init");
  if (rpcInit) rpcInit();
  rAlloc = (RAlloc)dlsym(hr, "rpcmem_alloc"); rToFd = (RFd)dlsym(hr, "rpcmem_to_fd"); rFree = (RFree)dlsym(hr, "rpcmem_free");
  rDeinit = (RDeinit)dlsym(hr, "rpcmem_deinit"); rRegDma = (RegDma)dlsym(hr, "remote_register_dma_handle");
  logf("backend open %.1f ms; rpcmem alloc %p to_fd %p free %p remote_register_dma_handle %p", now_ms() - t0, (void*)rAlloc, (void*)rToFd, (void*)rFree, (void*)rRegDma);
#ifdef __ANDROID__
  if (optAlloc == "auto" || optAlloc == "ahb") return true;
#endif
  return rAlloc && rToFd;
}
// What a graph file says, with no context and no DSP. sc stays alive with T[]: their dimensions point into it.
struct Parsed { int ng = 1; string names[64]; Qnn_Tensor_t TP[64][2]; vector<uint8_t> bin; QnnSystemContext_Handle_t sc = nullptr; Qnn_Tensor_t T[FSR4NPU_MAXT]; uint32_t nt = 0; uint64_t bytes[FSR4NPU_MAXT] = {}; string name; int stubDelayUs = -1, stubLoadMs = 0; };
static bool parseStub(const Graph* g, Parsed& o) {
  unsigned long long b = optStubBytes; int nout = optStubNout; o.stubLoadMs = optStubLoadMs; o.name = g->name;
  if (!g->path.empty()) { FILE* f = fopen(g->path.c_str(), "r"); if (!f) { logf("FAIL cannot open graph file %s", g->path.c_str()); return false; }
    int n = fscanf(f, "stub %llu %d %d %d", &b, &nout, &o.stubDelayUs, &o.stubLoadMs); fclose(f); if (n < 2) { logf("FAIL %s is not a stub graph file", g->path.c_str()); return false; } }
  if (nout < 1 || nout > FSR4NPU_MAXT - 1) return false;
  o.nt = 1 + nout; for (uint32_t k = 0; k < o.nt; k++) o.bytes[k] = b; return true; }
static bool parseGraph(const Graph* g, Parsed& o) {
  if (!isQnn) return parseStub(g, o);
  FILE* f = fopen(g->path.c_str(), "rb"); if (!f) { logf("FAIL cannot open context %s", g->path.c_str()); return false; }
  fseek(f, 0, SEEK_END); size_t bsz = ftell(f); fseek(f, 0, SEEK_SET); o.bin.resize(bsz);
  if (fread(o.bin.data(), 1, bsz, f) != bsz) { fclose(f); logf("FAIL cannot read context %s", g->path.c_str()); return false; } fclose(f);
  QK(S.systemContextCreate(&o.sc)); const QnnSystemContext_BinaryInfo_t* bi = nullptr; Qnn_ContextBinarySize_t bis = 0;
  QK(S.systemContextGetBinaryInfo(o.sc, o.bin.data(), bsz, &bi, &bis));
  const QnnSystemContext_GraphInfo_t* gi = bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1 ? bi->contextBinaryInfoV1.graphs : bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2 ? bi->contextBinaryInfoV2.graphs : bi->contextBinaryInfoV3.graphs;
  const char* gname; const Qnn_Tensor_t *gin, *gout; uint32_t nOut;
  if (gi->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) { gname = gi->graphInfoV1.graphName; gin = gi->graphInfoV1.graphInputs; gout = gi->graphInfoV1.graphOutputs; nOut = gi->graphInfoV1.numGraphOutputs; }
  else if (gi->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) { gname = gi->graphInfoV2.graphName; gin = gi->graphInfoV2.graphInputs; gout = gi->graphInfoV2.graphOutputs; nOut = gi->graphInfoV2.numGraphOutputs; }
  else { gname = gi->graphInfoV3.graphName; gin = gi->graphInfoV3.graphInputs; gout = gi->graphInfoV3.graphOutputs; nOut = gi->graphInfoV3.numGraphOutputs; }
  if (nOut < 1 || nOut > FSR4NPU_MAXT - 1) { logf("FAIL graph has %u outputs", nOut); return false; }
  o.T[0] = gin[0];
  if (nOut == 2) { int iu = strcmp(gout[0].v1.name, "p3u_o") == 0 ? 0 : 1; o.T[1] = gout[iu]; o.T[2] = gout[1 - iu]; }   // with two outputs, the one named p3u_o goes first
  else for (uint32_t k = 0; k < nOut; k++) o.T[1 + k] = gout[k];
  o.nt = 1 + nOut; o.name = gname; for (uint32_t k = 0; k < o.nt; k++) o.bytes[k] = tensorBytes(o.T[k]);
  // ANF family: more than one graph in the context, each named <family>_p<phase> with 1 input and 1 output of the same sizes
  const uint32_t ngr = bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1 ? bi->contextBinaryInfoV1.numGraphs : bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2 ? bi->contextBinaryInfoV2.numGraphs : bi->contextBinaryInfoV3.numGraphs;
  if (ngr > 1) {
    if (ngr > 64 || nOut != 1) { logf("FAIL context has %u graphs (a family needs 2..64 graphs with 1 output)", ngr); return false; }
    for (uint32_t k = 0; k < ngr; k++) {
      const QnnSystemContext_GraphInfo_t* gk = gi + k; const char* nm; const Qnn_Tensor_t *ki, *ko; uint32_t no;
      if (gk->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) { nm = gk->graphInfoV1.graphName; ki = gk->graphInfoV1.graphInputs; ko = gk->graphInfoV1.graphOutputs; no = gk->graphInfoV1.numGraphOutputs; }
      else if (gk->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) { nm = gk->graphInfoV2.graphName; ki = gk->graphInfoV2.graphInputs; ko = gk->graphInfoV2.graphOutputs; no = gk->graphInfoV2.numGraphOutputs; }
      else { nm = gk->graphInfoV3.graphName; ki = gk->graphInfoV3.graphInputs; ko = gk->graphInfoV3.graphOutputs; no = gk->graphInfoV3.numGraphOutputs; }
      const char* us = strrchr(nm, '_'); int pk = (us && us[1] == 'p' && isdigit((unsigned char)us[2])) ? atoi(us + 2) : -1;
      if (pk < 0 || pk >= (int)ngr || !o.names[pk].empty() || no != 1 || tensorBytes(ki[0]) != o.bytes[0] || tensorBytes(ko[0]) != o.bytes[1]) { logf("FAIL graph %s is not a phase of a family of %u (name _p<k>, k < count, 1 output, same sizes)", nm, ngr); return false; }
      o.names[pk] = nm; o.TP[pk][0] = ki[0]; o.TP[pk][1] = ko[0];
    }
    o.ng = (int)ngr; o.name = o.names[0]; o.T[0] = o.TP[0][0]; o.T[1] = o.TP[0][1];
  }
  return true;
}
static void parsedFree(Parsed& o) { if (o.sc) S.systemContextFree(o.sc); o.sc = nullptr; vector<uint8_t>().swap(o.bin); }

// Vela 3-tier cadence- & multi-client-aware HMX inter-frame sleep timeout:
// - idle release: 1000 us
// - Tier 0 (single client, relaxed inter-frame gap >= 5 ms, duty < 45%, sleep=1): 500 us
//   (collapses HMX rail between every frame even at 60 FPS)
// - Tier 1 (multi-client FSR4+FG or moderate load 45..58% / tighter gap): 4000 us
//   (keeps HMX warm across back-to-back kicks inside one frame, sleeps between frames)
// - Tier 2 (high FPS >95, duty > 58%, perf/max, boost, or sleepForcedOff): 50000 us
static uint32_t wantHmxTimeoutUs(bool active, const PowerSet& E) {
  if (!active) return 1000u;
  if (optHmxSleepUs > 0) return (uint32_t)optHmxSleepUs;
  if (!E.gov || !E.sleep || gGov.sleepForcedOff || !gGov.active || gGov.k > gGov.hi) return 50000u;
  if (gGov.hmxSleepTier <= 0) return 500u;
  if (gGov.hmxSleepTier == 1) return 4000u;
  return 50000u;
}
// Optional low-latency FastRPC / HMX timeout power configs applied after DCVS_V3.
// First call probes each option individually so unsupported options never break v73 DCVS_V3; subsequent updates batch
// all supported changed extras into a single FastRPC setPowerConfig call. Caller holds gQnnMu.
static bool gExtrasProbed = false;
static void powerSendExtras(bool active, const PowerSet& E) {
  // RPC_CONTROL_LATENCY=100 us controls CPU wake latency (does not defeat DSP sleep); enable >= NOM whenever active.
  const bool nomPlus = active && !E.dcvs && E.core != DCVS_VOLTAGE_CORNER_DISABLE && E.core >= DCVS_VOLTAGE_VCORNER_NOM;
  // Only enable busy RPC polling when HTP sleep is disabled (busy polling defeats Eco/Balanced sleep savings).
  const bool turboNoSleep = active && !E.dcvs && !E.sleep && E.core != DCVS_VOLTAGE_CORNER_DISABLE && E.core >= DCVS_VOLTAGE_VCORNER_TURBO;
  const uint32_t wantRpcLat = nomPlus ? 100u : 0u;
  const uint32_t wantAdapt = turboNoSleep ? 1000u : 0u;
  const uint32_t wantRpcPoll = turboNoSleep ? 2000u : 0u;
  const uint32_t wantHmxTmoUs = wantHmxTimeoutUs(active, E);
  const bool doHmxTmo = gOptHmxTmoOk && wantHmxTmoUs != gLastHmxTmo;
  const bool doRpcLat = gOptRpcLatOk && wantRpcLat != gLastRpcLat;
  const bool doAdapt = gOptAdaptPollOk && wantAdapt != gLastAdaptPoll;
  if (!doRpcLat && !doAdapt && !doHmxTmo) return;

  if (gExtrasProbed) {
    QnnHtpPerfInfrastructure_PowerConfig_t cfgs[4];
    const QnnHtpPerfInfrastructure_PowerConfig_t* arr[5];
    int n = 0;
    if (doRpcLat) {
      memset(&cfgs[n], 0, sizeof cfgs[n]);
      cfgs[n].option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
      cfgs[n].rpcControlLatencyConfig = wantRpcLat;
      arr[n] = &cfgs[n]; n++;
    }
    if (doAdapt) {
      if (gOptAdaptNeedsRpcPoll) {
        memset(&cfgs[n], 0, sizeof cfgs[n]);
        cfgs[n].option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
        cfgs[n].rpcPollingTimeConfig = wantRpcPoll;
        arr[n] = &cfgs[n]; n++;
      }
      memset(&cfgs[n], 0, sizeof cfgs[n]);
      cfgs[n].option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_ADAPTIVE_POLLING_TIME;
      cfgs[n].adaptivePollingTimeConfig = wantAdapt;
      arr[n] = &cfgs[n]; n++;
    }
    if (doHmxTmo) {
      memset(&cfgs[n], 0, sizeof cfgs[n]);
      cfgs[n].option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_HMX_TIMEOUT_INTERVAL_US;
      cfgs[n].hmxTimeoutIntervalUsConfig = wantHmxTmoUs;
      arr[n] = &cfgs[n]; n++;
    }
    if (n > 0) {
      arr[n] = nullptr;
      if (gPerf->setPowerConfig(gPcid, arr) == QNN_SUCCESS) {
        if (doRpcLat) gLastRpcLat = wantRpcLat;
        if (doAdapt) gLastAdaptPoll = wantAdapt;
        if (doHmxTmo) gLastHmxTmo = wantHmxTmoUs;
        return;
      }
    }
  }

  if (doRpcLat) {
    QnnHtpPerfInfrastructure_PowerConfig_t c; memset(&c, 0, sizeof c);
    c.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
    c.rpcControlLatencyConfig = wantRpcLat;
    const QnnHtpPerfInfrastructure_PowerConfig_t* arr[] = {&c, nullptr};
    Qnn_ErrorHandle_t re = gPerf->setPowerConfig(gPcid, arr);
    if (re == QNN_SUCCESS) gLastRpcLat = wantRpcLat;
    else { logf("power: RPC_CONTROL_LATENCY (%u us) unsupported rc 0x%lx -> disabled (DCVS_V3 unaffected)", wantRpcLat, (unsigned long)re); gOptRpcLatOk = false; }
  }
  if (doAdapt) {
    QnnHtpPerfInfrastructure_PowerConfig_t rp; memset(&rp, 0, sizeof rp);
    rp.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
    rp.rpcPollingTimeConfig = wantRpcPoll;
    QnnHtpPerfInfrastructure_PowerConfig_t ap; memset(&ap, 0, sizeof ap);
    ap.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_ADAPTIVE_POLLING_TIME;
    ap.adaptivePollingTimeConfig = wantAdapt;
    const QnnHtpPerfInfrastructure_PowerConfig_t* arr2[] = {&rp, &ap, nullptr};
    Qnn_ErrorHandle_t re = gPerf->setPowerConfig(gPcid, arr2);
    if (re == QNN_SUCCESS) { gOptAdaptNeedsRpcPoll = true; gLastAdaptPoll = wantAdapt; }
    else { logf("power: RPC_POLLING+ADAPTIVE_POLLING (%u/%u us) unsupported rc 0x%lx -> disabled (DCVS_V3 unaffected)", wantRpcPoll, wantAdapt, (unsigned long)re); gOptAdaptPollOk = false; }
  }
  if (doHmxTmo) {
    QnnHtpPerfInfrastructure_PowerConfig_t ht; memset(&ht, 0, sizeof ht);
    ht.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_HMX_TIMEOUT_INTERVAL_US;
    ht.hmxTimeoutIntervalUsConfig = wantHmxTmoUs;
    const QnnHtpPerfInfrastructure_PowerConfig_t* arr[] = {&ht, nullptr};
    Qnn_ErrorHandle_t re = gPerf->setPowerConfig(gPcid, arr);
    if (re == QNN_SUCCESS) gLastHmxTmo = wantHmxTmoUs;
    else { logf("power: HMX_TIMEOUT_INTERVAL_US (%u us) unsupported rc 0x%lx -> disabled (DCVS_V3 unaffected)", wantHmxTmoUs, (unsigned long)re); gOptHmxTmoOk = false; }
  }
  gExtrasProbed = true;
}

static bool buildHmxConfig(bool forceDefault, const PowerSet& E, QnnHtpPerfInfrastructure_PowerConfig_t& h,
                           bool& pickDefault, QnnHtpPerfInfrastructure_ExpVoltageCorner_t& ec, bool& autoMode) {
  autoMode = !forceDefault && gPS.hmx == HMX_OFF && gHmxV2Auto;
  ec = DCVS_EXP_VCORNER_DISABLE;
  pickDefault = forceDefault || gPS.hmx == HMX_DEFAULT || gPS.hmx == HMX_OFF;
  if (autoMode) {
    // On HTP v79+ (SM8750/SM8850), floor explicit HMX_V2 at >= NOM: below NOM send hmxPickDefault=1 so HMX never collapses.
    if (E.dcvs || (gHtpArch >= 79 && E.core != DCVS_VOLTAGE_CORNER_DISABLE && E.core < DCVS_VOLTAGE_VCORNER_NOM)) {
      ec = DCVS_EXP_VCORNER_DISABLE;
      pickDefault = true;
    } else {
      ec = cornerToExp(E.core);
      pickDefault = (ec == DCVS_EXP_VCORNER_DISABLE);
    }
  } else if (!pickDefault) {
    ec = (QnnHtpPerfInfrastructure_ExpVoltageCorner_t)gPS.hmx;
  }
  if (pickDefault && !gHmxVoted && (forceDefault || (gPS.hmx == HMX_OFF && !autoMode))) return false;
  memset(&h, 0, sizeof h);
  h.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_HMX_V2;
  auto& x = h.hmxV2Config;
  x.hmxPickDefault = pickDefault ? 1 : 0;
  x.hmxPerfMode = (!autoMode && gPS.hmxLow && !pickDefault) ? QNN_HTP_PERF_INFRASTRUCTURE_CLK_PERF_LOW : QNN_HTP_PERF_INFRASTRUCTURE_CLK_PERF_HIGH;
  x.hmxVoltageCornerMin = x.hmxVoltageCornerTarget = x.hmxVoltageCornerMax = pickDefault ? DCVS_EXP_VCORNER_DISABLE : ec;
  return true;
}
static Qnn_ErrorHandle_t powerSendHmx(bool forceDefault, bool* sent, string* cornerOut = nullptr) {
  *sent = false;
  const PowerSet E = psEff();
  QnnHtpPerfInfrastructure_PowerConfig_t h;
  bool pickDefault = true, autoMode = false;
  QnnHtpPerfInfrastructure_ExpVoltageCorner_t ec = DCVS_EXP_VCORNER_DISABLE;
  if (!buildHmxConfig(forceDefault, E, h, pickDefault, ec, autoMode)) return QNN_SUCCESS;
  const QnnHtpPerfInfrastructure_PowerConfig_t* c1[] = {&h, nullptr};
  Qnn_ErrorHandle_t e = gPerf->setPowerConfig(gPcid, c1);
  *sent = true;
  if (cornerOut) *cornerOut = pickDefault ? "default" : eName((int)ec);
  if (e == QNN_SUCCESS) { gHmxVoted = !pickDefault; gHmxV2ProbedOk = true; }
  else if (autoMode) { logf("power: auto-HMX_V2 rc 0x%lx -> disabling auto-HMX_V2 (non-fatal)", (unsigned long)e); gHmxV2Auto = false; gHmxV2ProbedOk = false; e = QNN_SUCCESS; }
  return e;
}
// The ON vote from gPS (NPUPWR). Batches {&dcvsV3, &hmxV2, nullptr} into ONE FastRPC call once HMX_V2 is probed ok.
// Caller holds gQnnMu.
static Qnn_ErrorHandle_t powerSendOn(bool withHmx = true, bool* hmxSentOut = nullptr, Qnn_ErrorHandle_t* hmxRcOut = nullptr, string* hmxNameOut = nullptr) {
  if (hmxSentOut) *hmxSentOut = false;
  if (hmxRcOut) *hmxRcOut = QNN_SUCCESS;
  QnnHtpPerfInfrastructure_PowerConfig_t d; memset(&d, 0, sizeof d); d.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3; auto& v = d.dcvsV3Config;
  const PowerSet E = psEff();   // R4 governor: gPS with the governor's core corner; governor off: E = gPS
  v.contextId = gPcid; v.setDcvsEnable = 1; v.setSleepLatency = 1; v.setSleepDisable = 1; v.setBusParams = 1; v.setCoreParams = 1;
  v.dcvsEnable = E.dcvs ? 1 : 0; v.powerMode = (QnnHtpPerfInfrastructure_PowerMode_t)E.mode;
  v.sleepLatency = E.sleepLat; v.sleepDisable = E.sleep ? 0 : 1;   // start values: latency 40, sleep disabled (packages <= 15)
  v.busVoltageCornerMin = (QnnHtpPerfInfrastructure_VoltageCorner_t)E.busMin; v.busVoltageCornerTarget = v.busVoltageCornerMax = (QnnHtpPerfInfrastructure_VoltageCorner_t)E.bus;
  v.coreVoltageCornerMin = (QnnHtpPerfInfrastructure_VoltageCorner_t)E.coreMin; v.coreVoltageCornerTarget = v.coreVoltageCornerMax = (QnnHtpPerfInfrastructure_VoltageCorner_t)E.core;
  QnnHtpPerfInfrastructure_PowerConfig_t h;
  bool pickDef = true, autoMode = false;
  QnnHtpPerfInfrastructure_ExpVoltageCorner_t ec = DCVS_EXP_VCORNER_DISABLE;
  const bool wantHmx = withHmx && buildHmxConfig(false, E, h, pickDef, ec, autoMode);
  if (wantHmx && gHmxV2ProbedOk) {
    const QnnHtpPerfInfrastructure_PowerConfig_t* c2[] = {&d, &h, nullptr};
    Qnn_ErrorHandle_t e = gPerf->setPowerConfig(gPcid, c2);
    if (e == QNN_SUCCESS) {
      gHmxVoted = !pickDef;
      gGovLastSleep = E.sleep ? 1 : 0; gGovLastBus = E.bus; gGovLastMode = E.mode;
      if (hmxSentOut) *hmxSentOut = true;
      if (hmxRcOut) *hmxRcOut = QNN_SUCCESS;
      if (hmxNameOut) *hmxNameOut = pickDef ? "default" : eName((int)ec);
      powerSendExtras(true, E);
      return QNN_SUCCESS;
    }
    // Batched call rejected -> fall back to separate DCVS_V3 then HMX_V2
    gHmxV2ProbedOk = false;
  }
  const QnnHtpPerfInfrastructure_PowerConfig_t* c1[] = {&d, nullptr};
  Qnn_ErrorHandle_t e = gPerf->setPowerConfig(gPcid, c1);
  if (e == QNN_SUCCESS) {
    gGovLastSleep = E.sleep ? 1 : 0; gGovLastBus = E.bus; gGovLastMode = E.mode;
    powerSendExtras(true, E);
    if (wantHmx) {
      bool hs = false; string hn;
      Qnn_ErrorHandle_t eh = powerSendHmx(false, &hs, &hn);
      if (hmxSentOut) *hmxSentOut = hs;
      if (hmxRcOut) *hmxRcOut = eh;
      if (hmxNameOut) *hmxNameOut = hn;
    }
  }
  return e;
}
static void powerVote(bool on, const char* why) {
  if (!gPerf || on == gVoted) return;
  std::lock_guard<std::mutex> ql(gQnnMu);
  if (on && !gPcidValid) {
    uint32_t np = 0;
    Qnn_ErrorHandle_t ec = gPerf->createPowerConfigId(0, 0, &np);
    if (ec != QNN_SUCCESS) { logf("power_vote ON skipped: createPowerConfigId rc 0x%lx", (unsigned long)ec); return; }
    gPcid = np; gPcidValid = true; gHmxV2ProbedOk = false; gLastRpcLat = gLastAdaptPoll = gLastHmxTmo = UINT32_MAX;
  }
  Qnn_ErrorHandle_t e = QNN_SUCCESS, eh = QNN_SUCCESS; bool hs = false; string hmxNm;
  if (on) { govReset(); e = powerSendOn(true, &hs, &eh, &hmxNm); gPSRc = (unsigned long)(e != QNN_SUCCESS ? e : eh); gPSRcKnown = true; }
  else if (gPcidValid) {
    if (gHmxVoted) eh = powerSendHmx(true, &hs, &hmxNm);   // back to the default HMX vote while the HVX vote still stands
    powerSendExtras(false, gPS);
    QnnHtpPerfInfrastructure_PowerConfig_t d; memset(&d, 0, sizeof d); d.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3; auto& v = d.dcvsV3Config;
    v.contextId = gPcid; v.setDcvsEnable = 1; v.setSleepLatency = 1; v.setSleepDisable = 1; v.setBusParams = 1; v.setCoreParams = 1;
    v.dcvsEnable = 1; v.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE; v.sleepLatency = 1000; v.sleepDisable = 0;   // no corner vote: DSP DCVS decides
    v.busVoltageCornerMin = v.busVoltageCornerTarget = v.busVoltageCornerMax = DCVS_VOLTAGE_CORNER_DISABLE;
    v.coreVoltageCornerMin = v.coreVoltageCornerTarget = v.coreVoltageCornerMax = DCVS_VOLTAGE_CORNER_DISABLE;
    const QnnHtpPerfInfrastructure_PowerConfig_t* c1[] = {&d, nullptr}; e = gPerf->setPowerConfig(gPcid, c1);
    if (e != QNN_SUCCESS) {   // release refused: drop the whole vote client instead
      Qnn_ErrorHandle_t e2 = gPerf->destroyPowerConfigId(gPcid); uint32_t np = 0; Qnn_ErrorHandle_t e3 = gPerf->createPowerConfigId(0, 0, &np);
      gPcidValid = (e3 == QNN_SUCCESS); if (gPcidValid) gPcid = np;
      logf("power_vote release rc 0x%lx -> destroyPowerConfigId rc 0x%lx, new id rc 0x%lx", (unsigned long)e, (unsigned long)e2, (unsigned long)e3); e = e2; gHmxVoted = false; gHmxV2ProbedOk = false; gLastRpcLat = gLastAdaptPoll = gLastHmxTmo = UINT32_MAX; } }
  if (e == QNN_SUCCESS) { gVoted = on; if (on) gLastJobDoneMs = now_ms(); else { gGovLastSleep = -1; gGovLastBus = 0; gGovLastMode = UINT32_MAX; gGovSleepRetryAt = 0.0; } }
  char hx[64] = ""; if (hs) snprintf(hx, sizeof hx, ", hmx %s rc 0x%lx", hmxNm.empty() ? (on ? eName(gPS.hmx) : "default") : hmxNm.c_str(), (unsigned long)eh);
  if (on && !gPSFile && psEq(gPS, gPS0)) {   // start values
    char onTxt[160], slTxt[48];
    if (gPS.sleep) snprintf(slTxt, sizeof slTxt, "sleep allowed (lat %u us)", gPS.sleepLat);
    else snprintf(slTxt, sizeof slTxt, "sleep disabled");
    if (gCornerDcvs) snprintf(onTxt, sizeof onTxt, "ON corner dcvs (no corner vote 0x%x), DCVS on, adjust up-down, %s", gCornerVal, slTxt);
    else snprintf(onTxt, sizeof onTxt, "ON corner %s 0x%X, DCVS off, %s", optPowerCorner.c_str(), gCornerVal, slTxt);
    logf("power_vote %s (%s) rc 0x%lx%s", onTxt, why, (unsigned long)e, hx); }
  else if (on) logf("power_vote ON %s (control file, gen %u) (%s) rc 0x%lx%s", psDesc(gPS).c_str(), gPSGen, why, (unsigned long)e, hx);
  else logf("power_vote %s (%s) rc 0x%lx%s", "OFF released (DCVS on, power saver, sleep allowed)", why, (unsigned long)e, hx); }
// NPUPWR: new settings from the control file (or the start values when it went away): re-sent at once while voted ON.
static void diagWriteStatus(bool force = false);
static string inferPowerModeName(const PowerSet& s) {
  if (s.gov && s.govAuto) return "auto";
  if (s.gov && !s.govAuto && s.govDown <= 350) return "eco";
  if (!s.gov && !s.sleep && s.core == DCVS_VOLTAGE_VCORNER_TURBO && s.bus == DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER) return "perf";
  if (!s.gov && !s.sleep && s.core == DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER) return "max";
  return "custom";
}
static void powerLiveApply(const PowerSet& n, bool fromFile, const char* src) {
  winFlush("settings change");   // the window so far ran with the old settings
  gPS = n; gPSFile = fromFile; gPSGen++; gPowerModeName = inferPowerModeName(gPS); govReset();
  if (isQnn && gPerf && gVoted) {
    Qnn_ErrorHandle_t e, eh = QNN_SUCCESS; bool hs = false; string hmxNm; double t0 = now_ms();
    { std::lock_guard<std::mutex> ql(gQnnMu); e = powerSendOn(true, &hs, &eh, &hmxNm); }
    gPSRc = (unsigned long)(e != QNN_SUCCESS ? e : eh); gPSRcKnown = true;
    char hx[64] = ""; if (hs) snprintf(hx, sizeof hx, " hmx %s rc 0x%lx", hmxNm.c_str(), (unsigned long)eh);
    logf("power_vote LIVE %s gen %u (%s) rc 0x%lx%s, %.2f ms | wall %.3f", psDesc(gPS).c_str(), gPSGen, src, (unsigned long)e, hx, now_ms() - t0, wall_s()); }
  else { gPSRcKnown = false;
    logf("power_vote LIVE %s gen %u (%s) rc n/a: %s | wall %.3f", psDesc(gPS).c_str(), gPSGen, src,
         !isQnn ? "stub backend, no QNN power infrastructure: not sent" : !gPerf ? "no HTP perf infrastructure: not sent" : "no client (not voted): sent with the next ON vote", wall_s()); }
  govLogCfg(src);
  diagFlushLog(true);
  diagWriteStatus(true); }
// NPUPWR: the control file + live power_mode file (woken by inotify, or rate-limited lstat fallback).
static double gLiveNext = 0; static bool gLiveHad = false, gLiveAbsentLogged = false; static struct { ino_t ino; off_t size; long ms, mns, cs, cns; bool any; } gLiveSig{};
static struct { ino_t ino; off_t size; long ms, mns, cs, cns; bool any; } gModeSig{};
static bool gModeHad = false;
static string pathBasename(const string& p) { size_t s = p.rfind('/'); return s == string::npos ? p : p.substr(s + 1); }
static void powerModeCheck(bool force) {
  if (optPowerModeFile.empty() || gLiveHad) return;   // npu-power.ini takes precedence when present
  struct stat st;
  if (lstat(optPowerModeFile.c_str(), &st) != 0) {
    if (gModeSig.any || force) {
      gModeSig = {};
      if (gModeHad) { gModeHad = false; if (gPSFile || !psEq(gPS, gPS0)) powerLiveApply(gPS0, false, "power_mode gone: start values"); }
    }
    return;
  }
  if (!force && gModeSig.any && gModeSig.ino == st.st_ino && gModeSig.size == st.st_size &&
      gModeSig.ms == st.st_mtim.tv_sec && gModeSig.mns == st.st_mtim.tv_nsec &&
      gModeSig.cs == st.st_ctim.tv_sec && gModeSig.cns == st.st_ctim.tv_nsec) return;
  gModeSig = {st.st_ino, st.st_size, st.st_mtim.tv_sec, st.st_mtim.tv_nsec, st.st_ctim.tv_sec, st.st_ctim.tv_nsec, true};
  if (!S_ISREG(st.st_mode) || (st.st_mode & 0002) || st.st_size > 256) return;
  const bool ownerOk = st.st_uid == getuid() || st.st_uid == 0 || find(allowUid.begin(), allowUid.end(), st.st_uid) != allowUid.end();
  if (!ownerOk) return;
  int fd = open(optPowerModeFile.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) return;
  char b[257]; ssize_t r = read(fd, b, 256); close(fd);
  if (r <= 0) return;
  string txt(b, (size_t)r);
  while (!txt.empty() && isspace((unsigned char)txt.back())) txt.pop_back();
  size_t s0 = 0; while (s0 < txt.size() && isspace((unsigned char)txt[s0])) s0++;
  txt = txt.substr(s0);
  if (txt.empty()) return;
  if (txt.find('=') == string::npos) txt = "preset=" + txt;
  PowerSet n; string why = parsePower(txt, gPS0, n);
  if (!why.empty()) { logf("power_mode BAD %s: %s; ignored", optPowerModeFile.c_str(), why.c_str()); return; }
  gModeHad = true;
  if (!psEq(n, gPS)) powerLiveApply(n, true, "power_mode");
}
static void powerLiveCheck(bool force) {
  if (!optPowerLive.empty()) {
    const double tn = now_ms(); if (!force && tn < gLiveNext) { powerModeCheck(false); return; } gLiveNext = tn + 200;
    struct stat st; if (lstat(optPowerLive.c_str(), &st) != 0) {
      if (gLiveSig.any || force) { gLiveSig = {}; if (gLiveHad) { gLiveHad = false; if (gPSFile || !psEq(gPS, gPS0)) powerLiveApply(gPS0, false, "control file gone: start values"); }
        else if (force && !gLiveAbsentLogged) { gLiveAbsentLogged = true; logf("power_live: control file %s absent: start values (%s)", optPowerLive.c_str(), psDesc(gPS0).c_str()); } }
      powerModeCheck(force); return; }
    if (!force && gLiveSig.any && gLiveSig.ino == st.st_ino && gLiveSig.size == st.st_size && gLiveSig.ms == st.st_mtim.tv_sec && gLiveSig.mns == st.st_mtim.tv_nsec
        && gLiveSig.cs == st.st_ctim.tv_sec && gLiveSig.cns == st.st_ctim.tv_nsec) return;
    gLiveSig.ino = st.st_ino; gLiveSig.size = st.st_size; gLiveSig.ms = st.st_mtim.tv_sec; gLiveSig.mns = st.st_mtim.tv_nsec; gLiveSig.cs = st.st_ctim.tv_sec; gLiveSig.cns = st.st_ctim.tv_nsec; gLiveSig.any = true;
    string why;
    const bool ownerOk = st.st_uid == getuid() || st.st_uid == 0 ||
                         find(allowUid.begin(), allowUid.end(), st.st_uid) != allowUid.end();
    if (!S_ISREG(st.st_mode)) why = "not a regular file (a symlink or other is refused)";
    else if (!ownerOk) why = "owner uid " + to_string((unsigned)st.st_uid) + " is not daemon/root/allow-uid";
    else if (st.st_mode & 0002) why = "world-writable control file refused";
    else if (st.st_size > 4096) why = "larger than 4096 bytes";
    string txt;
    if (why.empty()) { int fd = open(optPowerLive.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW); if (fd < 0) why = string("open: ") + strerror(errno);
      else { char b[4097]; ssize_t r = read(fd, b, 4096); close(fd); if (r < 0) why = string("read: ") + strerror(errno); else txt.assign(b, (size_t)r); } }
    PowerSet n; if (why.empty()) { why = parsePower(txt, gPS0, n); for (char& ch : why) if (ch == '\n' || ch == '\r') ch = ' '; }
    if (!why.empty()) { logf("power_live BAD %s: %s; ignored, settings kept: %s gen %u", optPowerLive.c_str(), why.c_str(), psDesc(gPS).c_str(), gPSGen); return; }
    gLiveHad = true;
    if (psEq(n, gPS) && gPSFile) { logf("power_live: %s re-read, same settings (gen %u)", optPowerLive.c_str(), gPSGen); return; }
    if (psEq(n, gPS)) { gPSFile = true; logf("power_live: %s read, same as the current settings (%s), nothing sent (gen %u)", optPowerLive.c_str(), psDesc(gPS).c_str(), gPSGen); return; }
    powerLiveApply(n, true, "control file");
    return;
  }
  powerModeCheck(force);
}
// ---------------- R4 governor: the rules (see the comment at struct Gov)
static double govPct(vector<double> v, int q) { sort(v.begin(), v.end()); size_t i = v.size() * (size_t)q / 100; if (i >= v.size()) i = v.size() - 1; return v[i]; }
static int gGovLoggedActive = -1;
static void govLogCfg(const char* src) {
  int& was = gGovLoggedActive;
  if (gPS.gov && !gGov.active) { logf("power_gov OFF (%s): gov=1 but the core corner %s has no corner vote or is below svs: nothing to steer", src, cName(gPS.core)); was = 0; return; }
  if (!gGov.active) { if (was == 1) logf("power_gov OFF (%s): core back to %s 0x%X", src, cName(gPS.core), gPS.core); was = 0; return; }
  char fl[64]; if (gPS.govFloor > 0) snprintf(fl, sizeof fl, "%d us (govfloor)", gPS.govFloor); else snprintf(fl, sizeof fl, "%d %% of the exec time at the top", optGovFloorPct);
  logf("power_gov ON (%s): core between %s 0x%X and %s 0x%X%s, start at %s, rails %s | window >= %d jobs and >= %d ms | down: slack - predicted step >= %d us in %d windows, "
       "checked by the kick period | up: slack < %d us or an up probe | slack = gap p%d - floor; gap = kick(N+1) - done(N); floor: learned at a stall, else min(low gap, prior %s)",
       src, cName(kGovLadder[gGov.lo]), kGovLadder[gGov.lo], cName(kGovLadder[gGov.hi]), kGovLadder[gGov.hi],
       gPS.govAuto ? " (auto boost to max 0xA0 >60% occ, smooth eco <26% occ)" : "", cName(kGovLadder[gGov.hi]), gPS.govRails ? "core+bus" : "core",
       optGovWinJobs, optGovWinMs, gPS.govDown, optGovDownWins, gPS.govUp, gPS.govQ, fl);
  was = 1; }
static void govClearWin() { gGov.vG.clear(); gGov.vP.clear(); gGov.vH.clear(); gGov.okWins = 0; }
static bool hasPendingSrKick();
static bool hasImminentSr(double now);
static int activeClientCount();
// One step. Sends the vote (qnn, voted), one log line. A refused vote keeps the old corner and stops down steps for 60 s.
static bool govApply(int nk, const char* why) {
  Gov& g = gGov;
  if (isQnn && gPerf && gVoted && activeClientCount() > 1 && gGovDeferCnt < 6) {
    if (hasPendingSrKick() || (!gGovInSrJob && hasImminentSr(now_ms()))) {
      gGovDeferCnt++;
      return false;
    }
  }
  gGovDeferCnt = 0;
  const int ok_ = g.k; const uint32_t from = kGovLadder[g.k], to = kGovLadder[nk]; const char* dir = nk > g.k ? "up" : (nk < g.k ? "down" : "sync");
  if (optPowerStatsJobs > 0) winFlush("governor step");   // the power_win so far ran at the old corner (zero-syscall cached batW)
  g.k = nk; char rc[96]; bool ok = true;
  if (isQnn && gPerf && gVoted) { double t0 = now_ms(); Qnn_ErrorHandle_t e; { std::lock_guard<std::mutex> ql(gQnnMu); e = powerSendOn(gHmxV2Auto && gPS.hmx == HMX_OFF); }
    gPSRc = (unsigned long)e; gPSRcKnown = true; ok = e == QNN_SUCCESS; snprintf(rc, sizeof rc, "rc 0x%lx, %.2f ms%s", (unsigned long)e, now_ms() - t0, ok ? "" : " REFUSED: corner kept, no down steps for 60 s"); }
  else { const PowerSet E = psEff(); gGovLastSleep = E.sleep ? 1 : 0; gGovLastBus = E.bus; gGovLastMode = E.mode; snprintf(rc, sizeof rc, "rc n/a: %s", !isQnn ? "stub backend, not sent" : !gPerf ? "no HTP perf infrastructure" : "not voted, sent with the next ON vote"); }
  logf("power_gov STEP %u %s core %s 0x%X -> %s 0x%X%s | %s | %s | wall %.3f", ++g.nStep, dir, cName(from), from, cName(to), to, gPS.govRails ? " (bus follows)" : "", why, rc, wall_s());
  if (!ok) { g.k = ok_; g.holdUntil = now_ms() + 60000; g.probe = 0; gGovSleepRetryAt = g.holdUntil; }
  else gGovSleepRetryAt = 0.0;
  govClearWin(); g.skip = 2;   // the two jobs around the vote change are not measured
  return ok; }
static void govWindow(double now) {
  Gov& g = gGov; g.nWin++;
  double Pm = 0; for (double x : g.vP) Pm += x; Pm /= g.vP.size();
  const double P50 = govPct(g.vP, 50), H50 = govPct(g.vH, 50), G50 = govPct(g.vG, 50), Gq = govPct(g.vG, gPS.govQ), G10 = govPct(g.vG, 10); const size_t n = g.vG.size();
  g.vG.clear(); g.vP.clear(); g.vH.clear();
  g.H[g.k] = g.H[g.k] > 0 ? 0.5 * g.H[g.k] + 0.5 * H50 : H50; g.Ht[g.k] = now;
  g.low[g.lowI] = G10; g.lowI = (g.lowI + 1) % GOV_RING; if (g.lowN < GOV_RING) g.lowN++;
  double lowG = 1e18; for (int i = 0; i < g.lowN; i++) lowG = min(lowG, g.low[i]);
  const double up = gPS.govUp / 1000.0, down = gPS.govDown / 1000.0; char why[400];
  // 1. the check of the last step: did the kick period follow the exec time?
  if (g.probe) { const int dir = g.probe; g.probe = 0; const double dH = (H50 - g.pH) * -dir, dP = (P50 - g.pP) * -dir, dPm = (Pm - g.pPm) * -dir;   // all > 0 when the period followed
    // median: an uncapped game; mean: a capped game shows a stall as dropped frames, the median stays
    const double spread = dir < 0 ? G50 - G10 : g.pG - g.pGlo;   // of the window that would be the stalled one
    const bool tight = spread <= max(0.25, 0.5 * max(dP, 0.0));
    const bool stall = dH > 0.05 && tight && (dP > max(0.3, 0.5 * dH) || dPm > max(0.6, dH));
    if (dir < 0 && stall) {   // the step down made the frame longer: this window sits at the floor
      // uncapped game: the period grew by no more than the exec time and this window's gap is the floor. A frame limiter turns the
      // stall into dropped frames (the period jumps by a whole frame): then the floor lies within one step below the gap before the step.
      g.floorEx = dP <= 1.2 * dH ? min(G50, g.pG) : g.pG - 0.5 * dH; g.floorExT = now; g.backoffMs = now - g.lastUpT < 60000 ? min(g.backoffMs * 2, 60000.0) : 2000; g.lastUpT = now; g.holdUntil = now + g.backoffMs;
      snprintf(why, sizeof why, "step down undone: kick period p50 %.2f -> %.2f (mean %.2f -> %.2f) ms with exec %.2f -> %.2f ms; floor learned %.2f ms; next try in %.0f s", g.pP, P50, g.pPm, Pm, g.pH, H50, g.floorEx, g.backoffMs / 1e3);
      govApply(g.k + 1, why); return; }
    if (dir < 0) { g.verG[g.k] = G10; g.verT[g.k] = now; }   // accepted: this gap level is free of a stall
    if (dir > 0 && stall) { g.floorEx = g.pG; g.floorExT = now; g.upBackoffMs = 4000; }   // the lower corner was a stall: its gap was the floor
    if (dir > 0 && !stall) { if (g.k > 0) { g.verG[g.k - 1] = g.pGlo; g.verT[g.k - 1] = now; } g.upProbeAt = now + g.upBackoffMs; g.upBackoffMs = min(g.upBackoffMs * 2, 64000.0); } }
  // 2. the floor and the slack
  const bool learned = now - g.floorExT < 120000; const double Htop = g.H[g.hi] > 0 ? g.H[g.hi] : H50;
  double fl = learned ? g.floorEx : gPS.govFloor > 0 ? gPS.govFloor / 1000.0 : optGovFloorPct / 100.0 * Htop; const char* src = learned ? "learned" : gPS.govFloor > 0 ? "govfloor" : "prior";
  if (lowG < fl) { fl = lowG; src = "low gap"; if (learned) g.floorEx = lowG; }
  const double S = Gq - fl;
  double dHp = 0; if (g.k > g.lo) dHp = (g.H[g.k - 1] > 0 && now - g.Ht[g.k - 1] < 120000) ? max(0.0, g.H[g.k - 1] - H50) : H50 * (govRatio(g.k) - 1);
  if (optGovLog) logf("power_gov win %u core %s jobs %zu | period p50 %.2f mean %.2f exec p50 %.2f gap p50 %.2f p%d %.2f p10 %.2f low %.2f ms | floor %.2f (%s) slack %.2f next step +%.2f ms | ok %d",
                      g.nWin, cName(kGovLadder[g.k]), n, P50, Pm, H50, G50, gPS.govQ, Gq, G10, lowG, fl, src, S, dHp, g.okWins);
  // 3. up
  if (g.k < g.hi) {
    if (learned && S < up) { snprintf(why, sizeof why, "slack %.2f ms < %.2f (gap p%d %.2f - floor %.2f %s); period p50 %.2f exec p50 %.2f ms", S, up, gPS.govQ, Gq, fl, src, P50, H50);
      govApply(g.k + 1, why); return; }
    const bool seenFree = g.verT[g.k] > 0 && now - g.verT[g.k] < 30000 && Gq >= g.verG[g.k] - 0.2;   // this gap level was free of a stall not long ago
    if (!learned && Gq - lowG < up && !seenFree && now >= g.upProbeAt) {
      snprintf(why, sizeof why, "up probe: gap p%d %.2f ms at its low %.2f, floor not known; period p50 %.2f exec p50 %.2f ms", gPS.govQ, Gq, lowG, P50, H50);
      g.pP = P50; g.pPm = Pm; g.pH = H50; g.pG = G50; g.pGlo = G10; if (govApply(g.k + 1, why)) g.probe = 1; return; } }
  // 4. down (respect emergency spike floor & V36 workload floor, and never step down into predicted > 11.5 ms exec)
  const int effLo = min(g.hi, max({g.lo, g.workloadLo, (now < g.emFloorUntil) ? g.emFloor : 0}));
  if (g.k > effLo && now >= g.holdUntil && S - dHp >= down && (H50 + dHp) <= 11.5) {
    if (++g.okWins >= optGovDownWins) {
      snprintf(why, sizeof why, "slack %.2f ms (gap p%d %.2f - floor %.2f %s) - step %.2f >= %.2f in %d windows; period p50 %.2f exec p50 %.2f ms", S, gPS.govQ, Gq, fl, src, dHp, down, optGovDownWins, P50, H50);
      g.pP = P50; g.pPm = Pm; g.pH = H50; g.pG = G50; g.pGlo = G10; if (govApply(g.k - 1, why)) g.probe = -1; } }
  else g.okWins = 0; }
// A job that is not part of a frame chain (RUN message): the governor goes back to the top and forgets its window.
static void govNotChain() {
  Gov& g = gGov; if (!g.active) return; g.client = -1; govClearWin(); g.probe = 0; g.lowN = g.lowI = 0; g.floorExT = -1e18; g.emFloor = 0; g.emFloorUntil = 0; g.workloadLo = 0; g.lowFpsCap = false; g.hmxSleepTier = 2; g.hmxWakeProbe = false;
  if (g.k != g.hi) govApply(g.hi, "a RUN message (not a frame chain): top corner"); }
struct GovCtx {
  int clientId = 0, activeClients = 0;
  bool isFg = false, isCapped = false, isLowFpsCap = false;
  bool anySrActive = false, anySrUncapped = false, allSrLowFpsCap = false;
  double tKick = 0, tDone = 0, exMs = 0, totalDuty = 0, critMs = 0, dtEma = 0;
};
// Vela 3-tier cadence- & multi-client-aware inter-frame HMX sleep + closed-loop wake-penalty guard.
// Steps up (warmer) immediately with zero delay; steps down (deeper sleep) with 2 s hysteresis.
static void govUpdateHmxSleep(const GovCtx& ctx) {
  Gov& g = gGov;
  if (g.hmxMinTier > 0 && ctx.tDone >= g.hmxMinTierUntil) g.hmxMinTier = 0;
  if (g.hmxWakeProbe) {
    if (g.hmxSleepTier != 0 || ctx.activeClients >= 2 || g.k != g.hmxProbeK) {
      g.hmxWakeProbe = false;
    } else {
      g.hmxProbeSumEx += ctx.exMs;
      if (++g.hmxProbeJobs >= 20) {
        g.hmxWakeProbe = false;
        const double meanEx = g.hmxProbeSumEx / 20.0;
        if (g.hmxProbePreEx > 1.0 && meanEx > g.hmxProbePreEx + max(0.45, 0.12 * g.hmxProbePreEx)) {
          g.hmxMinTier = 1;
          g.hmxMinTierUntil = ctx.tDone + 120000.0;
          g.hmxSleepTier = 1;
          g.hmxTierHoldUntil = ctx.tDone + 2000.0;
          logf("power_gov HMX wake-penalty guard: tier 0 exec %.2f -> %.2f ms at %s -> hold tier 1 (4000 us) for 120s",
               g.hmxProbePreEx, meanEx, cName(kGovLadder[g.k]));
        }
      }
    }
  }
  const bool isEco = gPS.gov && !gPS.govAuto && gPS.govDown <= 350;
  const double idleGap = (ctx.dtEma > 1.0) ? (ctx.dtEma - ctx.exMs) : 0.0;
  int wantTier = 1;
  if (!gPS.sleep || g.sleepForcedOff || g.k > g.hi || ctx.totalDuty > 0.58 || (ctx.dtEma > 1.0 && ctx.dtEma < 10.5)) {
    wantTier = 2;
  } else if (ctx.activeClients >= 2) {
    wantTier = 1;
  } else if (isEco ? (ctx.totalDuty < 0.50 && (ctx.dtEma <= 1.0 || idleGap >= 3.5))
                   : (ctx.totalDuty < 0.45 && idleGap >= 5.0)) {
    wantTier = 0;
  }
  if (wantTier < g.hmxMinTier) wantTier = g.hmxMinTier;
  if (wantTier > g.hmxSleepTier) {
    g.hmxSleepTier = wantTier;
    g.hmxWakeProbe = false;
    g.hmxTierHoldUntil = ctx.tDone + 2000.0;
    diagWriteStatus(true);
  } else if (wantTier < g.hmxSleepTier && ctx.tDone >= g.hmxTierHoldUntil) {
    if (wantTier == 0) {
      g.hmxWakeProbe = true;
      g.hmxProbeJobs = 0;
      g.hmxProbeK = g.k;
      g.hmxProbePreEx = (g.H[g.k] > 0.0) ? g.H[g.k] : ctx.exMs;
      g.hmxProbeSumEx = 0.0;
    }
    g.hmxSleepTier = wantTier;
    g.hmxTierHoldUntil = ctx.tDone + 2000.0;
    diagWriteStatus(true);
  }
}
// Called after every good execute: tKick = when the daemon read the kick/run, tDone = after done was signalled.
static void govJob(const GovCtx& ctx) {
  Gov& g = gGov; if (!g.active) return;
  const int clientId = ctx.clientId, activeClients = ctx.activeClients;
  const double tKick = ctx.tKick, tDone = ctx.tDone, exMs = ctx.exMs, totalDuty = ctx.totalDuty, critMs = ctx.critMs, dtEma = ctx.dtEma;
  gGovInSrJob = !ctx.isFg;
  g.lowFpsCap = (activeClients >= 2 && ctx.anySrActive) ? ctx.allSrLowFpsCap : ctx.isLowFpsCap;
  govUpdateHmxSleep(ctx);
  // Sync adaptive 3-tier HMX_TIMEOUT_INTERVAL_US (500 us / 4000 us / 50000 us) without forcing a corner step.
  if (isQnn && gPerf && gVoted && gOptHmxTmoOk) {
    const PowerSet E = psEff();
    const uint32_t wantTmo = wantHmxTimeoutUs(true, E);
    if (gLastHmxTmo != UINT32_MAX && wantTmo != gLastHmxTmo) {
      std::lock_guard<std::mutex> ql(gQnnMu);
      powerSendExtras(true, E);
    }
  }
  // Thermal-cap probe: if we boosted to MAX and 15 jobs yield < 3% speedup vs TURBO, thermal governor is capping cDSP clocks.
  // Stop fighting it with MAX + sleep=0; immediately drop back to TURBO, allow sleep=1, and hold off MAX boost for 30 s.
  if (g.k > g.hi && g.thermProbe) {
    g.thermSumEx += exMs;
    if (++g.thermJobs >= 15) {
      g.thermProbe = false;
      const double meanMaxEx = g.thermSumEx / 15.0;
      if (g.thermPreEx > 1.0 && meanMaxEx >= g.thermPreEx * 0.97) {
        g.thermCapUntil = tDone + 30000.0;
        g.sleepForcedOff = false; g.sleepHoldUntil = tDone + 2000.0;
        if (g.emFloorUntil > tDone + 30000.0) g.emFloorUntil = tDone + 30000.0;
        char why[160]; snprintf(why, sizeof why, "thermal cap detected: max %.2f ms vs turbo %.2f ms (<3%% gain) -> drop to turbo, allow sleep", meanMaxEx, g.thermPreEx);
        govApply(g.hi, why); return;
      }
    }
  }
  const bool thermCapped = tDone < g.thermCapUntil;
  const double emHoldDur = thermCapped ? 30000.0 : 120000.0;
  // 1. Instant emergency / high-occupancy step-up (zero-window delay): never approach VELA_NPU_SLOW_MS or starve concurrent clients!
  if (gPS.govAuto && activeClients <= 1) {
    const int kBoostMax = GOV_MAX; // max (0xA0)
    const bool budgetTight = dtEma > 4.0 && exMs > 0.62 * dtEma;
    const bool budgetWarn = dtEma > 4.0 && exMs > 0.50 * dtEma;
    if (budgetTight || (g.k < g.hi && budgetWarn)) g.spikeCnt++;
    else if (exMs <= 14.5) g.spikeCnt = 0;
    // Boost immediately to MAX if 250ms sliding-window occupancy > 60% or exec approaches budget at >= TURBO (unless thermal-capped).
    if (!thermCapped && g.k < kBoostMax && (totalDuty > 0.60 || (g.k >= g.hi && (exMs > 14.5 || (budgetTight && g.spikeCnt >= 2))))) {
      g.spikeCnt = 0; g.scDownCnt = 0; g.mcDownCnt = 0; g.scLastT = tDone;
      g.holdUntil = tDone + 5000.0; g.sleepForcedOff = true; g.sleepHoldUntil = tDone + 2000.0;
      g.thermProbe = true; g.thermJobs = 0; g.thermPreEx = (g.H[g.hi] > 0.0 ? g.H[g.hi] : exMs); g.thermSumEx = 0.0;
      char why[160]; snprintf(why, sizeof why, "auto boost to max: occ %.0f%% exec %.2f ms (dt %.1f ms)", totalDuty * 100.0, exMs, dtEma);
      govApply(kBoostMax, why); return;
    }
    // Jump immediately back to TURBO if stepped down and occupancy > 42% or exec spikes toward frame budget.
    if (g.k < g.hi && (exMs > 14.5 || totalDuty > 0.42 || (budgetWarn && g.spikeCnt >= 2))) {
      const int badK = g.k;
      g.spikeCnt = 0; g.scDownCnt = 0; g.mcDownCnt = 0; g.scLastT = tDone;
      g.scHoldMs = (tDone - g.scLastDownT < 20000.0) ? min(g.scHoldMs * 2.0, 30000.0) : 3000.0;
      g.holdUntil = tDone + g.scHoldMs;
      if (exMs > 14.5 && badK + 1 <= g.hi) {
        g.emFloor = max(g.emFloor, badK + 1);
        g.emFloorUntil = tDone + emHoldDur;
      }
      char why[160]; snprintf(why, sizeof why, "auto step-up to turbo: exec %.2f ms (dt %.1f ms occ %.0f%%, hold %.0fs)",
                              exMs, dtEma, totalDuty * 100.0, g.scHoldMs / 1000.0);
      govApply(g.hi, why); return;
    }
  } else {
    if (g.k < g.hi && (exMs > 14.5 || (dtEma > 4.0 && exMs > 0.62 * dtEma && ++g.spikeCnt >= 2))) {
      const int badK = g.k;
      g.spikeCnt = 0; g.mcDownCnt = 0; g.holdUntil = tDone + 4000;
      if (exMs > 14.5 && badK + 1 <= g.hi) {
        g.emFloor = max(g.emFloor, badK + 1);
        g.emFloorUntil = tDone + emHoldDur;
      }
      char why[160]; snprintf(why, sizeof why, "emergency step-up: exec %.2f ms (dt %.1f ms duty %.0f%%, floor %s)",
                              exMs, dtEma, totalDuty * 100.0, cName(kGovLadder[max(g.lo, g.emFloor)]));
      govApply(g.hi, why); return;
    }
    if (exMs <= 14.5 && !(dtEma > 4.0 && exMs > 0.62 * dtEma)) g.spikeCnt = 0;
  }

  // 2. Multi-client Auto-Eco & Boost (e.g. Upscaler + ML FrameGen running together!)
  // Uses true 250 ms sliding-window cDSP occupancy (totalDuty) with hysteresis and V36 cadence-aware floor.
  if (activeClients >= 2) {
    g.client = -1; govClearWin(); g.probe = 0;
    const int kBoostMax = GOV_MAX; // max (0xA0)
    // Hysteretic sleep policy: allow HTP sleep=1 at 30/40 FPS when occupancy < 34% (saves 0.4-0.8 W);
    // force sleep=0 only when occupancy > 45% or in contention boost above g.hi (and never when thermal-capped).
    if (!thermCapped && !g.sleepForcedOff && (totalDuty > 0.45 || g.k > g.hi)) {
      g.sleepForcedOff = true; g.sleepHoldUntil = tDone + 2000.0;
    } else if (g.sleepForcedOff && (thermCapped || (totalDuty < 0.34 && g.k <= g.hi && tDone >= g.sleepHoldUntil))) {
      g.sleepForcedOff = false; g.sleepHoldUntil = tDone + 2000.0;
    }
    if (!thermCapped && totalDuty > 0.65 && g.k < kBoostMax) {
      g.mcDownCnt = 0; g.holdUntil = tDone + 5000; g.sleepForcedOff = true; g.sleepHoldUntil = tDone + 2000.0;
      if (g.k + 1 >= kBoostMax) { g.thermProbe = true; g.thermJobs = 0; g.thermPreEx = (g.H[g.hi] > 0.0 ? g.H[g.hi] : exMs); g.thermSumEx = 0.0; }
      char why[160]; snprintf(why, sizeof why, "multi-client contention boost (%d clients, occ %.0f%%, crit %.2f ms)", activeClients, totalDuty * 100.0, critMs);
      govApply(min(g.k + 1, kBoostMax), why); return;
    }
    if (totalDuty > 0.38 && g.k < g.hi) {
      g.mcDownCnt = 0;
      g.mcHoldMs = (tDone - g.mcLastDownT < 20000.0) ? min(g.mcHoldMs * 2.0, 30000.0) : 4000.0;
      g.holdUntil = tDone + g.mcHoldMs;
      char why[160]; snprintf(why, sizeof why, "multi-client pressure (%d clients, occ %.0f%%, crit %.2f ms, hold %.0fs): top corner", activeClients, totalDuty * 100.0, critMs, g.mcHoldMs / 1000.0);
      govApply(g.hi, why); return;
    }
    // V36 multi-client floor: never starve an uncapped active upscaler (removes the old critMs <= 3.5 loophole).
    // Only allow nom/svs_plus when active upscalers are capped (svs_plus only if isLowFpsCap && totalDuty < 0.22).
    const int baseLo = (tDone < g.emFloorUntil) ? max(g.lo, g.emFloor) : g.lo;
    int mcLo = baseLo;
    if (ctx.anySrUncapped) {
      mcLo = max(baseLo, GOV_NOM_PLUS);
    } else if (ctx.anySrActive) {
      mcLo = (ctx.allSrLowFpsCap && totalDuty < 0.22) ? max(baseLo, GOV_SVS_PLUS) : max(baseLo, GOV_NOM);
    }
    mcLo = min(mcLo, g.hi);
    if (g.k < mcLo) {
      g.mcDownCnt = 0; g.mcLastT = tDone;
      g.holdUntil = max(g.holdUntil, tDone + 8000.0);
      char why[160]; snprintf(why, sizeof why, "multi-client v36 floor %s (%d clients, srUncap=%d srLowCap=%d, occ %.0f%%)",
                              cName(kGovLadder[mcLo]), activeClients, (int)ctx.anySrUncapped, (int)ctx.allSrLowFpsCap, totalDuty * 100.0);
      govApply(mcLo, why); return;
    }
    { const PowerSet E = psEff(); const int wantSleep = E.sleep ? 1 : 0;
      const bool needSleep = gGovLastSleep >= 0 && wantSleep != gGovLastSleep;
      const bool needBus = gGovLastBus != 0 && E.bus != gGovLastBus;
      const bool needMode = gGovLastMode != UINT32_MAX && E.mode != gGovLastMode;
      if ((needSleep || needBus || needMode) && tDone >= gGovSleepRetryAt) {
        char why[160]; snprintf(why, sizeof why, "multi-client policy sync sleep=%d bus=%s mode=%s (%d clients, occ %.0f%%, crit %.2f ms)",
                                wantSleep, cName(E.bus), mName(E.mode), activeClients, totalDuty * 100.0, critMs);
        govApply(g.k, why); return;
      } }
    if (g.k > g.hi && tDone >= g.holdUntil && totalDuty < 0.48) {
      if (++g.mcDownCnt >= 40 && tDone - g.mcLastT >= 1000.0) {
        g.mcDownCnt = 0; g.mcLastT = tDone;
        char why[160]; snprintf(why, sizeof why, "multi-client relax (%d clients, occ %.0f%%, crit %.2f ms)", activeClients, totalDuty * 100.0, critMs);
        govApply(g.k - 1, why); return;
      }
      return;
    }
    const double ecoDutyCap = (ctx.anySrActive && ctx.allSrLowFpsCap) ? 0.22 : 0.24;
    const double mcRatio = govRatio(g.k);
    if (g.k > mcLo && tDone >= g.holdUntil && totalDuty > 0.01 && totalDuty < ecoDutyCap &&
        totalDuty * mcRatio <= 0.30 && critMs * mcRatio <= 11.5) {
      if (++g.mcDownCnt >= 60 && tDone - g.mcLastT >= 2500.0) {
        g.mcDownCnt = 0; g.mcLastT = tDone; g.mcLastDownT = tDone;
        char why[160]; snprintf(why, sizeof why, "multi-client eco (%d clients, occ %.0f%% -> %.0f%%, crit %.2f ms, floor %s)",
                                activeClients, totalDuty * 100.0, totalDuty * mcRatio * 100.0, critMs, cName(kGovLadder[mcLo]));
        govApply(g.k - 1, why); return;
      }
    } else {
      g.mcDownCnt = 0; g.mcLastT = tDone;
    }
    return;
  }
  // Single active client: hysteretic sleep policy (allow sleep=1 at 30/40 FPS and low-duty 60 FPS; force sleep=0 only under >55% duty or MAX boost).
  if (!thermCapped && !g.sleepForcedOff && (totalDuty > 0.55 || g.k > g.hi)) {
    g.sleepForcedOff = true; g.sleepHoldUntil = tDone + 2000.0;
  } else if (g.sleepForcedOff && (thermCapped || (totalDuty < 0.40 && g.k <= g.hi && tDone >= g.sleepHoldUntil))) {
    g.sleepForcedOff = false; g.sleepHoldUntil = tDone + 2000.0;
  }
  // Check client switch BEFORE g.k > g.hi so a new client never inherits a killed client's MAX boost!
  if (clientId != g.client) {   // new single client: start at TURBO (g.hi), reset adaptive state
    const bool had = g.client >= 0; g.client = clientId; g.lastKick = tKick; g.lastDone = tDone; govClearWin(); g.probe = 0; g.lowN = g.lowI = 0; g.floorExT = -1e18; g.emFloor = 0; g.emFloorUntil = 0; g.workloadLo = 0; g.thermProbe = false; g.hmxSleepTier = 2; g.hmxWakeProbe = false; g.hmxTierHoldUntil = tDone + 2000.0;
    for (int i = 0; i < GOV_NL; i++) { g.H[i] = 0; g.Ht[i] = 0; }
    g.scDownCnt = 0; g.scLastT = tDone; g.scHoldMs = 3000.0;
    if (g.k != g.hi) govApply(g.hi, had ? "another client: top corner" : "first client: top corner");
    else if (gGovLastSleep >= 0 && ((psEff().sleep ? 1 : 0) != gGovLastSleep || (gGovLastBus != 0 && psEff().bus != gGovLastBus) || (gGovLastMode != UINT32_MAX && psEff().mode != gGovLastMode)) && tDone >= gGovSleepRetryAt)
      govApply(g.k, "single active client: restore sleep/bus/mode policy");
    return; }
  // Single active client above g.hi (MAX / TURBO_PLUS boost): in --power-preset auto, smoothly relax once load drops; else restore g.hi immediately.
  if (g.k > g.hi) {
    if (!gPS.govAuto) { govApply(g.hi, "back to single active client: restore top corner"); return; }
    if (tDone >= g.holdUntil && totalDuty < 0.45 && exMs < 11.5 && (dtEma <= 4.0 || exMs < 0.45 * dtEma)) {
      if (++g.scDownCnt >= 20 && tDone - g.scLastT >= 1000.0) {
        g.scDownCnt = 0; g.scLastT = tDone;
        char why[160]; snprintf(why, sizeof why, "auto relax from boost: occ %.0f%% exec %.2f ms (dt %.1f ms)", totalDuty * 100.0, exMs, dtEma);
        govApply(g.k - 1, why); return;
      }
    } else {
      g.scDownCnt = 0; g.scLastT = tDone;
    }
    return;
  }
  { const PowerSet E = psEff(); const int wantSleep = E.sleep ? 1 : 0;
    const bool needSleep = gGovLastSleep >= 0 && wantSleep != gGovLastSleep;
    const bool needBus = gGovLastBus != 0 && E.bus != gGovLastBus;
    const bool needMode = gGovLastMode != UINT32_MAX && E.mode != gGovLastMode;
    if ((needSleep || needBus || needMode) && tDone >= gGovSleepRetryAt) {
      char why[160]; snprintf(why, sizeof why, "single-client policy sync sleep=%d bus=%s mode=%s hmxTier=%d (occ %.0f%%, dt %.1f ms)",
                              wantSleep, cName(E.bus), mName(E.mode), g.hmxSleepTier, totalDuty * 100.0, dtEma);
      govApply(g.k, why); } }
  const double P = tKick - g.lastKick, G = tKick - g.lastDone; g.lastKick = tKick; g.lastDone = tDone;
  if (P > 2000) { govClearWin(); g.probe = 0; g.lowN = g.lowI = 0; g.floorExT = -1e18; g.emFloor = 0; g.emFloorUntil = 0; g.workloadLo = 0; g.scDownCnt = 0; g.scLastT = tDone; if (g.k != g.hi) govApply(g.hi, "first job after a pause > 2 s: top corner"); return; }

  // Maintain per-corner exec EMA so exTop is known immediately in V36 govAuto.
  g.H[g.k] = (g.H[g.k] > 0.0) ? (0.85 * g.H[g.k] + 0.15 * exMs) : exMs;
  g.Ht[g.k] = tDone;

  // V36 single-client --power-preset auto: workload- & cadence-aware governor.
  if (gPS.govAuto) {
    const double curEx = critMs > 0.0 ? critMs : exMs;
    double exTop = (g.H[g.hi] > 0.0 && (tDone - g.Ht[g.hi]) < 120000.0) ? g.H[g.hi] : curEx;
    if (g.H[g.hi] <= 0.0 && g.k < g.hi) {
      double f = 1.0;
      for (int i = g.k + 1; i <= g.hi; i++) f *= govRatio(i);
      exTop /= f;
    }
    const bool isV79Plus = effectiveHtpArch() >= 79;
    const double heavyThresh = isV79Plus ? 2.8 : 4.5;
    const double fastTurThresh = isV79Plus ? 1.8 : 2.8;
    const bool isHeavySr = !ctx.isFg && exTop >= heavyThresh;
    int workloadFloor = GOV_SVS_PLUS;
    if (ctx.isFg) {
      // Respect sticky SR floor (6s window) across loading pauses so FG never bounces nom_plus -> svs_plus -> nom_plus.
      if (ctx.anySrUncapped) workloadFloor = GOV_NOM_PLUS;
      else if (ctx.anySrActive && !ctx.allSrLowFpsCap) workloadFloor = GOV_NOM;
      else if (ctx.isLowFpsCap && exTop < 3.5) workloadFloor = GOV_SVS;
      else workloadFloor = GOV_SVS_PLUS;
    } else if (!isHeavySr) {
      // Fast critical-path upscaler (e.g. nf4_k1h_270/324/360, anf*, cunny*):
      // Uncapped -> turbo (exTop < fastTurThresh) or nom_plus; 60 FPS cap -> nom; <=45 FPS cap -> svs (light <3.5ms) or svs_plus.
      if (!ctx.isCapped) workloadFloor = (exTop < fastTurThresh) ? GOV_TURBO : GOV_NOM_PLUS;
      else if (!ctx.isLowFpsCap) workloadFloor = GOV_NOM;
      else workloadFloor = (exTop < 3.5) ? GOV_SVS : GOV_SVS_PLUS;
    } else {
      // Heavy thermal upscaler (e.g. 1080p nf4_k1h): uncapped/60fps uses R4 slack/stall-verified scaling down to nom; <=45fps allows svs_plus.
      workloadFloor = ctx.isLowFpsCap ? GOV_SVS_PLUS : GOV_NOM;
    }
    const int baseLo = (tDone < g.emFloorUntil) ? max(g.lo, g.emFloor) : g.lo;
    const int effLo = min(g.hi, max(baseLo, workloadFloor));
    g.workloadLo = effLo;
    if (g.k < effLo) {
      g.scDownCnt = 0; g.scLastT = tDone;
      g.holdUntil = max(g.holdUntil, tDone + 8000.0);
      char why[160]; snprintf(why, sizeof why, "v36 workload floor %s (exTop %.2f ms, cap=%d lowCap=%d fg=%d)",
                              cName(kGovLadder[effLo]), exTop, (int)ctx.isCapped, (int)ctx.isLowFpsCap, (int)ctx.isFg);
      govApply(effLo, why); return;
    }
    // Heavy thermal upscaler when not low-FPS capped: delegate down/up scaling to R4's kick-period stall-verified window!
    if (isHeavySr && !ctx.isLowFpsCap) {
      // Fall through to R4 window below (respecting g.workloadLo = GOV_NOM, while boost >60% occ stays active above).
    } else {
      // Gentle 1-step climb when occupancy rises into 34..42% or exec grows past 42% of frame budget.
      if (g.k < g.hi && (totalDuty > 0.34 || (dtEma > 4.0 && curEx > 0.42 * dtEma))) {
        g.scDownCnt = 0; g.scLastT = tDone;
        g.scHoldMs = (tDone - g.scLastDownT < 20000.0) ? min(g.scHoldMs * 2.0, 30000.0) : 3000.0;
        g.holdUntil = tDone + g.scHoldMs;
        char why[160]; snprintf(why, sizeof why, "auto step-up: occ %.0f%% exec %.2f ms (dt %.1f ms, hold %.0fs)",
                                totalDuty * 100.0, curEx, dtEma, g.scHoldMs / 1000.0);
        govApply(g.k + 1, why); return;
      }
      const double ratio = govRatio(g.k);
      const double predOcc = totalDuty * ratio;
      const double predEx = curEx * ratio;
      const double dutyMax = ctx.isFg ? 0.28 : 0.26;
      const double maxExForBudget = ctx.isFg ? ((dtEma > 4.0) ? 0.25 * dtEma : 8.5)
                                             : ((dtEma > 4.0) ? min(10.0, 0.35 * dtEma) : 8.5);
      const bool fgOk = !ctx.isFg || (dtEma <= 4.0 || curEx < 0.25 * dtEma);
      if (g.k > effLo && tDone >= g.holdUntil && totalDuty > 0.005 && totalDuty < dutyMax && fgOk &&
          predOcc <= 0.30 && predEx <= maxExForBudget) {
        if (++g.scDownCnt >= 45 && tDone - g.scLastT >= 2500.0) {
          g.scDownCnt = 0; g.scLastT = tDone; g.scLastDownT = tDone;
          char why[160]; snprintf(why, sizeof why, "auto eco: occ %.0f%% -> %.0f%% exec %.2f -> %.2f ms (dt %.1f ms, floor %s)",
                                  totalDuty * 100.0, predOcc * 100.0, curEx, predEx, dtEma, cName(kGovLadder[effLo]));
          govApply(g.k - 1, why); return;
        }
      } else {
        g.scDownCnt = 0; g.scLastT = tDone;
      }
      return;
    }
  } else {
    g.workloadLo = 0;
  }

  if (P > 100) { govClearWin(); g.probe = 0; return; }   // a menu or a hitch: not a frame cadence
  if (g.skip > 0) { g.skip--; return; }
  if (g.vG.empty()) g.winT0 = tKick;
  g.vG.push_back(G); g.vP.push_back(P); g.vH.push_back(exMs);
  if ((int)g.vG.size() < optGovWinJobs || tDone - g.winT0 < optGovWinMs) return;
  govWindow(tDone); }
// env start values of the governor; returns "" or the reason
static string govEnv() {
  auto num = [](const char* k, int lo, int hi, int* o) -> string { const char* v = getenv(k); if (!v || !*v) return ""; char* e = nullptr; long x = strtol(v, &e, 10);
    if (*e || x < lo || x > hi) return string(k) + " must be " + to_string(lo) + ".." + to_string(hi); *o = (int)x; return ""; };
  string r;
  if (!(r = num("FSR4NPUD_POWER_GOV", 0, 1, &optGov)).empty()) return r; if (!(r = num("FSR4NPUD_POWER_GOV_DOWN_US", 0, 20000, &optGovDownUs)).empty()) return r;
  if (!(r = num("FSR4NPUD_POWER_GOV_UP_US", 0, 20000, &optGovUpUs)).empty()) return r; if (!(r = num("FSR4NPUD_POWER_GOV_Q", 1, 50, &optGovQ)).empty()) return r;
  if (!(r = num("FSR4NPUD_POWER_GOV_FLOOR_US", 0, 50000, &optGovFloorUs)).empty()) return r; if (!(r = num("FSR4NPUD_POWER_GOV_FLOOR_PCT", 1, 200, &optGovFloorPct)).empty()) return r;
  if (!(r = num("FSR4NPUD_POWER_GOV_LOG", 0, 1, &optGovLog)).empty()) return r; if (!(r = num("FSR4NPUD_POWER_GOV_WIN_JOBS", 5, 1000, &optGovWinJobs)).empty()) return r;
  if (!(r = num("FSR4NPUD_POWER_GOV_WIN_MS", 50, 10000, &optGovWinMs)).empty()) return r; if (!(r = num("FSR4NPUD_POWER_GOV_DOWN_WINS", 1, 100, &optGovDownWins)).empty()) return r;
  if (!(r = num("FSR4NPUD_POWER_SLEEP", 0, 1, &optPowerSleep)).empty()) return r;
  { int sl = (int)optPowerSleepLat; if (!(r = num("FSR4NPUD_POWER_SLEEPLAT", 1, 65535, &sl)).empty()) return r; optPowerSleepLat = (uint32_t)sl; }
  if (!(r = num("FSR4NPUD_HMX_SLEEP_US", 0, 50000, &optHmxSleepUs)).empty()) return r;
  if (const char* v = getenv("FSR4NPUD_POWER_GOV_RAILS")) { if (!strcmp(v, "core")) optGovRails = 0; else if (!strcmp(v, "both")) optGovRails = 1; else return "FSR4NPUD_POWER_GOV_RAILS must be core or both"; }
  if (const char* v = getenv("FSR4NPUD_POWER_GOV_MIN")) { bool ok = false; for (auto& t : kCorner) if (!strcmp(v, t.n) && govIdx(t.v) >= 0) { ok = true; optGovMin = t.v; } if (!ok) return "FSR4NPUD_POWER_GOV_MIN must be svs, svs_plus, nom, nom_plus, turbo, turbo_plus or max"; }
  if (const char* v = getenv("FSR4NPUD_STUB_CORNER_PCT")) { string s = v; size_t a = 0; while (a < s.size()) { size_t b = s.find(',', a); if (b == string::npos) b = s.size(); string t = s.substr(a, b - a); a = b + 1; size_t q = t.find('=');
      if (q == string::npos) return "FSR4NPUD_STUB_CORNER_PCT: name=percent,..."; int p = atoi(t.c_str() + q + 1); string nm = t.substr(0, q); int ix = -1;
      for (auto& c : kCorner) if (nm == c.n) ix = govIdx(c.v) >= 0 ? govIdx(c.v) : c.v == DCVS_VOLTAGE_VCORNER_SVS2 ? GOV_NL : -1;
      if (ix < 0 || p < 1 || p > 1000) return "FSR4NPUD_STUB_CORNER_PCT: bad entry " + t; gStubPct[ix] = p; } }
  return ""; }
static string dmabufExporter(int fd) {   // /proc/self/fdinfo exp_name of a dma-buf: system = kernel dma-heap, else the fastrpc exporter
  char p[64]; snprintf(p, sizeof p, "/proc/self/fdinfo/%d", fd); FILE* f = fopen(p, "r"); if (!f) return ""; char l[256]; string r;
  while (fgets(l, sizeof l, f)) if (!strncmp(l, "exp_name:", 9)) { char* q = l + 9; while (*q == ' ' || *q == '\t') q++; r = q; while (!r.empty() && (r.back() == '\n' || r.back() == ' ')) r.pop_back(); break; }
  fclose(f); return r; }

// ---------------- stub-mode allocator: the daemon's own Turnip device, exportable dma-buf (no root)
struct VkA { void* so = nullptr; PFN_vkGetInstanceProcAddr gipa = nullptr; VkInstance inst = 0; VkPhysicalDevice pd = 0; VkDevice dev = 0; VkPhysicalDeviceMemoryProperties mp{};
  PFN_vkCreateBuffer createBuffer; PFN_vkDestroyBuffer destroyBuffer; PFN_vkGetBufferMemoryRequirements req; PFN_vkAllocateMemory alloc; PFN_vkFreeMemory freeMem; PFN_vkGetMemoryFdKHR getFd; bool ok = false; };
static VkA VA;
static bool vkInit() {
  if (VA.ok) return true;
#ifdef FSR4NPUD_AS_LIBRARY
  if (VA.inst) return false;  // keep a failed partial initialization for shutdown
#endif
#ifdef __ANDROID__
  const char* lib = "libvulkan.so";
#else
  const char* lib = "libvulkan.so.1";
#endif
  void* h = VA.so;
  if (!h) VA.so = h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
  if (!h) { logf("vk: dlopen %s failed", lib); return false; }
  VA.gipa = (PFN_vkGetInstanceProcAddr)dlsym(h, "vkGetInstanceProcAddr");
  if (!VA.gipa) return false;
  auto createInst = (PFN_vkCreateInstance)VA.gipa(nullptr, "vkCreateInstance");
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_1; ai.pApplicationName = "fsr4npud";
  VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ic.pApplicationInfo = &ai; if (createInst(&ic, nullptr, &VA.inst) != VK_SUCCESS) return false;
  auto enumPd = (PFN_vkEnumeratePhysicalDevices)VA.gipa(VA.inst, "vkEnumeratePhysicalDevices"); uint32_t n = 1; VkPhysicalDevice pds[1];
  if (enumPd(VA.inst, &n, pds) < 0 || n < 1) return false; VA.pd = pds[0];
  ((PFN_vkGetPhysicalDeviceMemoryProperties)VA.gipa(VA.inst, "vkGetPhysicalDeviceMemoryProperties"))(VA.pd, &VA.mp);
  const char* ext[] = {"VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf"}; float pr = 1.0f;
  VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; q.queueCount = 1; q.pQueuePriorities = &pr;
  VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dc.queueCreateInfoCount = 1; dc.pQueueCreateInfos = &q; dc.enabledExtensionCount = 2; dc.ppEnabledExtensionNames = ext;
  if (((PFN_vkCreateDevice)VA.gipa(VA.inst, "vkCreateDevice"))(VA.pd, &dc, nullptr, &VA.dev) != VK_SUCCESS) return false;
  auto gdpa = (PFN_vkGetDeviceProcAddr)VA.gipa(VA.inst, "vkGetDeviceProcAddr");
  VA.createBuffer = (PFN_vkCreateBuffer)gdpa(VA.dev, "vkCreateBuffer"); VA.destroyBuffer = (PFN_vkDestroyBuffer)gdpa(VA.dev, "vkDestroyBuffer");
  VA.req = (PFN_vkGetBufferMemoryRequirements)gdpa(VA.dev, "vkGetBufferMemoryRequirements"); VA.alloc = (PFN_vkAllocateMemory)gdpa(VA.dev, "vkAllocateMemory");
  VA.freeMem = (PFN_vkFreeMemory)gdpa(VA.dev, "vkFreeMemory"); VA.getFd = (PFN_vkGetMemoryFdKHR)gdpa(VA.dev, "vkGetMemoryFdKHR");
  VA.ok = VA.getFd != nullptr; logf("vk allocator ready: %s", VA.ok ? "yes" : "no"); return VA.ok;
}
static int vkAllocFd(uint64_t size, VkDeviceMemory* memOut) {
  if (!vkInit()) return -1;
  VkExternalMemoryBufferCreateInfo eb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO}; eb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bc.pNext = &eb; bc.size = size; bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer b; if (VA.createBuffer(VA.dev, &bc, nullptr, &b) != VK_SUCCESS) return -1;
  VkMemoryRequirements mr; VA.req(VA.dev, b, &mr); uint32_t mt = 99;
  for (uint32_t i = 0; i < VA.mp.memoryTypeCount; i++) if ((mr.memoryTypeBits >> i & 1) && (VA.mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { mt = i; break; }
  VA.destroyBuffer(VA.dev, b, nullptr); if (mt == 99) return -1;
  VkExportMemoryAllocateInfo ex{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO}; ex.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ma.pNext = &ex; ma.allocationSize = mr.size; ma.memoryTypeIndex = mt;
  VkDeviceMemory m; if (VA.alloc(VA.dev, &ma, nullptr, &m) != VK_SUCCESS) return -1;
  VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR}; gi.memory = m; gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; int fd = -1;
  if (VA.getFd(VA.dev, &gi, &fd) != VK_SUCCESS) { VA.freeMem(VA.dev, m, nullptr); return -1; }
  *memOut = m; return fd;
}

static inline void dc_civac(uintptr_t x) {
#if defined(__aarch64__)
  asm volatile("dc civac, %0" ::"r"(x) : "memory");
#else
  (void)x;
#endif
}
static inline void dsb_sy() {
#if defined(__aarch64__)
  asm volatile("dsb sy" ::: "memory");
#else
  std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}
static inline void cpu_yield() {
#if defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
  asm volatile("pause" ::: "memory");
#else
  sched_yield();
#endif
}
static inline void civac4x(uintptr_t a, uintptr_t e) {
  uintptr_t x = a & ~63ul;
  while (x < e && (e - x) >= 256) {
    dc_civac(x);
    dc_civac(x + 64);
    dc_civac(x + 128);
    dc_civac(x + 192);
    x += 256;
  }
  for (; x < e; x += 64) dc_civac(x);
}
static void civacQuiesce();

static bool cleanFd(int fd, uint64_t n) {   // zero the buffer, then clean+invalidate it to the point of coherency once, before any device reads it
  void* m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); if (m == MAP_FAILED) { logf("cleanFd mmap: %s", strerror(errno)); return false; }
  dma_buf_sync s0{DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW}; ioctl(fd, DMA_BUF_IOCTL_SYNC, &s0); memset(m, 0, n);
  civac4x((uintptr_t)m, (uintptr_t)m + n);
  dsb_sy(); dma_buf_sync s1{DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW}; ioctl(fd, DMA_BUF_IOCTL_SYNC, &s1); munmap(m, n); return true; }
// qnn: which allocator? rpcmem is decided at the start. The Vulkan path needs a context for its self-test: it is decided at the first load (allocVkTest), and ALLOC waits until then.
static int createMemfd() {
#ifdef __ANDROID__
  // The libc wrapper is only public from API 30.
  return (int)syscall(SYS_memfd_create, "fsr4npu", MFD_CLOEXEC);
#else
  return memfd_create("fsr4npu", MFD_CLOEXEC);
#endif
}
#ifdef __ANDROID__
// AOSP native_handle_t prefix followed by numFds file descriptors. The
// accessor is not part of the API 26 NDK public surface.
struct AhbNativeHandle { int version, numFds, numInts, firstFd; };
using GetAhbHandle = const AhbNativeHandle* (*)(const AHardwareBuffer*);
static GetAhbHandle ahbGetHandle() {
  static const struct Accessor {
    void* so = nullptr;
    GetAhbHandle fn = nullptr;
    Accessor() {
      const char* name = "AHardwareBuffer_getNativeHandle";
      fn = (GetAhbHandle)dlsym(RTLD_DEFAULT, name);
      if (fn) return;
      // libandroid.so's dependencies vary by Android release.
      for (const char* lib : {"libnativewindow.so", "libandroid.so"}) {
        so = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
        if (!so) continue;
        fn = (GetAhbHandle)dlsym(so, name);
        if (fn) return;
        dlclose(so);
        so = nullptr;
      }
    }
    ~Accessor() { if (so) dlclose(so); }
  } get;
  return get.fn;
}

static int ahbAllocFd(uint64_t size, AHardwareBuffer** out) {
  const auto getHandle = ahbGetHandle();
  if (!getHandle || size == 0 || size > UINT32_MAX) return -1;
  AHardwareBuffer_Desc desc{};
  desc.width = (uint32_t)size;
  desc.height = desc.layers = 1;
  desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
  desc.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
               AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
  AHardwareBuffer* ahb = nullptr;
  const int rc = AHardwareBuffer_allocate(&desc, &ahb);
  if (rc != 0) { logf("AHardwareBuffer_allocate: %d", rc); return -1; }
  const auto* handle = getHandle(ahb);
  // BLOB stores its linear data in the first FD. The handle retains its own FD.
  int fd = handle && handle->numFds > 0 ? fcntl(handle->firstFd, F_DUPFD_CLOEXEC, 3) : -1;
  if (fd < 0) AHardwareBuffer_release(ahb);
  else *out = ahb;
  return fd;
}
#endif

static const char* stubAllocName() {
#ifdef __ANDROID__
  if (gAllocAhb) return "ahb";
#endif
  return gMemfd ? "memfd" : "vk";
}

static bool haveRpcmem() { return rAlloc && rToFd && rFree; }
static void allocDecide() {
  gAllocVk = false; string mode = optAlloc;
  if (mode == "memfd") { gAllocName = "rpcmem/test"; logf("allocator: memfd test mode, no dma-buf check"); return; }
  if (mode == "auto") { int h = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (h >= 0) { close(h); mode = "rpcmem"; logf("allocator auto: /dev/dma_heap/system is openable -> rpcmem"); }
    else {
      const int e = errno;
#ifdef __ANDROID__
      mode = heapUnavailable(e) ? "ahb" : "vk";
#else
      mode = "vk";
#endif
      logf("allocator auto: /dev/dma_heap/system not openable (%s) -> %s", strerror(e), mode.c_str());
    }
  }
#ifdef __ANDROID__
  if (mode == "ahb") { gAllocAhb = true; gAllocName = "ahb"; logf("allocator: Android hardware buffer"); return; }
#endif
  if (mode == "rpcmem") {   // without the heap libcdsprpc silently falls back to FASTRPC_IOCTL_ALLOC_DMA_BUFF (the teardown Oops described at optAlloc): check
    void* b = haveRpcmem() ? rAlloc(25, 1, 65536) : nullptr; int fd = b ? rToFd(b) : -1; string ex = fd >= 0 ? dmabufExporter(fd) : string("alloc failed"); if (b) rFree(b);
    if (ex == "system") { gAllocName = "rpcmem/heap"; logf("allocator: rpcmem on the kernel system dma-heap (exporter %s)", ex.c_str()); return; }
    if (optAlloc == "rpcmem") { gAllocName = "rpcmem/fastrpc"; logf("allocator: rpcmem FORCED, exporter '%s' is NOT the system dma-heap (teardown can Oops on 7.2.6)", ex.c_str()); return; }
    logf("allocator auto: rpcmem exporter '%s' is not the system dma-heap -> vk", ex.c_str()); }
  gAllocReady = false; gAllocName = "vk?"; }
static void allocVkTestCtx(Qnn_ContextHandle_t ctx, uint64_t bytes0, const Qnn_Tensor_t& t0, bool lockQnn) {   // can QNN register a Turnip dma-buf as SHARED_BUFFER? decided once
  gAllocReady = true;
  uint64_t n = (bytes0 + 4095) & ~4095ull; VkDeviceMemory vm = 0; int fd = vkAllocFd(n, &vm);
  if (fd < 0) { gAllocName = "rpcmem/fallback"; logf("allocator: vk export failed, using rpcmem (fastrpc-lifetime buffers)"); return; }
  Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT; QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof hd);
  md.memShape = {t0.v1.rank, t0.v1.dimensions, nullptr}; md.dataType = t0.v1.dataType;
  hd.type = QNN_HTP_MEM_SHARED_BUFFER; hd.size = n; hd.sharedBufferConfig.fd = fd; hd.sharedBufferConfig.offset = 0; md.memType = QNN_MEM_TYPE_CUSTOM; md.customInfo = &hd;
  Qnn_MemHandle_t mh = nullptr; Qnn_ErrorHandle_t e;
  if (lockQnn) { std::lock_guard<std::mutex> ql(gQnnMu); e = Q.memRegister(ctx, &md, 1, &mh); if (e == QNN_SUCCESS) Q.memDeRegister(&mh, 1); }
  else { e = Q.memRegister(ctx, &md, 1, &mh); if (e == QNN_SUCCESS) Q.memDeRegister(&mh, 1); }
  close(fd); VA.freeMem(VA.dev, vm, nullptr); gAllocVk = e == QNN_SUCCESS; gAllocName = gAllocVk ? "vk" : "rpcmem/fallback";
  logf("allocator: %s (vk SHARED_BUFFER self-test rc 0x%lx)", gAllocVk ? "vk dma-buf" : "rpcmem fallback", (unsigned long)e); }
static void allocVkTest(Graph* g) { allocVkTestCtx(g->CTX, g->bytes[0], g->T[0], true); }

// ---------------- clients & persistent epoll state
static int gEpFd = -1;
enum EpKind : uint64_t { EP_LISTEN = 1, EP_WAKE = 2, EP_SOCK = 3, EP_KICK = 4, EP_INOTIFY = 5 };
static inline uint64_t epTag(EpKind k, uint64_t val) { return (uint64_t(k) << 56) | (val & 0x00ffffffffffffffULL); }
static inline void epDelFd(int fd) { if (gEpFd >= 0 && fd >= 0) epoll_ctl(gEpFd, EPOLL_CTL_DEL, fd, nullptr); }

struct Client {
  int sock = -1, kick = -1, done = -1; uid_t uid = 0; pid_t pid = 0; int id = 0; Graph* g = nullptr; bool registered = false, quiet = false; uint32_t setupFlags = 0;
  bool sockInEp = false, kickInEp = false; uint32_t sockEpEv = UINT32_MAX;
  int fds[FSR4NPU_MAXT]; uint64_t fdSize[FSR4NPU_MAXT]; void* map[FSR4NPU_MAXT]; int nfd = 0;
  bool ready = false; uint32_t nt = 0; fsr4npu_tdesc t[FSR4NPU_MAXT];
  Qnn_MemHandle_t mh[FSR4NPU_MAXT]; Qnn_Tensor_t qt[FSR4NPU_MAXT]; bool regDma[FSR4NPU_MAXT];
  bool alt = false; fsr4npu_tdesc tAlt{}; Qnn_MemHandle_t mhAlt = nullptr; Qnn_Tensor_t qtAlt{};   // ping-pong input slot 1 (F_PINGPONG)
  bool alt2 = false; fsr4npu_tdesc tAlt2{}; Qnn_MemHandle_t mhAlt2 = nullptr; Qnn_Tensor_t qtAlt2{};   // 3-deep input slot 2 (F_PINGPONG3)
  bool altOut = false; uint64_t offOut1 = 0; Qnn_MemHandle_t mhOut1[FSR4NPU_MAXT]{}; Qnn_Tensor_t qtOut1[FSR4NPU_MAXT]{};   // output slot 1 (F_PINGPONG_OUT)
  void* rpcBase = nullptr; VkDeviceMemory vkMem = 0;
#ifdef __ANDROID__
  AHardwareBuffer* ahb = nullptr;
#endif
  void* stMap = nullptr; uint64_t stLen = 0; vector<double> vInv; long stale = 0;   // cached read-only view of the buffer (input invalidation / diagnostics)
  long frames = 0, errors = 0; vector<double> vExec, vFence, vSvc; double tConn = 0; bool timedOut = false;
  double lastArrivalMs = 0, lastDoneMs = 0, dtEmaMs = 0, exEmaMs = 0; uint32_t activeStreak = 0;
  double dtRing[32] = {}; int dtRingN = 0, dtRingI = 0; double dtP10 = 0, dtP50 = 0, dtP90 = 0;
  bool isCapped = false, isLowFpsCap = false; double capSinceMs = 0.0, lowCapSinceMs = 0.0;
};
static inline void epSyncClient(Client* c) {
  if (gEpFd < 0) return;
  Graph* g = c->g;
  // A client waits by not being read: until sizes & allocator are known, and after SETUP_OK until handles are registered.
  // EPOLLHUP | EPOLLERR are always delivered by epoll even when events == 0.
  const bool wait = g->st != Graph::FAILED && (!g->infoReady || (isQnn && !gAllocReady) || (c->ready && !c->registered));
  const uint32_t wantSockEv = wait ? 0u : EPOLLIN;
  if (c->sock >= 0 && (!c->sockInEp || c->sockEpEv != wantSockEv)) {
    epoll_event ev{}; ev.events = wantSockEv; ev.data.u64 = epTag(EP_SOCK, (uint64_t)(uint32_t)c->id);
    if (epoll_ctl(gEpFd, c->sockInEp ? EPOLL_CTL_MOD : EPOLL_CTL_ADD, c->sock, &ev) == 0) { c->sockInEp = true; c->sockEpEv = wantSockEv; }
  }
  const bool wantKick = c->ready && (c->registered || c->g->ng > 1) && c->kick >= 0;
  if (wantKick && !c->kickInEp) {
    epoll_event ev{}; ev.events = EPOLLIN; ev.data.u64 = epTag(EP_KICK, (uint64_t)(uint32_t)c->id);
    if (epoll_ctl(gEpFd, EPOLL_CTL_ADD, c->kick, &ev) == 0) c->kickInEp = true;
  } else if (!wantKick && c->kickInEp) {
    epDelFd(c->kick); c->kickInEp = false;
  }
}
static inline void pushCap(vector<double>& v, double x, size_t cap = 4096) {
  if (v.size() < cap) v.push_back(x);
  else v[v.size() ? ((size_t)(&v) ^ (size_t)(x * 1e6)) % cap : 0] = x;
}
static vector<Client*> clients; static int clientSeq = 0, clientsDone = 0; static bool gExiting = false;
static inline bool isFgName(const string& name) {
  return strncmp(name.c_str(), "mlfi_", 5) == 0 || strncmp(name.c_str(), "rife", 4) == 0;
}
static bool hasPendingSrKick() {
  if (gEpFd < 0 || clients.size() <= 1) return false;
  epoll_event pev[16];
  int n = epoll_wait(gEpFd, pev, 16, 0);
  for (int i = 0; i < n; i++) {
    const uint64_t tag = pev[i].data.u64;
    const EpKind kind = (EpKind)(tag >> 56);
    if ((kind != EP_KICK && kind != EP_SOCK) || !(pev[i].events & EPOLLIN)) continue;
    const int cid = (int)(uint32_t)(tag & 0xffffffffULL);
    for (Client* cl : clients) {
      if (cl->id == cid) {
        if (cl->g && !isFgName(cl->g->name)) return true;
        break;
      }
    }
  }
  return false;
}
static int activeClientCount() { return (int)clients.size(); }
static bool hasImminentSr(double now) {
  if (clients.size() <= 1) return false;
  for (Client* cl : clients) {
    if (!cl->ready || !cl->g || isFgName(cl->g->name)) continue;
    if (cl->lastDoneMs <= 0.0 || (now - cl->lastDoneMs) > 250.0) continue;
    if (cl->dtEmaMs <= 4.0 || cl->activeStreak < 5) continue;
    const double rem = (cl->lastArrivalMs + cl->dtEmaMs) - now;
    if (rem >= -5.0 && rem <= 5.0) return true;
  }
  return false;
}
static void trimLoaded();

static string fdLink(int fd) { char p[64], l[160] = {0}; snprintf(p, sizeof p, "/proc/self/fd/%d", fd); if (readlink(p, l, sizeof l - 1) < 0) return ""; return l; }
static void stat3(const char* k, vector<double> v, string& out) { if (v.empty()) return; sort(v.begin(), v.end()); char b[160];
  snprintf(b, sizeof b, " %s p50 %.3f p90 %.3f max %.3f ms", k, v[v.size() / 2], v[v.size() * 9 / 10], v.back()); out += b; }

static void unreg(Client* c) {
  bool anyH = c->mhAlt != nullptr || c->mhAlt2 != nullptr; for (uint32_t k = 0; k < FSR4NPU_MAXT; k++) anyH = anyH || c->mh[k] || c->mhOut1[k];
  std::unique_lock<std::mutex> ql(gQnnMu, std::defer_lock); if (isQnn && anyH) ql.lock();   // a client that never reached its context has nothing to deregister and does not wait for a load
  c->registered = false;
  for (uint32_t k = 0; k < FSR4NPU_MAXT; k++) {
    if (isQnn && c->mh[k]) { Qnn_ErrorHandle_t e = Q.memDeRegister(&c->mh[k], 1); if (e != QNN_SUCCESS) logf("client %d memDeRegister %u rc 0x%lx", c->id, k, (unsigned long)e); c->mh[k] = nullptr; }
  }
  if (isQnn && c->mhAlt) { Qnn_ErrorHandle_t e = Q.memDeRegister(&c->mhAlt, 1); if (e != QNN_SUCCESS) logf("client %d memDeRegister in1 rc 0x%lx", c->id, (unsigned long)e); c->mhAlt = nullptr; }
  if (isQnn && c->mhAlt2) { Qnn_ErrorHandle_t e = Q.memDeRegister(&c->mhAlt2, 1); if (e != QNN_SUCCESS) logf("client %d memDeRegister in2 rc 0x%lx", c->id, (unsigned long)e); c->mhAlt2 = nullptr; }
  for (uint32_t k = 0; k < FSR4NPU_MAXT; k++) if (isQnn && c->mhOut1[k]) { Qnn_ErrorHandle_t e = Q.memDeRegister(&c->mhOut1[k], 1); if (e != QNN_SUCCESS) logf("client %d memDeRegister out1 %u rc 0x%lx", c->id, k, (unsigned long)e); c->mhOut1[k] = nullptr; }
  c->alt = false; c->alt2 = false; c->altOut = false;
  if (ql.owns_lock()) ql.unlock();
  if (c->stMap) { civacQuiesce(); munmap(c->stMap, c->stLen); c->stMap = nullptr; c->stLen = 0; }
  for (int i = 0; i < c->nfd; i++) { if (c->map[i]) munmap(c->map[i], c->fdSize[i]); c->map[i] = nullptr; if (c->fds[i] >= 0 && !(i == 0 && c->rpcBase)) close(c->fds[i]); c->fds[i] = -1; }
  c->nfd = 0;
#ifdef __ANDROID__
  if (c->ahb) { AHardwareBuffer_release(c->ahb); c->ahb = nullptr; }
#endif
  if (c->rpcBase && rFree) { rFree(c->rpcBase); c->rpcBase = nullptr; }
  if (c->vkMem && VA.ok) { VA.freeMem(VA.dev, c->vkMem, nullptr); c->vkMem = 0; }
  if (c->kickInEp) { epDelFd(c->kick); c->kickInEp = false; }
  { std::lock_guard<std::mutex> nl(gExecNotifyMu);
    if (c->done >= 0 && gExecDone.load(std::memory_order_relaxed) == c->done) gExecDone.store(-1, std::memory_order_relaxed);
    if (c->kick >= 0) close(c->kick);
    if (c->done >= 0) close(c->done);
  }
  c->kick = c->done = -1;
  c->ready = false;
}
static void dropClient(Client* c, const char* why) {
  string s; stat3("exec", c->vExec, s); stat3("fence_wait", c->vFence, s); stat3("service", c->vSvc, s); stat3("inval", c->vInv, s); if (c->stale) { char b[48]; snprintf(b, sizeof b, " stale_frames %ld", c->stale); s += b; }
  if (!c->quiet) logf("client %d of @%s (pid %d uid %u) gone: %s; frames %ld errors %ld over %.1f s;%s", c->id, c->g->sock.c_str(), (int)c->pid, (unsigned)c->uid, why, c->frames, c->errors, (now_ms() - c->tConn) / 1e3, s.c_str());
  Graph* g = c->g; unreg(c);
  if (c->sockInEp) { epDelFd(c->sock); c->sockInEp = false; }
  { std::lock_guard<std::mutex> nl(gExecNotifyMu);
    if (c->sock >= 0 && gExecSock.load(std::memory_order_relaxed) == c->sock) gExecSock.store(-1, std::memory_order_relaxed);
    if (c->sock >= 0) close(c->sock);
  }
  clients.erase(find(clients.begin(), clients.end(), c)); delete c; clientsDone++;
  gHasClients.store((int)clients.size(), std::memory_order_relaxed);
  if ((int)clients.size() < 2) gLastActiveClients = (int)clients.size();
  g->pins--; g->lastUse = now_ms();   // after unreg: every mem handle of a context is gone before the context can be freed
  if (clients.empty()) { gIdleSince = now_ms(); gOccWin.clear(); gOccSumMs = 0.0; gOccRecomputeCnt = 0; gGovDeferCnt = 0; wdWake(false); }
  if (!gExiting) { trimLoaded(); diagFlushLog(true); diagWriteStatus(true); }
}
static void msgInit(fsr4npu_msg& m, uint32_t type) { memset(&m, 0, sizeof m); m.magic = FSR4NPU_MAGIC; m.version = FSR4NPU_VERSION; m.type = type; }
static bool sendMsg(Client* c, const fsr4npu_msg& m, const int* fds = nullptr, int nfd = 0) {
  iovec io{(void*)&m, sizeof m}; char cm[CMSG_SPACE(sizeof(int) * FSR4NPU_MAXFD)]; memset(cm, 0, sizeof cm); msghdr mh{}; mh.msg_iov = &io; mh.msg_iovlen = 1;
  if (nfd > 0) { mh.msg_control = cm; mh.msg_controllen = CMSG_SPACE(sizeof(int) * nfd); cmsghdr* h = CMSG_FIRSTHDR(&mh); h->cmsg_level = SOL_SOCKET; h->cmsg_type = SCM_RIGHTS; h->cmsg_len = CMSG_LEN(sizeof(int) * nfd); memcpy(CMSG_DATA(h), fds, sizeof(int) * nfd); }
  return sendmsg(c->sock, &mh, MSG_NOSIGNAL | MSG_DONTWAIT) == (ssize_t)sizeof m;
}
static bool sendErr(Client* c, int st, uint64_t seq, const char* text) { fsr4npu_msg m; msgInit(m, M_ERROR); m.status = st; m.seq = seq; snprintf(m.text, sizeof m.text, "%s", text); if (!c->quiet) logf("client %d error %d: %s", c->id, st, text); c->errors++; return sendMsg(c, m); }

static void noteQnnError(const char* op, Qnn_ErrorHandle_t e, double elapsedMs) {
  char eb[96];
  snprintf(eb, sizeof eb, "%s rc 0x%lx (%.2f ms)", op, (unsigned long)e, elapsedMs);
  diagSetLastErr(eb);
  const uint64_t code = QNN_GET_ERROR_CODE(e);
  const bool commLost = (code == QNN_COMMON_ERROR_SYSTEM_COMMUNICATION || code == QNN_COMMON_ERROR_SYSTEM_COMMUNICATION_FATAL);
  if (commLost || elapsedMs < 5.0) {
    const int ce = gConsecQnnErr.fetch_add(1, std::memory_order_relaxed) + 1;
    if (commLost || ce >= 3) {
      logf("FAIL cDSP SSR/session broken (%s, consec=%d, rc 0x%lx): ordered exit 75 for fresh DSP session", op, ce, (unsigned long)e);
      sdNotify("STATUS=FAIL cDSP SSR/session broken, restarting");
      diagFlushLog(true);
      diagWriteStatus(true);
      gExitCode = 75;
      gStop = 1;
    }
  }
}
static int registerTensors(Client* c, uint32_t flags) {
  std::unique_lock<std::mutex> ql(gQnnMu, std::defer_lock); if (isQnn) ql.lock();
  for (uint32_t k = 0; k < c->nt; k++) {
    int i = (int)c->t[k].fd_idx;
    if (!isQnn) { if (!c->map[i]) { c->map[i] = mmap(nullptr, c->fdSize[i], PROT_READ | PROT_WRITE, MAP_SHARED, c->fds[i], 0); if (c->map[i] == MAP_FAILED) { c->map[i] = nullptr; logf("client %d mmap fd %d failed: %s", c->id, c->fds[i], strerror(errno)); return E_FD; } } continue; }
    if ((flags & F_REGDMA) && !c->regDma[i]) { int r = rRegDma ? rRegDma(c->fds[i], (uint32_t)c->fdSize[i]) : -1; logf("client %d remote_register_dma_handle fd %d size %llu rc %d", c->id, c->fds[i], (unsigned long long)c->fdSize[i], r); c->regDma[i] = true; }
    Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT; QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof hd);
    c->qt[k] = c->g->T[k]; md.memShape = {c->g->T[k].v1.rank, c->g->T[k].v1.dimensions, nullptr}; md.dataType = c->g->T[k].v1.dataType;
    hd.type = QNN_HTP_MEM_SHARED_BUFFER; hd.size = c->fdSize[i]; hd.sharedBufferConfig.fd = c->fds[i]; hd.sharedBufferConfig.offset = c->t[k].off;
    md.memType = QNN_MEM_TYPE_CUSTOM; md.customInfo = &hd; Qnn_MemHandle_t mh = nullptr;
    double rt0 = now_ms();
    Qnn_ErrorHandle_t e = Q.memRegister(c->g->CTX, &md, 1, &mh);
    logf("client %d memRegister tensor %u SHARED_BUFFER fd %d size %llu offset %llu rc 0x%lx", c->id, k, c->fds[i], (unsigned long long)c->fdSize[i], (unsigned long long)c->t[k].off, (unsigned long)e);
    if (e != QNN_SUCCESS) { if (c->g->st == Graph::LOADED) noteQnnError("memRegister", e, now_ms() - rt0); return E_REGISTER; }
    c->mh[k] = mh; c->qt[k].v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE; c->qt[k].v1.memHandle = mh;
  }
  if (c->alt && isQnn) {   // input slot 1 = graph input tensor 0 at tAlt.off of the same buffer
    int i = (int)c->tAlt.fd_idx; Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT; QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof hd);
    c->qtAlt = c->g->T[0]; md.memShape = {c->g->T[0].v1.rank, c->g->T[0].v1.dimensions, nullptr}; md.dataType = c->g->T[0].v1.dataType;
    hd.type = QNN_HTP_MEM_SHARED_BUFFER; hd.size = c->fdSize[i]; hd.sharedBufferConfig.fd = c->fds[i]; hd.sharedBufferConfig.offset = c->tAlt.off;
    md.memType = QNN_MEM_TYPE_CUSTOM; md.customInfo = &hd; Qnn_MemHandle_t mh = nullptr; Qnn_ErrorHandle_t e = Q.memRegister(c->g->CTX, &md, 1, &mh);
    logf("client %d memRegister input slot 1 SHARED_BUFFER fd %d offset %llu rc 0x%lx", c->id, c->fds[i], (unsigned long long)c->tAlt.off, (unsigned long)e);
    if (e != QNN_SUCCESS) return E_REGISTER;
    c->mhAlt = mh; c->qtAlt.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE; c->qtAlt.v1.memHandle = mh;
  }
  if (c->alt2 && isQnn) {   // input slot 2 = graph input tensor 0 at tAlt2.off of the same buffer (F_PINGPONG3)
    int i = (int)c->tAlt2.fd_idx; Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT; QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof hd);
    c->qtAlt2 = c->g->T[0]; md.memShape = {c->g->T[0].v1.rank, c->g->T[0].v1.dimensions, nullptr}; md.dataType = c->g->T[0].v1.dataType;
    hd.type = QNN_HTP_MEM_SHARED_BUFFER; hd.size = c->fdSize[i]; hd.sharedBufferConfig.fd = c->fds[i]; hd.sharedBufferConfig.offset = c->tAlt2.off;
    md.memType = QNN_MEM_TYPE_CUSTOM; md.customInfo = &hd; Qnn_MemHandle_t mh = nullptr; Qnn_ErrorHandle_t e = Q.memRegister(c->g->CTX, &md, 1, &mh);
    logf("client %d memRegister input slot 2 SHARED_BUFFER fd %d offset %llu rc 0x%lx", c->id, c->fds[i], (unsigned long long)c->tAlt2.off, (unsigned long)e);
    if (e != QNN_SUCCESS) return E_REGISTER;
    c->mhAlt2 = mh; c->qtAlt2.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE; c->qtAlt2.v1.memHandle = mh;
  }
  if (c->altOut && isQnn) for (uint32_t k = 1; k < c->nt; k++) {   // output slot 1 = the graph outputs at offOut1 (+ offsets relative to output 0)
    int i = (int)c->t[k].fd_idx; Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT; QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof hd);
    c->qtOut1[k] = c->g->T[k]; md.memShape = {c->g->T[k].v1.rank, c->g->T[k].v1.dimensions, nullptr}; md.dataType = c->g->T[k].v1.dataType;
    hd.type = QNN_HTP_MEM_SHARED_BUFFER; hd.size = c->fdSize[i]; hd.sharedBufferConfig.fd = c->fds[i]; hd.sharedBufferConfig.offset = c->offOut1 + (c->t[k].off - c->t[1].off);
    md.memType = QNN_MEM_TYPE_CUSTOM; md.customInfo = &hd; Qnn_MemHandle_t mh = nullptr; Qnn_ErrorHandle_t e = Q.memRegister(c->g->CTX, &md, 1, &mh);
    logf("client %d memRegister output %u slot 1 SHARED_BUFFER fd %d offset %llu rc 0x%lx", c->id, k, c->fds[i], (unsigned long long)hd.sharedBufferConfig.offset, (unsigned long)e);
    if (e != QNN_SUCCESS) return E_REGISTER;
    c->mhOut1[k] = mh; c->qtOut1[k].v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE; c->qtOut1[k].v1.memHandle = mh;
  }
  return S_OK;
}
// Validate + adopt fds/tensors. bufFds: buffer fds owned by now by this function (closed on failure).
static int adopt(Client* c, const fsr4npu_msg& m, int* fds, int nbuf, int kick, int done) {
  int st = S_OK; char why[96] = "";
  if (m.ntensors != c->g->nt) { st = E_SIZE; snprintf(why, sizeof why, "ntensors %u, graph has %u", m.ntensors, c->g->nt); }
  for (int i = 0; i < nbuf && st == S_OK; i++) {
    string l = fdLink(fds[i]); if (!gMemfd && l.find("dmabuf") == string::npos) { st = E_FD; snprintf(why, sizeof why, "fd %d is not a dma-buf (%s)", i, l.c_str()); break; }
    off_t sz = lseek(fds[i], 0, SEEK_END); if (sz <= 0) { st = E_FD; snprintf(why, sizeof why, "fd %d size unknown", i); break; } c->fdSize[i] = (uint64_t)sz; }
  for (uint32_t k = 0; k < m.ntensors && st == S_OK; k++) {
    const fsr4npu_tdesc& t = m.t[k];
    if ((int)t.fd_idx >= nbuf) { st = E_PROTO; snprintf(why, sizeof why, "tensor %u fd_idx %u >= %d fds", k, t.fd_idx, nbuf); break; }
    if (t.bytes && t.bytes != c->g->bytes[k]) { st = E_SIZE; snprintf(why, sizeof why, "tensor %u bytes %llu != graph %llu", k, (unsigned long long)t.bytes, (unsigned long long)c->g->bytes[k]); break; }
    if (t.off % FSR4NPU_ALIGN) { st = E_SIZE; snprintf(why, sizeof why, "tensor %u offset %llu not %u-aligned", k, (unsigned long long)t.off, FSR4NPU_ALIGN); break; }
    if (t.off + c->g->bytes[k] > c->fdSize[t.fd_idx]) { st = E_SIZE; snprintf(why, sizeof why, "tensor %u off %llu + %llu > buffer %llu", k, (unsigned long long)t.off, (unsigned long long)c->g->bytes[k], (unsigned long long)c->fdSize[t.fd_idx]); break; }
    for (uint32_t j = 0; j < k; j++) if (m.t[j].fd_idx == t.fd_idx && t.off < m.t[j].off + c->g->bytes[j] && m.t[j].off < t.off + c->g->bytes[k]) { st = E_SIZE; snprintf(why, sizeof why, "tensors %u and %u overlap", j, k); }
  }
  if (st == S_OK && kick >= 0 && (fdLink(kick).find("eventfd") == string::npos || fdLink(done).find("eventfd") == string::npos)) { st = E_FD; snprintf(why, sizeof why, "kick/done are not eventfds"); }
  if (st != S_OK) { for (int i = 0; i < nbuf; i++) close(fds[i]); if (kick >= 0) close(kick); if (done >= 0) close(done); sendErr(c, st, 0, why); return st; }
  unreg(c);   // re-setup replaces the previous registration
  c->nfd = nbuf; for (int i = 0; i < nbuf; i++) { c->fds[i] = fds[i]; c->map[i] = nullptr; c->regDma[i] = false; }
  c->nt = m.ntensors; for (uint32_t k = 0; k < c->nt; k++) { c->t[k] = m.t[k]; c->t[k].bytes = c->g->bytes[k]; c->mh[k] = nullptr; }
  c->kick = kick; c->done = done;
  return S_OK;
}

static int dtHash = -1, dtRerun = 0, dtSync = 0;
static int gDelayUs = -1;
static uint64_t xh(const void* p, size_t n) { const uint64_t* q = (const uint64_t*)p; uint64_t h = 0x9E3779B97F4A7C15ull; for (size_t i = 0; i < n / 8; i++) { h ^= q[i]; h *= 0x100000001B3ull; h ^= h >> 29; } return h; }
static void dsync(int fd, uint64_t f) { dma_buf_sync s{f}; if (ioctl(fd, DMA_BUF_IOCTL_SYNC, &s) < 0) logf("dma-buf sync 0x%llx failed: %s", (unsigned long long)f, strerror(errno)); }
static void dtHashOut(Client* c, uint64_t* h) { const uint8_t* b = (const uint8_t*)c->map[0]; int fd = c->fds[0]; dsync(fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
  for (uint32_t k = 0; k < c->nt; k++) h[k] = xh(b + c->t[k].off, c->g->bytes[k]); dsync(fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ); }
// CPU-cache invalidation of the HTP input. The cDSP compute context banks are dma-coherent (device tree 'dma-coherent'), the GPU
// (Adreno) is not: the GPU writes the input to memory, the HTP's coherent read snoops the CPU caches, and a line the CPU
// holds from before the GPU's write (speculative fill through the kernel linear map; the pages are cacheable system-heap
// pages) wins over memory. dc civac by VA on our read-only mapping acts on the physical line, so every such copy is gone
// before QnnGraph_execute; lines filled after it come from memory (the GPU has finished writing). The CPU never writes the
// buffer after cleanFd, so civac never writes back data.
static int gStInv = -1, gStDiag = 0, gCivacThreads = -1; static vector<uint8_t> gStA;
static void civacRange(const uint8_t* p, uint64_t n) {
  civac4x((uintptr_t)p, (uintptr_t)p + n);
  dsb_sy();
}
// Lock-free 2-ended 16 KB work-stealing CivacPool with SYS_futex wakeup & 150 us bounded steal:
// - Pins daemon main thread to pick[0] (CPU 4 on RP6) and helpers[0] to pick[1] (CPU 5) -> zero self-collision.
// - Threshold >= 4 MiB so 540p/648p/720p SR & all FG graphs run single-threaded 4x-unrolled on Nice=-10 CPU 4.
// - Main drains from front, helper drains from back in 16 KB chunks (4 KB abort checks); if helper is preempted
//   >150 us, main idempotently steals [workFront, hDone) in ~1 us and proceeds (inval max: 5.75 ms -> <0.35 ms).
struct CivacPool {
  static constexpr uintptr_t kChunk = 16384;
  static constexpr uintptr_t kAbortStep = 4096;
  static constexpr double kStealMs = 0.080;
  std::thread helper;
  int numHelpers = 0;
  bool started = false;
  std::atomic<bool> quitFlag{false};
  std::atomic<uint32_t> wakeSeq{0};
  // gate layout: bit 0 = OPEN, bits 1..7 = INFLIGHT helper count, bits 8..63 = monotonic epoch
  std::atomic<uint64_t> gate{0};
  alignas(64) std::atomic<uintptr_t> workFront{0};
  alignas(64) std::atomic<uintptr_t> hClaim{0};
  alignas(64) std::atomic<uintptr_t> hDone{0};

  static void futexWait(std::atomic<uint32_t>& word, uint32_t expected) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(&word), FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
  }
  static void futexWake(std::atomic<uint32_t>& word, int count) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(&word), FUTEX_WAKE_PRIVATE, count, nullptr, nullptr, 0);
  }

  static void pinCurrentThread(const cpu_set_t& cpus) {
#ifdef __ANDROID__
    (void)sched_setaffinity(0, sizeof cpus, &cpus);
#else
    (void)pthread_setaffinity_np(pthread_self(), sizeof cpus, &cpus);
#endif
  }

  void start(int wantThreads) {
    if (started) return;
    started = true;
    if (wantThreads < 2) return;
    // Discover available CPUs (respecting systemd CPUAffinity / cgroups) and avoid IRQ core 3 when possible.
    cpu_set_t avail; CPU_ZERO(&avail);
    vector<int> cpus, nonIrq;
    if (sched_getaffinity(0, sizeof avail, &avail) == 0) {
      for (int c = 0; c < CPU_SETSIZE; c++) {
        if (CPU_ISSET(c, &avail)) {
          cpus.push_back(c);
          if (c != 3) nonIrq.push_back(c);
        }
      }
    }
    const vector<int>& pick = nonIrq.size() >= 2 ? nonIrq : cpus;
    if (pick.size() < 2) {
      // Single-core or 1-CPU cgroup: stay single-threaded to avoid self-preemption.
      numHelpers = 0;
      return;
    }
    const int mainCpu = pick[0];
    const int helperCpu = pick[1];
    {
      cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(mainCpu, &cs);
      pinCurrentThread(cs);
    }
    numHelpers = 1;
    helper = std::thread([this, helperCpu]() {
      {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(helperCpu, &cs);
        pinCurrentThread(cs);
      }
      uint64_t lastEp = 0;
      for (;;) {
        if (quitFlag.load(std::memory_order_acquire)) return;
        uint64_t g = gate.load(std::memory_order_acquire);
        uint64_t ep = g >> 8;
        if (ep == lastEp || !(g & 1ull)) {
          const uint32_t seq = wakeSeq.load(std::memory_order_seq_cst);
          if (quitFlag.load(std::memory_order_seq_cst)) return;
          g = gate.load(std::memory_order_seq_cst);
          if ((g & 1ull) && (g >> 8) != lastEp) continue;
          futexWait(wakeSeq, seq);
          continue;
        }
        if (!gate.compare_exchange_weak(g, g + 2ull, std::memory_order_acq_rel, std::memory_order_acquire))
          continue;
        lastEp = ep;
        for (;;) {
          if (!(gate.load(std::memory_order_acquire) & 1ull)) break;
          const uintptr_t curEnd = hClaim.load(std::memory_order_relaxed);
          const uintptr_t front = workFront.load(std::memory_order_acquire);
          if (curEnd <= front) break;
          uintptr_t a = (curEnd - front > kChunk) ? ((curEnd - kChunk) & ~63ul) : front;
          if (a < front) a = front;
          hClaim.store(a, std::memory_order_release);
          bool aborted = false;
          for (uintptr_t x = a; x < curEnd; x += kAbortStep) {
            if (!(gate.load(std::memory_order_acquire) & 1ull)) { aborted = true; break; }
            const uintptr_t subE = (curEnd - x > kAbortStep) ? (x + kAbortStep) : curEnd;
            civac4x(x, subE);
          }
          if (aborted) break;
          dsb_sy();
          hDone.store(a, std::memory_order_release);
        }
        gate.fetch_sub(2ull, std::memory_order_release);
      }
    });
  }

  void quiesce() {
    if (!started || numHelpers == 0) return;
    gate.fetch_and(~1ull, std::memory_order_acq_rel);
    while ((gate.load(std::memory_order_acquire) & 0xFEull) != 0) sched_yield();
  }

  ~CivacPool() { stop(); }

  void stop() {
    started = false;
    if (!helper.joinable()) return;
    quitFlag.store(true, std::memory_order_seq_cst);
    gate.fetch_and(~1ull, std::memory_order_seq_cst);
    wakeSeq.fetch_add(1u, std::memory_order_seq_cst);
    futexWake(wakeSeq, INT_MAX);
    helper.join();
    numHelpers = 0;
    quitFlag.store(false, std::memory_order_relaxed);
    gate.store(0, std::memory_order_relaxed);
  }

  void run(const uint8_t* p, uint64_t n, int wantThreads) {
    start(wantThreads);
    if (numHelpers == 0 || (gate.load(std::memory_order_acquire) & 0xFEull) != 0) {
      // Restricted 1-CPU affinity or previous stolen helper still winding down: safe single-threaded fallback.
      civacRange(p, n);
      return;
    }
    const uintptr_t base = (uintptr_t)p & ~63ul;
    const uintptr_t end = (uintptr_t)p + n;
    workFront.store(base, std::memory_order_relaxed);
    hClaim.store(end, std::memory_order_relaxed);
    hDone.store(end, std::memory_order_relaxed);
    const uint64_t nextEp = (gate.load(std::memory_order_relaxed) >> 8) + 1;
    gate.store((nextEp << 8) | 1ull, std::memory_order_seq_cst);
    wakeSeq.fetch_add(1u, std::memory_order_seq_cst);
    futexWake(wakeSeq, 1);
    for (;;) {
      const uintptr_t lim = hClaim.load(std::memory_order_acquire);
      const uintptr_t a = workFront.load(std::memory_order_relaxed);
      if (a >= lim) break;
      const uintptr_t e = (lim - a > kChunk) ? (a + kChunk) : lim;
      workFront.store(e, std::memory_order_release);
      civac4x(a, e);
    }
    gate.fetch_and(~1ull, std::memory_order_acq_rel);   // close gate: helper aborts at next 4 KB boundary
    double waitT0 = 0.0;
    for (int spin = 0; (gate.load(std::memory_order_acquire) & 0xFEull) != 0; spin++) {
      cpu_yield();
      if ((spin & 63) == 63) {
        if (waitT0 == 0.0) waitT0 = now_ms();
        else if ((now_ms() - waitT0) >= kStealMs) break;   // 80 us pure cpu_yield bounded steal (no sched_yield!)
      }
    }
    // Idempotently finish any range not yet marked completed+dsb by helper (covers 4 KB abort & 150 us steal).
    const uintptr_t remA = workFront.load(std::memory_order_relaxed);
    const uintptr_t remE = hDone.load(std::memory_order_acquire);
    if (remA < remE) civac4x(remA, remE);
    dsb_sy();
  }
};
static CivacPool gCivacPool;
static void civacQuiesce() { gCivacPool.quiesce(); }
static void civac(const uint8_t* p, uint64_t n) {
  if (gCivacThreads < 0) {
    const char* e = getenv("FSR4NPUD_CIVAC_THREADS");
    gCivacThreads = e ? max(1, min(4, atoi(e))) : 2;
  }
  if (gCivacThreads >= 2 && n >= 4194304ull) gCivacPool.run(p, n, gCivacThreads);
  else civacRange(p, n);
}
static long gPhaseBad = 0;
static int execute(Client* c, double* exMs, int inSlot = 0, int outSlot = 0, int phase = 0, bool noCivac = false) {
  const Qnn_Tensor_t* qin = &c->qt[0];
  uint64_t inOff = c->t[0].off;
  if (inSlot == 2 && c->alt2) { qin = &c->qtAlt2; inOff = c->tAlt2.off; }
  else if (inSlot == 1 && c->alt) { qin = &c->qtAlt; inOff = c->tAlt.off; }
  const bool o1 = (outSlot != 0) && c->altOut; Qnn_Tensor_t* qout = o1 ? &c->qtOut1[1] : &c->qt[1];   // ping-pong output
  if (dtHash < 0) { dtHash = getenv("FSR4NPUD_HASH_OUTPUT") ? atoi(getenv("FSR4NPUD_HASH_OUTPUT")) : 0; dtRerun = getenv("FSR4NPUD_RERUN") ? atoi(getenv("FSR4NPUD_RERUN")) : 0;
    dtSync = getenv("FSR4NPUD_DMABUF_SYNC") ? atoi(getenv("FSR4NPUD_DMABUF_SYNC")) : 0; logf("debug options: output hash %d, rerun %d, dma-buf sync %d", dtHash, dtRerun, dtSync); }
  if (isQnn && dtHash && !c->map[0] && c->nfd == 1) { void* m = mmap(nullptr, c->fdSize[0], PROT_READ, MAP_SHARED, c->fds[0], 0); c->map[0] = m == MAP_FAILED ? nullptr : m; if (!c->map[0]) logf("mmap of the shared buffer failed: %s", strerror(errno)); }
  uint64_t hA[FSR4NPU_MAXT] = {}, hB[FSR4NPU_MAXT] = {}, hC[FSR4NPU_MAXT] = {}; bool dh = isQnn && dtHash && c->map[0];
  if (isQnn && (dtSync & 1)) for (int i = 0; i < c->nfd; i++) { dsync(c->fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW); dsync(c->fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW); }
  if (gDelayUs < 0) { const char* value = getenv("FSR4NPUD_DELAY_US"); gDelayUs = value ? max(0, atoi(value)) : 0; }
  if (isQnn && gDelayUs > 0) usleep(gDelayUs);
  if (dh) dtHashOut(c, hA);
  if (gStInv < 0) { gStInv = getenv("FSR4NPUD_INPUT_INVALIDATE") ? atoi(getenv("FSR4NPUD_INPUT_INVALIDATE")) : 1; gStDiag = getenv("FSR4NPUD_INPUT_DIAG") ? atoi(getenv("FSR4NPUD_INPUT_DIAG")) : 0; logf("input cache invalidation %d, diagnostics %d", gStInv, gStDiag); }
  const uint8_t* inP = (isQnn && c->stMap) ? (const uint8_t*)c->stMap + inOff : nullptr;
  if (inP && gStDiag) { gStA.resize(c->g->bytes[0]); memcpy(gStA.data(), inP, c->g->bytes[0]); }   // diagnostics: the coherent view = what the HTP reads (INV=0)
  if (inP && gStInv && !noCivac) { double i0 = now_ms(); civac(inP, c->g->bytes[0]); pushCap(c->vInv, now_ms() - i0); }
  std::unique_lock<std::mutex> ql(gQnnMu, std::defer_lock); if (isQnn) ql.lock();   // before the clock: the timeouts count the execute, not a load beside it
  double t0 = now_ms(); int st = S_OK;
  uint64_t myId = ++gExecId;
  gExecSock.store(c->sock, std::memory_order_relaxed);
  gExecDone.store(c->done, std::memory_order_relaxed);
  gExecStart.store(t0, std::memory_order_release);
  if (isQnn) { Qnn_GraphHandle_t GH = c->g->G; Qnn_Tensor_t pin, pout;
    if (c->g->ng > 1) {   // ANF family: the graph and the tensor ids of this frame's jitter phase
      if (phase < 0 || phase >= c->g->ng) { if (gPhaseBad++ % 100 == 0) logf("client %d phase %d >= %d graphs: phase 0 (%ld so far)", c->id, phase, c->g->ng, gPhaseBad); phase = 0; }
      GH = c->g->GP[phase]; pin = *qin; pin.v1.id = c->g->TP[phase][0].v1.id; pin.v1.name = c->g->TP[phase][0].v1.name; pout = *qout; pout.v1.id = c->g->TP[phase][1].v1.id; pout.v1.name = c->g->TP[phase][1].v1.name; qin = &pin; qout = &pout; }
    Qnn_ErrorHandle_t e = Q.graphExecute(GH, qin, 1, qout, c->nt - 1, nullptr, nullptr);
    if (e != QNN_SUCCESS) {
      const double errEl = now_ms() - t0;
      logf("client %d graphExecute rc 0x%lx (%.2f ms)", c->id, (unsigned long)e, errEl);
      st = E_EXEC;
      noteQnnError("graphExecute", e, errEl);
    } else {
      gConsecQnnErr.store(0, std::memory_order_relaxed);
    }
    if (dtSync & 2) for (int i = 0; i < c->nfd; i++) { dsync(c->fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW); dsync(c->fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW); }
    if (dh) { dtHashOut(c, hB);
      { uint64_t h1[FSR4NPU_MAXT], h5[FSR4NPU_MAXT]; usleep(1000); dtHashOut(c, h1); usleep(4000); dtHashOut(c, h5);
        bool l1 = h1[1] != hB[1] || h1[2] != hB[2], l5 = h5[1] != h1[1] || h5[2] != h1[2]; if (l1 || l5) logf("late output change: client %d frame %ld late1 %d late5 %d", c->id, c->frames, (int)l1, (int)l5); }
      if (dtRerun) { Q.graphExecute(c->g->G, qin, 1, &c->qt[1], c->nt - 1, nullptr, nullptr); dtHashOut(c, hC); }
      logf("output hash: client %d frame %ld in %016llx in_after %016llx o0 %016llx o1 %016llx%s r_o0 %016llx r_o1 %016llx ex %.3f", c->id, c->frames, (unsigned long long)hA[0], (unsigned long long)hB[0],
           (unsigned long long)hB[1], (unsigned long long)hB[2], dtRerun ? ((hC[1] != hB[1] || hC[2] != hB[2]) ? " RERUN_DIFF" : " rerun_same") : "", (unsigned long long)hC[1], (unsigned long long)hC[2], now_ms() - t0); } }
  else {
    for (int i = 0; i < c->nfd; i++) { dma_buf_sync s{DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW}; ioctl(c->fds[i], DMA_BUF_IOCTL_SYNC, &s); }
    const uint8_t* in = (const uint8_t*)c->map[c->t[0].fd_idx] + inOff;
    for (uint32_t k = 1; k < c->nt; k++) memcpy((uint8_t*)c->map[c->t[k].fd_idx] + (o1 ? c->offOut1 + (c->t[k].off - c->t[1].off) : c->t[k].off), in, min(c->g->bytes[0], c->g->bytes[k]));
    for (int i = 0; i < c->nfd; i++) { dma_buf_sync s{DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW}; ioctl(c->fds[i], DMA_BUF_IOCTL_SYNC, &s); }
    { const int dl = c->g->stubDelayUs >= 0 ? c->g->stubDelayUs : optStubDelayUs; if (dl > 0) { double e = now_ms() + dl / 1000.0 * stubCornerPct() / 100.0; while (now_ms() < e) {} } }   // R4: stub time by corner
  }
  gExecSock.store(-1, std::memory_order_relaxed);
  gExecDone.store(-1, std::memory_order_relaxed);
  gExecStart.store(0.0, std::memory_order_release);
  *exMs = now_ms() - t0; if (ql.owns_lock()) ql.unlock();
  if (inP && gStDiag) {   // diagnostics: memory (after civac) vs the view before execute, per 64-byte line
    civac(inP, c->g->bytes[0]); long nl = 0; uint64_t first[4] = {}; const uint8_t* A = gStA.data();
    for (uint64_t o = 0; o < c->g->bytes[0]; o += 64) if (memcmp(A + o, inP + o, std::min<uint64_t>(64, c->g->bytes[0] - o))) { if (nl < 4) first[nl] = o; nl++; }
    const uint64_t hv = xh(A, c->g->bytes[0]), hf = xh(inP, c->g->bytes[0]); civac(inP, c->g->bytes[0]);
    const uint64_t oOff = o1 ? c->offOut1 : c->t[1].off; const uint8_t* oP = (const uint8_t*)c->stMap + oOff; const uint64_t ho = xh(oP, c->g->bytes[1]); civac(oP, c->g->bytes[1]);
    logf("input view: client %d frame %ld in %d out %d in_view %016llx in_mem %016llx out %016llx%s", c->id, c->frames, inSlot, outSlot, (unsigned long long)hv, (unsigned long long)hf, (unsigned long long)ho, nl ? " STALE" : "");
    if (nl) { c->stale++; logf("stale input: client %d frame %ld in %d out %d: %ld input lines of 64 B differ (view vs memory), first at +%llu +%llu +%llu +%llu (pixel %llu)", c->id, c->frames, inSlot, outSlot, nl,
      (unsigned long long)first[0], (unsigned long long)first[1], (unsigned long long)first[2], (unsigned long long)first[3], (unsigned long long)(first[0] / 16)); } }
  if (gExecTimedOutId == myId) { c->timedOut = true; st = E_TIMEOUT; double tn = now_ms(); gSoftT[gSoftN++ % 3] = tn; gSoftTotal++;
    diagSetLastErr("soft timeout >" + to_string(optExecTimeoutMs) + "ms");
    logf("client %d execute returned after %.0f ms (> %d ms soft timeout): dropping this client, session kept", c->id, *exMs, optExecTimeoutMs);
    if (tn - gSoftT[0] < 120000 && tn - gSoftT[1] < 120000 && tn - gSoftT[2] < 120000) { logf("FAIL 3 slow executes within 120 s: ordered exit 75 for a fresh DSP session"); diagFlushLog(true); diagWriteStatus(true); gExitCode = 75; gStop = 1; } }
  return st;
}

static void updateClientTelemetry(Client* c, double tRecv, double tDone, double exMs, GovCtx& outCtx) {
  if (c->lastArrivalMs > 0.0) {
    double dt = tRecv - c->lastArrivalMs;
    if (dt >= 0.5 && dt <= 120.0) {
      c->dtEmaMs = c->dtEmaMs > 0.0 ? c->dtEmaMs * 0.85 + dt * 0.15 : dt;
      c->activeStreak++;
      if (dt >= 4.0 && dt <= 100.0) {
        c->dtRing[c->dtRingI] = dt;
        c->dtRingI = (c->dtRingI + 1) & 31;
        if (c->dtRingN < 32) c->dtRingN++;
        if (c->dtRingN >= 24) {
          double tmp[32];
          memcpy(tmp, c->dtRing, sizeof(double) * (size_t)c->dtRingN);
          sort(tmp, tmp + c->dtRingN);
          const int n = c->dtRingN;
          c->dtP10 = tmp[n * 10 / 100];
          c->dtP50 = tmp[n / 2];
          c->dtP90 = tmp[min(n - 1, n * 90 / 100)];
          const double spread = c->dtP90 - c->dtP10;
          // Schmitt trigger + 3.0 s continuous dwell prevents loading-fade / menu bounces.
          if (spread > 2.2 || c->dtP50 < 15.4) {
            c->isCapped = false; c->capSinceMs = 0.0;
          } else if (spread <= 1.5 && c->dtP50 >= 15.8) {
            if (c->capSinceMs == 0.0) c->capSinceMs = tDone;
            if (tDone - c->capSinceMs >= 3000.0) c->isCapped = true;
          }
          if (!c->isCapped || c->dtP50 < 20.5) {
            c->isLowFpsCap = false; c->lowCapSinceMs = 0.0;
          } else if (c->dtP50 >= 22.0) {
            if (c->lowCapSinceMs == 0.0) c->lowCapSinceMs = tDone;
            if (tDone - c->lowCapSinceMs >= 3000.0) c->isLowFpsCap = true;
          }
        }
      }
    } else if (dt > 2000.0) {
      c->dtEmaMs = 0.0; c->activeStreak = 0;
      c->dtRingN = c->dtRingI = 0; c->dtP10 = c->dtP50 = c->dtP90 = 0.0;
      c->isCapped = c->isLowFpsCap = false; c->capSinceMs = c->lowCapSinceMs = 0.0;
    }
  }
  c->exEmaMs = c->exEmaMs > 0.0 ? c->exEmaMs * 0.85 + exMs * 0.15 : exMs;
  c->lastArrivalMs = tRecv;
  c->lastDoneMs = tDone;
  // Exact 250 ms sliding-window cDSP occupancy tracker (counts sub-4ms 3x/4x RIFE passes without under-counting)
  gOccWin.push_back({tDone, exMs});
  gOccSumMs += exMs;
  while (!gOccWin.empty() && (tDone - gOccWin.front().tDone) > 250.0) {
    gOccSumMs -= gOccWin.front().exMs;
    gOccWin.pop_front();
  }
  if (gOccWin.empty()) {
    gOccSumMs = 0.0;
  } else if ((++gOccRecomputeCnt & 1023u) == 0u || gOccSumMs < 0.0) {
    double s = 0.0;
    for (const OccSample& os : gOccWin) s += os.exMs;
    gOccSumMs = s;
  }
  const double duty = min(1.0, gOccSumMs / 250.0);
  int nAct = 0; double crit = 0.0;
  bool anySr = false, anySrUncap = false, allSrLow = true;
  for (Client* cl : clients) {
    if (!cl->ready || cl->lastDoneMs <= 0.0) continue;
    const double ageMs = tDone - cl->lastDoneMs;
    const bool clIsSr = cl->g && !isFgName(cl->g->name);
    if (ageMs <= 250.0) {
      nAct++;
      crit += cl->exEmaMs;
    }
    /* Keep active SR cadence floor sticky for 6.0s across loading/benchmark pauses so multi-client & FG eco never bounce */
    if (clIsSr && ageMs <= 6000.0) {
      anySr = true;
      if (!cl->isCapped) anySrUncap = true;
      if (!cl->isLowFpsCap) allSrLow = false;
    }
  }
  if (!anySr) allSrLow = false;
  gLastActiveClients = nAct;
  outCtx.clientId = c->id;
  outCtx.activeClients = nAct;
  outCtx.isFg = c->g && isFgName(c->g->name);
  outCtx.isCapped = c->isCapped;
  outCtx.isLowFpsCap = c->isLowFpsCap;
  outCtx.anySrActive = anySr;
  outCtx.anySrUncapped = anySrUncap;
  outCtx.allSrLowFpsCap = allSrLow;
  outCtx.tKick = tRecv;
  outCtx.tDone = tDone;
  outCtx.exMs = exMs;
  outCtx.totalDuty = duty;
  outCtx.critMs = crit;
  outCtx.dtEma = c->dtEmaMs;
}

static void onRun(Client* c, const fsr4npu_msg& m, int* fds, int nfd, double tRecv) {
  fsr4npu_msg r; msgInit(r, M_DONE); r.seq = m.seq; double fenceMs = 0;
  if (!c->ready) { for (int i = 0; i < nfd; i++) close(fds[i]); sendErr(c, E_STATE, m.seq, "RUN before SETUP/ALLOC"); return; }
  if (!c->registered && c->g->ng > 1) { for (int i = 0; i < nfd; i++) close(fds[i]); sendErr(c, E_BUSY, m.seq, "family still loading"); return; }
  if ((m.flags & F_SYNCFD) && nfd >= 1) {
    double f0 = now_ms(), dl = f0 + 1000.0; pollfd p{fds[0], POLLIN, 0}; int pr = 0;
    for (;;) {
      int rem = (int)max(0.0, dl - now_ms());
      pr = poll(&p, 1, rem);
      if (pr >= 0 || errno != EINTR) break;
      if (now_ms() >= dl) { pr = 0; break; }
    }
    fenceMs = now_ms() - f0;
    for (int i = 0; i < nfd; i++) close(fds[i]);
    if (pr != 1) { sendErr(c, E_FENCE, m.seq, pr == 0 ? "sync_file not signalled within 1000 ms" : "sync_file poll error"); return; }
  } else for (int i = 0; i < nfd; i++) close(fds[i]);
  gExecSeq = m.seq; double ex = 0;
  if (isQnn && !gVoted) powerVote(true, "job resumed");
  const int inSlot = (m.flags & (F_PINGPONG | F_PINGPONG3)) ? int((m.v[0] & 1ull) | (((m.v[0] >> 3) & 1ull) << 1)) : 0;
  const int outSlot = (m.flags & (F_PINGPONG | F_PINGPONG_OUT)) ? int((m.v[0] >> 1) & 1ull) : 0;
  const bool noCivac = (m.flags & F_NOCIVAC) != 0 || ((m.flags & F_PINGPONG) && ((m.v[0] >> 2) & 1ull) != 0);
  const int phase = (m.flags & F_PHASE) ? int(m.v[1] & 0xffull) : 0;
  int st = execute(c, &ex, inSlot, outSlot, phase, noCivac); if (c->timedOut) { dropClient(c, "execute exceeded the soft timeout (client was told E_TIMEOUT)"); return; }
  r.status = st; r.v[0] = (uint64_t)(ex * 1e6); r.v[1] = (uint64_t)(fenceMs * 1e6);
  if (!isQnn && st == S_OK && (m.flags & F_VERIFY)) { r.v[2] = fnv64((const uint8_t*)c->map[c->t[0].fd_idx] + c->t[0].off, c->g->bytes[0]); r.v[3] = fnv64((const uint8_t*)c->map[c->t[1].fd_idx] + c->t[1].off, c->g->bytes[1]); }
  // Signal client FIRST before stats/governor so game never waits on logging or power votes!
  if (!sendMsg(c, r)) logf("client %d DONE send failed (client gone?)", c->id);
  const double tDone = now_ms(), svc = tDone - tRecv;
  gLastJobDoneMs = tDone;
  if (st) { c->errors++; gTotalErrors++; } else { c->frames++; gTotalJobs++; pushCap(c->vExec, ex); pushCap(c->vFence, fenceMs); }
  pushCap(c->vSvc, svc); if (!st) winAdd(ex, svc);
  if (!st && !(m.flags & F_VERIFY)) {
    GovCtx gctx;
    updateClientTelemetry(c, tRecv, tDone, ex, gctx);
    if (c->activeStreak >= 10) govJob(gctx);
    else govNotChain();
  } else {
    govNotChain();
  }
  diagFlushLog(false);
  diagWriteStatus(false);
}

static void handleMsg(Client* c) {
  double tRecv = now_ms(); fsr4npu_msg m; iovec io{&m, sizeof m}; char cm[CMSG_SPACE(sizeof(int) * FSR4NPU_MAXFD)];
  msghdr mh{}; mh.msg_iov = &io; mh.msg_iovlen = 1; mh.msg_control = cm; mh.msg_controllen = sizeof cm;
  ssize_t n = recvmsg(c->sock, &mh, MSG_CMSG_CLOEXEC | MSG_DONTWAIT);
  int fds[FSR4NPU_MAXFD]; int nfd = 0;
  for (cmsghdr* h = CMSG_FIRSTHDR(&mh); h; h = CMSG_NXTHDR(&mh, h)) if (h->cmsg_level == SOL_SOCKET && h->cmsg_type == SCM_RIGHTS) {
    int k = (int)((h->cmsg_len - CMSG_LEN(0)) / sizeof(int)); for (int i = 0; i < k; i++) { int fd; memcpy(&fd, CMSG_DATA(h) + i * sizeof(int), sizeof fd); if (nfd < FSR4NPU_MAXFD) fds[nfd++] = fd; else close(fd); } }
  if (n == 0 || (n < 0 && errno != EAGAIN)) { for (int i = 0; i < nfd; i++) close(fds[i]); dropClient(c, n == 0 ? "hung up" : strerror(errno)); return; }
  if (n < 0) return;
  if (n != (ssize_t)sizeof m || m.magic != FSR4NPU_MAGIC || m.version != FSR4NPU_VERSION || (mh.msg_flags & (MSG_TRUNC | MSG_CTRUNC))) {
    for (int i = 0; i < nfd; i++) close(fds[i]); sendErr(c, E_PROTO, 0, "bad packet (size/magic/version/truncated)"); dropClient(c, "protocol error"); return; }
  if (c->g->st == Graph::FAILED && (m.type == M_HELLO || m.type == M_SETUP || m.type == M_ALLOC)) {   // a bad graph answers at once: its client goes on without the NPU, the other sockets are not touched
    for (int i = 0; i < nfd; i++) close(fds[i]); sendErr(c, E_SYS, m.seq, "graph file missing or bad"); dropClient(c, "graph not available"); clientsDone--; return; }
  switch (m.type) {
  case M_HELLO: { fsr4npu_msg r; msgInit(r, M_INFO); r.ntensors = c->g->nt; r.v[0] = isQnn ? B_QNN : B_STUB; for (uint32_t k = 0; k < c->g->nt; k++) r.t[k].bytes = c->g->bytes[k];
    snprintf(r.text, sizeof r.text, "%s", c->g->name.c_str()); for (int i = 0; i < nfd; i++) close(fds[i]); sendMsg(c, r); break; }
  case M_SETUP: {
    int kick = -1, done = -1, nbuf = nfd;
    if (m.flags & F_EFD) { if (nfd < 3) { for (int i = 0; i < nfd; i++) close(fds[i]); sendErr(c, E_PROTO, 0, "F_EFD needs buffer fds + 2 eventfds"); break; } kick = fds[nfd - 2]; done = fds[nfd - 1]; nbuf = nfd - 2; }
    if (nbuf < 1) { for (int i = 0; i < nfd; i++) close(fds[i]); sendErr(c, E_PROTO, 0, "SETUP without buffer fds"); break; }
    if (adopt(c, m, fds, nbuf, kick, done) != S_OK) break;
    c->setupFlags = m.flags; const bool now = c->g->st == Graph::LOADED;   // not loaded yet: registered when the load ends
    int st = now ? registerTensors(c, m.flags) : S_OK; if (st) { unreg(c); sendErr(c, st, 0, "register failed"); break; }
    c->registered = now; c->ready = true; fsr4npu_msg r; msgInit(r, M_SETUP_OK); r.ntensors = c->nt; for (uint32_t k = 0; k < c->nt; k++) r.t[k] = c->t[k]; sendMsg(c, r);
    logf("client %d SETUP ok: %d buffer fd(s), %u tensors, eventfd %s", c->id, nbuf, c->nt, kick >= 0 ? "yes" : "no"); break; }
  case M_ALLOC: {
    int kick = -1, done = -1; if (m.flags & F_EFD) { if (nfd != 2) { for (int i = 0; i < nfd; i++) close(fds[i]); sendErr(c, E_PROTO, 0, "ALLOC F_EFD needs 2 eventfds"); break; } kick = fds[0]; done = fds[1]; }
    else for (int i = 0; i < nfd; i++) close(fds[i]);
    uint64_t off[FSR4NPU_MAXT], tot = 0; for (uint32_t k = 0; k < c->g->nt; k++) { off[k] = tot; tot += (c->g->bytes[k] + 4095) & ~4095ull; }
    uint64_t offAlt = 0; if (m.flags & (F_PINGPONG | F_PINGPONG3)) { offAlt = tot; tot += (c->g->bytes[0] + 4095) & ~4095ull; }   // input slot 1 after the outputs
    uint64_t offOut1 = 0; if (m.flags & F_PINGPONG_OUT) { offOut1 = tot; for (uint32_t k = 1; k < c->g->nt; k++) tot += (c->g->bytes[k] + 4095) & ~4095ull; }   // output slot 1 after input slot 1
    uint64_t offAlt2 = 0; if (m.flags & F_PINGPONG3) { offAlt2 = tot; tot += (c->g->bytes[0] + 4095) & ~4095ull; }   // input slot 2 after output slot 1 (F_PINGPONG3)
    int bfd = -1; void* base = nullptr; VkDeviceMemory vm = 0;
#ifdef __ANDROID__
    AHardwareBuffer* ahb = nullptr;
    if (gAllocAhb) bfd = ahbAllocFd(tot, &ahb);
    else
#endif
    if (isQnn && !gAllocVk) { base = haveRpcmem() ? rAlloc(25, 1, (int)tot) : nullptr; bfd = base ? rToFd(base) : -1; if (base && bfd < 0) { rFree(base); base = nullptr; } }
    else if (gMemfd) { bfd = createMemfd(); if (bfd >= 0 && ftruncate(bfd, (off_t)tot) != 0) { close(bfd); bfd = -1; } }
    else bfd = vkAllocFd(tot, &vm);
    if (isQnn && bfd >= 0 && !(getenv("FSR4NPUD_NO_CLEAN") && atoi(getenv("FSR4NPUD_NO_CLEAN")))) { double c0 = now_ms(); cleanFd(bfd, tot); logf("client %d buffer zeroed + cleaned to PoC (%.2f ms)", c->id, now_ms() - c0); }
    if (bfd < 0) { if (kick >= 0) { close(kick); close(done); } const char* err = isQnn ? "rpcmem_alloc failed" : "vk export alloc failed";
#ifdef __ANDROID__
      if (gAllocAhb) err = "AHardwareBuffer export failed";
#endif
      sendErr(c, E_ALLOC, 0, err); break; }
    // qnn: register rpcmem's own fd (rpcmem_free closes it). stub: the exported fd is ours.
    int own = bfd;
    fsr4npu_msg am; msgInit(am, M_ALLOC); am.ntensors = c->g->nt; for (uint32_t k = 0; k < c->g->nt; k++) { am.t[k].fd_idx = 0; am.t[k].off = off[k]; am.t[k].bytes = c->g->bytes[k]; }
    int one[1] = {own};
    if (base) one[0] = fcntl(bfd, F_DUPFD_CLOEXEC, 3);   // adopt() closes on failure: hand it a dup to validate, swap in bfd after
    if (adopt(c, am, one, 1, kick, done) != S_OK) {
      if (base) rFree(base);
      if (vm) VA.freeMem(VA.dev, vm, nullptr);
#ifdef __ANDROID__
      if (ahb) AHardwareBuffer_release(ahb);
#endif
      break;
    }
#ifdef __ANDROID__
    c->ahb = ahb;
#endif
    if (base) { close(c->fds[0]); c->fds[0] = bfd; }
    if (offAlt) { c->alt = true; c->tAlt.fd_idx = 0; c->tAlt.off = offAlt; c->tAlt.bytes = c->g->bytes[0]; }
    if (offAlt2) { c->alt2 = true; c->tAlt2.fd_idx = 0; c->tAlt2.off = offAlt2; c->tAlt2.bytes = c->g->bytes[0]; }
    if (offOut1) { c->altOut = true; c->offOut1 = offOut1; }
    c->rpcBase = base; c->vkMem = vm;
    if (isQnn && !base && getenv("FSR4NPUD_REGISTER_ATTR")) { typedef int (*RegAttr)(int, uint32_t, uint32_t); RegAttr ra = (RegAttr)dlsym(RTLD_DEFAULT, "remote_register_dma_handle_attr");
      uint32_t at = (uint32_t)atoi(getenv("FSR4NPUD_REGISTER_ATTR")); int r = ra ? ra(c->fds[0], (uint32_t)tot, at) : -999; logf("remote_register_dma_handle_attr fd %d len %llu attr %u rc %d", c->fds[0], (unsigned long long)tot, at, r); }
    c->setupFlags = 0; const bool now = c->g->st == Graph::LOADED;   // not loaded yet: registered when the load ends; the client has its buffer now
    int st = now ? registerTensors(c, 0) : S_OK; if (st) { unreg(c); sendErr(c, st, 0, "register failed"); break; }
    c->registered = now;
    if (isQnn) {
      void* m = mmap(nullptr, tot, PROT_READ, MAP_SHARED | MAP_POPULATE, c->fds[0], 0);
      if (m == MAP_FAILED) m = mmap(nullptr, tot, PROT_READ, MAP_SHARED, c->fds[0], 0);
      if (m != MAP_FAILED) { c->stMap = m; c->stLen = tot; }
      else logf("client %d: mmap of the input view failed: %s (no input invalidation)", c->id, strerror(errno));
    }
    c->ready = true; fsr4npu_msg r; msgInit(r, M_SETUP_OK); r.ntensors = c->nt; r.total = tot; for (uint32_t k = 0; k < c->nt; k++) r.t[k] = c->t[k]; r.v[3] = c->alt2 ? c->tAlt2.off : 0; r.v[4] = c->alt ? c->tAlt.off : 0; r.v[5] = c->altOut ? c->offOut1 : 0;
    int sfd[1] = {c->fds[0]}; sendMsg(c, r, sfd, 1);
    logf("client %d ALLOC ok: %s buffer %llu bytes, %u tensors, pp=%s, eventfd %s%s", c->id, base ? "rpcmem" : stubAllocName(), (unsigned long long)tot, c->nt, c->alt2 ? "3" : c->alt ? (c->altOut ? "2" : "1") : "0", kick >= 0 ? "yes" : "no", now ? "" : ", context still loading"); break; }
  case M_RUN: onRun(c, m, fds, nfd, tRecv); break;
  case M_BYE: for (int i = 0; i < nfd; i++) close(fds[i]); dropClient(c, "bye"); break;
  default: for (int i = 0; i < nfd; i++) close(fds[i]); sendErr(c, E_PROTO, m.seq, "unknown message type"); break;
  }
}
static void onKick(Client* c) {
  uint64_t v; if (read(c->kick, &v, 8) != 8) return; double tRecv = now_ms();
  uint64_t out; double ex = 0;
  if (!c->ready) out = 2 + (uint64_t)(-E_STATE);
  else if (!c->registered) out = 2 + (uint64_t)(-E_BUSY);   // only reached by a family (ng > 1): not ready, the client runs its fallback
  else {
    if (isQnn && !gVoted) powerVote(true, "job resumed");
    const int inSlot = int(((v >> 32) & 1ull) | (((v >> 35) & 1ull) << 1));
    const int outSlot = int((v >> 33) & 1ull);
    const bool noCivac = (v & FSR4NPU_KICK_NOCIVAC) != 0;
    const int phase = int((v >> 40) & 0xffull);
    int st = execute(c, &ex, inSlot, outSlot, phase, noCivac);
    if (c->timedOut) { dropClient(c, "execute exceeded the soft timeout (client was told E_TIMEOUT)"); return; }
    out = st ? 2 + (uint64_t)(-st) : 1; if (st) { c->errors++; gTotalErrors++; } else { c->frames++; gTotalJobs++; } }
  // Wake client IMMEDIATELY before stats/window flush/governor!
  if (write(c->done, &out, 8) != 8) logf("client %d done eventfd write failed", c->id);
  const double tDone = now_ms(), svc = tDone - tRecv;
  gLastJobDoneMs = tDone;
  pushCap(c->vSvc, svc);
  if (c->ready && out == 1) {
    pushCap(c->vExec, ex);
    winAdd(ex, svc);
    GovCtx gctx;
    updateClientTelemetry(c, tRecv, tDone, ex, gctx);
    govJob(gctx);
  }
  diagFlushLog(false);
  diagWriteStatus(false);
}

// ---------------- loader thread: file reads and context create/free, never on the frame path. The main thread owns the graph states; a job and its result pass through a locked queue.
enum JobType { J_INFO, J_LOAD, J_UNLOAD };
struct Job { JobType type; Graph* g; };
struct Result { Qnn_GraphHandle_t gp[64] = {}; JobType type = J_INFO; Graph* g = nullptr; bool ok = false, ctxFail = false; double ms = 0; Parsed p; Qnn_ContextHandle_t ctx = nullptr; Qnn_GraphHandle_t gh = nullptr; };
static std::mutex gJobMu; static std::condition_variable gJobCv; static deque<Job> gJobs; static deque<Result*> gResults; static bool gJobQuit = false; static int gWakeFd = -1;
static std::atomic<double> gLoadStart{0};
#ifdef FSR4NPUD_AS_LIBRARY
static std::mutex gControlMu;
static bool gRunning = false;  // under gControlMu
static std::atomic<int> gListeningSockets{0};
static const char* gPendingPreset = nullptr;  // static string, under gControlMu

static void wakeDaemon() {  // caller holds gControlMu
  if (gWakeFd < 0) return;
  uint64_t one = 1;
  while (write(gWakeFd, &one, sizeof one) < 0 && errno == EINTR) {}
}

void fsr4npud_request_stop(void) {
  std::lock_guard<std::mutex> lock(gControlMu);
  if (!gRunning) return;
  gStop.store(true);
  gListeningSockets.store(0);
  wakeDaemon();
}

int fsr4npud_set_power_preset(const char* preset) {
  const char* value = nullptr;
  if (preset) for (const char* candidate : {"auto", "eco", "perf"}) {
    if (strcmp(preset, candidate) == 0) { value = candidate; break; }
  }
  if (!value) return -EINVAL;
  std::lock_guard<std::mutex> lock(gControlMu);
  if (!gRunning || gStop.load()) return -ESHUTDOWN;
  gPendingPreset = value;
  wakeDaemon();
  return 0;
}

int fsr4npud_listening_sockets(void) { return gListeningSockets.load(); }
int fsr4npud_is_listening(void) { return fsr4npud_listening_sockets() != 0; }

static void applyLibraryPreset() {  // main thread, never run QNN work on the API caller
  const char* preset;
  {
    std::lock_guard<std::mutex> lock(gControlMu);
    if (gStop.load()) return;
    preset = gPendingPreset;
    gPendingPreset = nullptr;
  }
  if (!preset) return;
  PowerSet ps;
  // A library preset overrides a starting DCVS vote.
  const string err = parsePower(string("preset=") + preset + " dcvs=0", gPS0, ps);
  if (!err.empty()) { logf("library power preset %s: %s", preset, err.c_str()); return; }
  if (!psEq(ps, gPS)) powerLiveApply(ps, false, "library preset");
}
#endif
static void post(JobType t, Graph* g) { std::lock_guard<std::mutex> l(gJobMu); gJobs.push_back({t, g}); gJobCv.notify_one(); }
static Qnn_ErrorHandle_t createCtxWithShareRes(const void* bin, size_t sz, Qnn_ContextHandle_t* outCtx, const char* tag) {
  if (gShareResSupport.load(std::memory_order_relaxed)) {
    QnnHtpContext_CustomConfig_t hc[2];
    memset(hc, 0, sizeof hc);
    hc[0].option = QNN_HTP_CONTEXT_CONFIG_OPTION_SHARE_RESOURCES;
    hc[0].shareResources = true;
    hc[1].option = QNN_HTP_CONTEXT_CONFIG_OPTION_SHARE_RESOURCES_OPTIMIZATION_TYPE;
    hc[1].shareResOptType = (gHtpArch >= 81) ? CONCURRENT_OPTIMIZATION : SEQUENTIAL_WITHOUT_VA_OPTIMIZATION;
    QnnContext_Config_t cc[2] = {QNN_CONTEXT_CONFIG_INIT, QNN_CONTEXT_CONFIG_INIT};
    cc[0].option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM; cc[0].customConfig = &hc[0];
    cc[1].option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM; cc[1].customConfig = &hc[1];
    const QnnContext_Config_t* cfgs[] = {&cc[0], &cc[1], nullptr};
    Qnn_ErrorHandle_t e = Q.contextCreateFromBinary(BE, DV, cfgs, bin, sz, outCtx, nullptr);
    if (e == QNN_SUCCESS) return e;
    const uint64_t code = QNN_GET_ERROR_CODE(e);
    const bool unsupported = (code == QNN_COMMON_ERROR_NOT_SUPPORTED || code == QNN_COMMON_ERROR_INVALID_ARGUMENT ||
                              code == 0x1770 || code == 0x32c9);
    logf("graph %s: SHARE_RESOURCES (%s) rejected rc 0x%lx -> falling back to default context config%s",
         tag, gHtpArch >= 81 ? "CONCURRENT_OPTIMIZATION" : "SEQUENTIAL_WITHOUT_VA_OPTIMIZATION", (unsigned long)e,
         unsupported ? " (disabling SHARE_RESOURCES)" : " (transient, keeping SHARE_RESOURCES enabled)");
    if (unsupported) gShareResSupport.store(0, std::memory_order_relaxed);
    *outCtx = nullptr;
  }
  return Q.contextCreateFromBinary(BE, DV, nullptr, bin, sz, outCtx, nullptr);
}
static string resolveGraphAlias(const string& name) {
  if (name == "rife425_lite_288x160_pyr_gs16") return "rife425_lite_288x160_pyr_gs16_b34";
  if (name == "rife425_lite_256x160_pyr_gs16") return "rife415_lite_256x160_pyr_gs16_b23";
  if (name == "rife415_lite_288x160_pyr_gs16") return "rife415_lite_288x160_pyr_gs16_b23";
  if (name == "rife415_lite_256x160_pyr_gs16") return "rife415_lite_256x160_pyr_gs16_b23";
  return name;
}
static string cacheDirForMode(bool low4) {
  const int arch = effectiveHtpArch();
  return optCacheDir + "/v" + to_string(arch > 0 ? arch : 73) + (low4 ? "_low4" : "");
}
static string cacheBinPath(const Graph* g, bool low4) {
  return cacheDirForMode(low4) + "/" + g->wpackEntry + ".bin";
}
static string cacheTagPath(const string& binPath) { return binPath + ".tag"; }
#if !defined(FSR4NPUD_AS_LIBRARY) && !defined(__ANDROID__)
static bool mkdirsRecursive(const string& dir) {
  if (dir.empty()) return true;
  string cur;
  size_t pos = 0;
  if (dir[0] == '/') { cur = "/"; pos = 1; }
  while (pos <= dir.size()) {
    size_t nx = dir.find('/', pos);
    string seg = (nx == string::npos) ? dir.substr(pos) : dir.substr(pos, nx - pos);
    if (!seg.empty()) {
      if (!cur.empty() && cur.back() != '/') cur.push_back('/');
      cur += seg;
      if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
    }
    if (nx == string::npos) break;
    pos = nx + 1;
  }
  return true;
}
#endif
static string resolveQnnHtpLibPath() {
  Dl_info dli{};
  if (Q.contextCreateFromBinary && dladdr((const void*)Q.contextCreateFromBinary, &dli) && dli.dli_fname && *dli.dli_fname) {
    return dli.dli_fname;
  }
  if (const char* ld = getenv("LD_LIBRARY_PATH")) {
    size_t a = 0;
    string s = ld;
    while (a <= s.size()) {
      size_t b = s.find(':', a);
      string dir = s.substr(a, b == string::npos ? string::npos : b - a);
      if (!dir.empty()) {
        string cand = dir + "/libQnnHtp.so";
        if (access(cand.c_str(), R_OK) == 0) return cand;
      }
      if (b == string::npos) break;
      a = b + 1;
    }
  }
  return "libQnnHtp.so";
}
static string expectedCacheTagStr(const Graph* g, bool low4) {
  const string libPath = resolveQnnHtpLibPath();
  struct stat lst{};
  uint64_t libSz = 0, libMt = 0;
  if (libPath != "libQnnHtp.so" && stat(libPath.c_str(), &lst) == 0) {
    libSz = (uint64_t)lst.st_size;
    libMt = (uint64_t)lst.st_mtime;
  }
  char buf[160];
  snprintf(buf, sizeof buf, "vwp2=%016llx arch=%d vtcm=%d lib=%llu:%llu",
           (unsigned long long)g->wpackTag, effectiveHtpArch(), low4 ? 4 : 8,
           (unsigned long long)libSz, (unsigned long long)libMt);
  return buf;
}
static bool isCacheFresh(const Graph* g, const string& binPath, bool low4) {
  if (access(binPath.c_str(), R_OK) != 0) return false;
  FILE* f = fopen(cacheTagPath(binPath).c_str(), "r");
  if (!f) return false;
  char buf[256]{};
  size_t n = fread(buf, 1, sizeof(buf) - 1, f);
  fclose(f);
  while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) buf[--n] = 0;
  return expectedCacheTagStr(g, low4) == buf;
}
static bool compileGraphIfNeeded(const Graph* g, const string& outBin, bool low4) {
  if (!g || !g->fromWpack) return true;
  if (isCacheFresh(g, outBin, low4)) return true;
#if !defined(FSR4NPUD_AS_LIBRARY) && !defined(__ANDROID__)
  std::lock_guard<std::mutex> clk(gCompileMu);
  if (isCacheFresh(g, outBin, low4)) return true;
  if (optCompilerBin.empty()) {
    logf("FAIL graph @%s: compiler binary path not set", g->sock.c_str());
    return false;
  }
  const size_t sl = outBin.rfind('/');
  if (sl != string::npos && !mkdirsRecursive(outBin.substr(0, sl))) {
    logf("FAIL graph @%s: cannot create cache dir %s (%s)", g->sock.c_str(), outBin.substr(0, sl).c_str(), strerror(errno));
    return false;
  }
  const string libPath = resolveQnnHtpLibPath();
  const int timeoutMs = optCompileTimeoutMs * (g->ng > 1 ? 4 : 1);
  const bool applyLow4 = low4 && strncmp(g->key.c_str(), "anf", 3) != 0;
  int pfd[2]{-1, -1};
  if (pipe2(pfd, O_CLOEXEC) != 0) {
    logf("FAIL graph @%s: pipe2 failed (%s)", g->sock.c_str(), strerror(errno));
    return false;
  }
  const double t0 = now_ms();
  pid_t pid = fork();
  if (pid < 0) {
    close(pfd[0]); close(pfd[1]);
    logf("FAIL graph @%s: fork failed (%s)", g->sock.c_str(), strerror(errno));
    return false;
  }
  if (pid == 0) {
    demoteToSchedOther();
    close(pfd[0]);
    dup2(pfd[1], STDOUT_FILENO);
    dup2(pfd[1], STDERR_FILENO);
    close(pfd[1]);
    vector<const char*> args = {
      optCompilerBin.c_str(),
      "--wpack", g->wpackPath.c_str(),
      "--graph", g->wpackEntry.c_str(),
      "--out", outBin.c_str(),
      "--lib", libPath.c_str(),
    };
    if (applyLow4) {
      args.push_back("--vtcm"); args.push_back("4");
      args.push_back("--patch-vtcm-mb"); args.push_back("8");
    }
    args.push_back(nullptr);
    execv(optCompilerBin.c_str(), const_cast<char* const*>(args.data()));
    fprintf(stderr, "FAIL: execv(%s): %s\n", optCompilerBin.c_str(), strerror(errno));
    _exit(127);
  }
  close(pfd[1]);
  int fl = fcntl(pfd[0], F_GETFL, 0);
  if (fl >= 0) fcntl(pfd[0], F_SETFL, fl | O_NONBLOCK);
  string tail;
  bool timedOut = false, eof = false;
  while (!eof) {
    const double el = now_ms() - t0;
    if (el >= timeoutMs) { timedOut = true; break; }
    int rem = (int)max(1.0, (double)timeoutMs - el);
    pollfd p{pfd[0], POLLIN, 0};
    int pr = poll(&p, 1, rem);
    if (pr < 0) { if (errno == EINTR) continue; break; }
    if (pr == 0) { timedOut = true; break; }
    char buf[4096];
    for (;;) {
      ssize_t nr = read(pfd[0], buf, sizeof buf);
      if (nr > 0) {
        tail.append(buf, (size_t)nr);
        if (tail.size() > 8192) tail.erase(0, tail.size() - 8192);
      } else if (nr == 0) {
        eof = true; break;
      } else {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) break;
        eof = true; break;
      }
    }
  }
  close(pfd[0]);
  if (timedOut) {
    kill(pid, SIGKILL);
  }
  int st = 0;
  while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
  const double ms = now_ms() - t0;
  if (timedOut) {
    unlink(outBin.c_str());
    logf("FAIL graph @%s (%s): on-device compile timed out after %d ms", g->sock.c_str(), g->wpackEntry.c_str(), timeoutMs);
    return false;
  }
  if (!WIFEXITED(st) || WEXITSTATUS(st) != 0 || access(outBin.c_str(), R_OK) != 0) {
    string lastLine;
    size_t pos = tail.rfind('\n');
    size_t prev = (pos == tail.size() - 1 && pos > 0) ? tail.rfind('\n', pos - 1) : pos;
    lastLine = (prev == string::npos) ? tail : tail.substr(prev + 1);
    while (!lastLine.empty() && (lastLine.back() == '\n' || lastLine.back() == '\r')) lastLine.pop_back();
    logf("FAIL graph @%s (%s): compiler exit=%d sig=%d (%s)", g->sock.c_str(), g->wpackEntry.c_str(),
         WIFEXITED(st) ? WEXITSTATUS(st) : -1, WIFSIGNALED(st) ? WTERMSIG(st) : 0, lastLine.c_str());
    return false;
  }
  const string tagStr = expectedCacheTagStr(g, low4);
  if (!diagWriteAtomic(cacheTagPath(outBin), tagStr.data(), tagStr.size())) {
    logf("WARN graph @%s: failed writing cache tag %s", g->sock.c_str(), cacheTagPath(outBin).c_str());
  }
  string okLine = "ok";
  size_t okPos = tail.rfind("COMPILE_OK ");
  if (okPos != string::npos) {
    size_t eol = tail.find('\n', okPos);
    okLine = tail.substr(okPos, eol == string::npos ? string::npos : eol - okPos);
    while (!okLine.empty() && okLine.back() == '\r') okLine.pop_back();
  }
  logf("graph @%s (%s): compiled on-device in %.0f ms -> %s [%s]",
       g->sock.c_str(), g->wpackEntry.c_str(), ms, outBin.c_str(), okLine.c_str());
  return true;
#else
  (void)outBin; (void)low4;
  return false;
#endif
}

static bool contextLoad(Result* r) {
  Graph* g = r->g;
  if (g->fromWpack) {
    const bool low4 = gUseLow4 && strncmp(g->key.c_str(), "anf", 3) != 0;
    if (!compileGraphIfNeeded(g, g->path, low4)) return false;
  }
  if (!parseGraph(g, r->p)) return false;
  if (!isQnn) { if (r->p.stubLoadMs > 0) usleep(r->p.stubLoadMs * 1000); return true; }
  std::lock_guard<std::mutex> cl(gCtxLifeMu);
  std::unique_lock<std::mutex> ql(gQnnMu, std::defer_lock); if (!optLoadConc) ql.lock(); gLoadStart = now_ms(); wdWake(true);   // the hung-load clock starts with the call into the DSP
  Qnn_ErrorHandle_t e = createCtxWithShareRes(r->p.bin.data(), r->p.bin.size(), &r->ctx, g->sock.c_str());
  if (e != QNN_SUCCESS) { logf("graph %s: contextCreateFromBinary rc 0x%lx", g->sock.c_str(), (unsigned long)e); gLoadStart = 0; r->ctx = nullptr; r->ctxFail = true; return false; }
  e = Q.graphRetrieve(r->ctx, r->p.name.c_str(), &r->gh);
  if (e != QNN_SUCCESS) { logf("graph %s: graphRetrieve rc 0x%lx", g->sock.c_str(), (unsigned long)e); Q.contextFree(r->ctx, nullptr); r->ctx = nullptr; gLoadStart = 0; return false; }
  for (int k = 1; r->p.ng > 1 && k < r->p.ng; k++) {   // ANF family: every phase graph of the context by name
    e = Q.graphRetrieve(r->ctx, r->p.names[k].c_str(), &r->gp[k]);
    if (e != QNN_SUCCESS) { logf("graph %s: graphRetrieve %s rc 0x%lx", g->sock.c_str(), r->p.names[k].c_str(), (unsigned long)e); Q.contextFree(r->ctx, nullptr); r->ctx = nullptr; gLoadStart = 0; return false; } }
  r->gp[0] = r->gh;
  gLoadStart = 0; return true; }
static void loaderMain() {
  demoteToSchedOther();   // never run 100-650 ms graph loads at RT SCHED_FIFO priority
  for (;;) { Job j; { std::unique_lock<std::mutex> l(gJobMu); gJobCv.wait(l, [] { return gJobQuit || !gJobs.empty(); }); if (gJobQuit) return; j = gJobs.front(); gJobs.pop_front(); }
    Result* r = new Result(); r->type = j.type; r->g = j.g; double t0 = now_ms();
    if (j.type == J_INFO) { r->ok = parseGraph(j.g, r->p); if (isQnn) parsedFree(r->p); }
    else if (j.type == J_LOAD) { r->ok = contextLoad(r); if (!r->ok && isQnn) parsedFree(r->p); }
    else { if (isQnn) { { std::lock_guard<std::mutex> cl(gCtxLifeMu); std::unique_lock<std::mutex> ql(gQnnMu, std::defer_lock); if (!optLoadConc) ql.lock(); gLoadStart = now_ms(); wdWake(true); Qnn_ErrorHandle_t e = Q.contextFree(j.g->CTX, nullptr); gLoadStart = 0; if (e != QNN_SUCCESS) logf("graph %s: contextFree rc 0x%lx", j.g->sock.c_str(), (unsigned long)e); }
        if (j.g->sc) S.systemContextFree(j.g->sc); j.g->sc = nullptr; vector<uint8_t>().swap(j.g->bin); } r->ok = true; }
    r->ms = now_ms() - t0; { std::lock_guard<std::mutex> l(gJobMu); gResults.push_back(r); } uint64_t v = 1; if (write(gWakeFd, &v, 8) != 8) {} } }

static string loadedList() { string s; for (Graph* g : graphs) if (g->st == Graph::LOADED) s += (s.empty() ? "" : " ") + g->sock; return s.empty() ? "none" : s; }
static string optGraphSet = "auto", optSelfCheck = "auto", gSetTxt = "released (no self-check)";
static string jsonEsc(const string& in) {
  string o; o.reserve(in.size() + 8);
  for (unsigned char ch : in) {
    if (ch == '"') o += "\\\"";
    else if (ch == '\\') o += "\\\\";
    else if (ch == '\n') o += "\\n";
    else if (ch == '\r') o += "\\r";
    else if (ch < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", ch); o += b; }
    else o.push_back((char)ch);
  }
  return o;
}
static void diagWriteStatus(bool force) {
  if (optDiagDir.empty()) return;
  const double tn = now_ms();
  if (!force && tn - gDiagLastStatusMs < 2000.0) return;
  gDiagLastStatusMs = tn;
  string lastErr;
  { std::lock_guard<std::mutex> l(gDiagMu); lastErr = gDiagLastErr; }
  const PowerSet E = psEff();
  string lg = "[";
  bool first = true;
  for (Graph* g : graphs) {
    if (g->st == Graph::LOADED) {
      if (!first) lg += ",";
      first = false;
      lg += "\"" + jsonEsc(g->name) + "\"";
    }
  }
  lg += "]";
  char buf[2048];
  int n = snprintf(buf, sizeof buf,
    "{\n"
    "  \"version\": \"0.22.0\",\n"
    "  \"pid\": %d,\n"
    "  \"backend\": \"%s\",\n"
    "  \"htp_arch\": %d,\n"
    "  \"alloc\": \"%s\",\n"
    "  \"graph_set\": \"%s\",\n"
    "  \"loaded_graphs\": %s,\n"
    "  \"active_clients\": %zu,\n"
    "  \"total_jobs\": %llu,\n"
    "  \"total_errors\": %llu,\n"
    "  \"soft_timeouts\": %llu,\n"
    "  \"consec_qnn_err\": %d,\n"
    "  \"last_error\": \"%s\",\n"
    "  \"power_mode\": \"%s\",\n"
    "  \"power_voted\": %s,\n"
    "  \"power_corner\": \"%s\",\n"
    "  \"power_bus\": \"%s\",\n"
    "  \"power_qnn_mode\": \"%s\",\n"
    "  \"hmx_sleep_tier\": %d,\n"
    "  \"hmx_sleep_us\": %u,\n"
    "  \"uptime_s\": %.2f,\n"
    "  \"wall_s\": %.3f\n"
    "}\n",
    (int)getpid(), optBackend.c_str(), effectiveHtpArch(),
    jsonEsc(isQnn ? gAllocName : string(stubAllocName())).c_str(),
    jsonEsc(gSetTxt).c_str(), lg.c_str(), clients.size(),
    (unsigned long long)gTotalJobs, (unsigned long long)gTotalErrors, (unsigned long long)gSoftTotal,
    gConsecQnnErr.load(std::memory_order_relaxed), jsonEsc(lastErr).c_str(),
    jsonEsc(gPowerModeName).c_str(), gVoted ? "true" : "false",
    cName(E.core), cName(E.bus), mName(E.mode), gGov.active ? gGov.hmxSleepTier : -1,
    wantHmxTimeoutUs(gVoted || (!isQnn && !clients.empty()), E), (tn - T0) / 1e3, wall_s());
  if (n > 0) diagWriteAtomic(optDiagDir + "/status.json", buf, (size_t)min(n, (int)sizeof(buf) - 1));
}
static void statusLine() { string st = "STATUS=serving " + to_string(graphs.size()) + " socket(s), alloc " + (isQnn ? gAllocName : string(stubAllocName())) + ", graphs: " + gSetTxt + ", loaded: " + loadedList(); sdNotify(st.c_str()); }
static int loadedCount() { int n = 0; for (Graph* g : graphs) if (g->st == Graph::LOADED || g->st == Graph::LOADING) n++; return n; }
static int optMaxGraphs = 0;   // 0 = off; the DSP session runs only about 52 graphs in total (measured), an ANF family counts its phase graphs
static int loadedGraphs() { int n = 0; for (Graph* g : graphs) if (g->st == Graph::LOADED || g->st == Graph::LOADING) n += g->ng > 0 ? g->ng : 1; return n; }
static Graph* lruIdle() { Graph* b = nullptr; for (Graph* g : graphs) if (g->st == Graph::LOADED && g->pins == 0 && !g->keep && (!b || g->lastUse < b->lastUse)) b = g; return b; }
static void startUnload(Graph* g, const char* why) { logf("graph %s: unloading (%s)", g->sock.c_str(), why); g->st = Graph::UNLOADING; post(J_UNLOAD, g); }
static void startLoad(Graph* g) {
  while (loadedCount() + 1 > optMaxLoaded || (optMaxGraphs > 0 && loadedGraphs() + (g->infoReady && g->ng > 0 ? g->ng : 1) > optMaxGraphs)) { Graph* v = lruIdle(); if (!v) { logf("graph %s: every loaded graph has a client, going over --max-loaded %d", g->sock.c_str(), optMaxLoaded); break; } startUnload(v, "least recently used"); }
  g->st = Graph::LOADING; post(J_LOAD, g); }
static void trimLoaded() { while (loadedCount() > optMaxLoaded || (optMaxGraphs > 0 && loadedGraphs() > optMaxGraphs)) { Graph* v = lruIdle(); if (!v) break; startUnload(v, "least recently used"); } }
static void graphWanted(Graph* g) {   // a client connected
  g->lastUse = now_ms();
  if (g->st == Graph::IDLE) startLoad(g);
  else if (g->st == Graph::UNLOADING) g->reload = true;
  else if (g->st == Graph::FAILED && now_ms() >= g->retryAt) startLoad(g); }
static void infoApply(Graph* g, const Parsed& p) { g->ng = p.ng; g->nt = p.nt; memcpy(g->bytes, p.bytes, sizeof g->bytes); g->name = p.name; g->stubDelayUs = p.stubDelayUs; g->infoReady = true; }
static void loadedApply(Graph* g, Result* r) { g->ng = r->p.ng; if (g->ng > 1) { for (int k = 0; k < 64; k++) g->GP[k] = r->gp[k]; memcpy(g->TP, r->p.TP, sizeof g->TP); logf("graph %s: ANF family of %d phase graphs in one context", g->sock.c_str(), g->ng); } infoApply(g, r->p); g->CTX = r->ctx; g->G = r->gh; g->sc = r->p.sc; r->p.sc = nullptr; g->bin.swap(r->p.bin); memcpy(g->T, r->p.T, sizeof g->T); g->st = Graph::LOADED; g->evictRetried = false; g->lastUse = now_ms(); }
static void graphFailed(Graph* g) {
  g->st = Graph::FAILED; g->retryAt = now_ms() + optGraphRetryMs; g->evictRetried = false;
  vector<Client*> mine; for (Client* c : clients) if (c->g == g && c->ready) mine.push_back(c);   // these were told SETUP_OK; a client before ALLOC gets the error as its answer
  for (Client* c : mine) { sendErr(c, E_SYS, 0, "graph could not be loaded"); dropClient(c, "graph load failed"); clientsDone--; } }
static void graphLoaded(Graph* g) {
  if (!gAllocReady) allocVkTest(g);
  vector<Client*> mine; for (Client* c : clients) if (c->g == g && c->ready && !c->registered) mine.push_back(c);
  for (Client* c : mine) { int st = registerTensors(c, c->setupFlags); if (st) { unreg(c); sendErr(c, st, 0, "register failed"); dropClient(c, "register failed"); clientsDone--; } else c->registered = true; } }
static void resultsApply() {
  for (;;) { Result* r; { std::lock_guard<std::mutex> l(gJobMu); if (gResults.empty()) return; r = gResults.front(); gResults.pop_front(); } Graph* g = r->g;
    if (r->type == J_INFO) { if (r->ok) { if (!g->infoReady) infoApply(g, r->p); }
      else if (g->st == Graph::IDLE) { logf("graph %s: file %s missing or bad, the other graphs are not affected", g->sock.c_str(), g->path.c_str()); g->st = Graph::FAILED; g->retryAt = now_ms() + optGraphRetryMs; } }
    else if (r->type == J_LOAD) {
      if (r->ok) { loadedApply(g, r); logf("graph %s (%s): context loaded %.1f ms; loaded now: %s", g->sock.c_str(), g->name.c_str(), r->ms, loadedList().c_str()); if (!gExiting) graphLoaded(g); statusLine(); diagFlushLog(true); diagWriteStatus(true); }
      else if (!gExiting) { bool freed = false; if (r->ctxFail && !g->evictRetried) while (Graph* v = lruIdle()) { startUnload(v, "a load failed, freeing memory"); freed = true; }   // idle graphs may hold the memory: free them, then try once more
        if (freed) { g->evictRetried = true; post(J_LOAD, g); } else { logf("graph %s: load failed, next try after %d ms; the other graphs are not affected", g->sock.c_str(), optGraphRetryMs); graphFailed(g); diagFlushLog(true); diagWriteStatus(true); } } }
    else { g->st = Graph::IDLE; g->CTX = nullptr; g->G = nullptr; logf("graph %s: unloaded %.1f ms; loaded now: %s", g->sock.c_str(), r->ms, loadedList().c_str()); statusLine(); diagFlushLog(true); diagWriteStatus(true);
      const bool again = g->reload || g->pins > 0; g->reload = false; if (again && !gExiting) startLoad(g); }
    delete r; } }

// ---------------- package 16: graph set (released, or the 4 MB-plan "low" set for units with a faulty upper VTCM window)
// Some SM8550 units give wrong NPU results with the released graphs: fixed bits in the upper part of the 8 MB VTCM window read
// wrong (GitHub issue 2; test 7 on an Odin 2 Portal: released and 5-7 MB plans wrong, 4 MB plans with the file's window size set
// to 8 MB correct in 20 of 20 runs). <graph-dir>/low4/ holds every graph planned for a 4 MB window (stored size patched to 8 MB,
// so the runtime puts the window at the bottom) and the file SELFCHECK: "<graph> <16 hex digits>" = the expected output hash of
// that graph for the fixed input of fsr4npu-check.
// --graph-set auto (default; env FSR4NPUD_GRAPH_SET): at start, before any socket is bound, the released <graph> runs 3 times
//   on the fixed input. Hash right: the released set (good units keep the faster graphs). Hash wrong: the same check on
//   low4/<graph>; right -> every graph is loaded from low4/; wrong or missing -> exit 4 (the unit does not restart; Vela then
//   runs FSR 4 on the GPU instead of showing a broken picture). No low4/SELFCHECK (the v79 folder, old images) or the check
//   cannot run (file, load or execute error): the released set, as before.
// --graph-set released: no check (package 15 behaviour).  --graph-set low: low4/ without a check (tests).
// Only with --graphs (the service); not in the one-graph --name mode.
static const char* kLowDir = "low4";
struct SelfCheckMetrics { double meanDiff = 0, bigPct = 0; int maxDiff = 0; uint64_t anyDiff = 0, bigDiff = 0, totBytes = 0; };
// 1 = right, 0 = wrong (mismatch / constant / NaN / excessive variance), -1 = could not run (missing/parse/load), -2 = execute error/timeout.
// Raw client buffers: no shared buffer, nothing registered, context freed again.
static int gSelfCheckRuns = 0;
static int selfCheckRun(const string& path, uint64_t want, bool toleranceMode, uint64_t* got, double* exMs, string* why, SelfCheckMetrics* met = nullptr) {
  *got = 0; *exMs = 0;
  if (met) *met = SelfCheckMetrics{};
  if (!isQnn) {   // stub backend: FSR4NPUD_SELFCHECK_STUB="<released>,<low>" each ok | wrong | missing (tests of the choice only)
    const char* e = getenv("FSR4NPUD_SELFCHECK_STUB"); string s = e ? e : "ok,ok"; size_t c = s.find(',');
    const string v = gSelfCheckRuns++ == 0 ? s.substr(0, c) : (c == string::npos ? string("ok") : s.substr(c + 1));
    if (v == "missing") { *why = "file missing (stub)"; return -1; } *got = v == "ok" ? want : want ^ 0x5a5a; *exMs = 0.01; return v == "ok" ? 1 : 0; }
  if (access(path.c_str(), R_OK) != 0) { *why = "file missing"; return -1; }
  Graph g; g.path = path; g.sock = "selfcheck"; Parsed o; if (!parseGraph(&g, o)) { parsedFree(o); *why = "the graph file cannot be read"; return -1; }
  Qnn_ContextHandle_t ctx = nullptr; Qnn_GraphHandle_t G = nullptr; int res = -1; char b[128];
  { std::lock_guard<std::mutex> ql(gQnnMu); gLoadStart = now_ms(); wdWake(true);   // the hung-load watchdog covers the load
    Qnn_ErrorHandle_t e = Q.contextCreateFromBinary(BE, DV, nullptr, o.bin.data(), o.bin.size(), &ctx, nullptr); gLoadStart = 0;
    if (e != QNN_SUCCESS) { snprintf(b, sizeof b, "contextCreateFromBinary rc 0x%lx", (unsigned long)e); *why = b; ctx = nullptr; }
    else if ((e = Q.graphRetrieve(ctx, o.name.c_str(), &G)) != QNN_SUCCESS) { snprintf(b, sizeof b, "graphRetrieve rc 0x%lx", (unsigned long)e); *why = b; }
    else {
      if (!gAllocReady) allocVkTestCtx(ctx, o.bytes[0], o.T[0], false);
      vector<vector<uint8_t>> buf(o.nt); Qnn_Tensor_t T[FSR4NPU_MAXT];
      for (uint32_t k = 0; k < o.nt; k++) { buf[k].assign(o.bytes[k], 0); T[k] = o.T[k]; T[k].v1.memType = QNN_TENSORMEMTYPE_RAW;
        T[k].v1.clientBuf.data = buf[k].data(); T[k].v1.clientBuf.dataSize = (uint32_t)o.bytes[k]; }
      for (uint64_t i = 0; i < o.bytes[0]; i++) buf[0][i] = (uint8_t)((i * 7u + (i >> 12)) % 59u);   // the input of fsr4npu-check
      vector<double> ex; res = 1;
      vector<vector<uint8_t>> ref;
      uint64_t totBytes = 0, anyDiff = 0, bigDiff = 0, sumDiff = 0; int maxDiff = 0;
      for (int r = 0; r < 3 && res == 1; r++) {
        for (uint32_t k = 1; k < o.nt; k++) memset(buf[k].data(), 0xA5 ^ r, buf[k].size());   // a run that writes nothing cannot pass
        const double t0 = now_ms();
        e = Q.graphExecute(G, &T[0], 1, &T[1], o.nt - 1, nullptr, nullptr);
        const double runMs = now_ms() - t0;
        ex.push_back(runMs);
        if (e != QNN_SUCCESS) { snprintf(b, sizeof b, "graphExecute rc 0x%lx", (unsigned long)e); *why = b; res = -2; break; }
        if (optExecTimeoutMs > 0 && runMs > optExecTimeoutMs) { snprintf(b, sizeof b, "graphExecute timeout (%.1f ms > %d ms)", runMs, optExecTimeoutMs); *why = b; res = -2; break; }
        // Guard against dead / zeroed / constant / NaN output tensors on any run
        for (uint32_t k = 1; k < o.nt && res == 1; k++) {
          const uint8_t* p = buf[k].data(); const size_t n = buf[k].size();
          if (n == 0) continue;
          bool allSame = true; const uint8_t b0 = p[0];
          for (size_t i = 1; i < n; i++) if (p[i] != b0) { allSame = false; break; }
          if (allSame) { snprintf(b, sizeof b, "output tensor %u is constant/all-0x%02x on run %d", k, (unsigned)b0, r + 1); *why = b; res = 0; break; }
          const Qnn_DataType_t dt = o.T[k].v1.dataType;
          if (dt == QNN_DATATYPE_FLOAT_16) {
            for (size_t i = 0; i + 1 < n; i += 2) {
              uint16_t hv; memcpy(&hv, p + i, 2);
              if ((hv & 0x7c00u) == 0x7c00u && (hv & 0x03ffu) != 0) { snprintf(b, sizeof b, "NaN in FP16 output tensor %u on run %d", k, r + 1); *why = b; res = 0; break; }
            }
          } else if (dt == QNN_DATATYPE_FLOAT_32) {
            for (size_t i = 0; i + 3 < n; i += 4) {
              uint32_t uv; memcpy(&uv, p + i, 4);
              if ((uv & 0x7f800000u) == 0x7f800000u && (uv & 0x007fffffu) != 0) { snprintf(b, sizeof b, "NaN in FP32 output tensor %u on run %d", k, r + 1); *why = b; res = 0; break; }
            }
          }
        }
        if (res != 1) break;
        uint64_t hh = 1469598103934665603ULL; for (uint32_t k = 1; k < o.nt; k++) hh ^= fnv64(buf[k].data(), buf[k].size()) + k;   // as fsr4npu-check
        if (want == 0) {
          *got = hh;
          if (r == 0) {
            ref.resize(o.nt);
            for (uint32_t k = 1; k < o.nt; k++) ref[k] = buf[k];
          } else {
            for (uint32_t k = 1; k < o.nt; k++) {
              const uint8_t* a = ref[k].data(); const uint8_t* bv = buf[k].data(); const size_t n = buf[k].size();
              totBytes += n;
              for (size_t i = 0; i < n; i++) {
                const int d = a[i] > bv[i] ? (int)(a[i] - bv[i]) : (int)(bv[i] - a[i]);
                if (d > 0) { anyDiff++; sumDiff += (uint64_t)d; if (d > 8) bigDiff++; if (d > maxDiff) maxDiff = d; }
              }
            }
          }
        } else { *got = hh; if (hh != want) res = 0; } }
      if (want == 0 && res == 1 && totBytes > 0) {
        const double meanDiff = (double)sumDiff / (double)totBytes;
        const double bigPct = 100.0 * (double)bigDiff / (double)totBytes;
        if (met) { met->meanDiff = meanDiff; met->bigPct = bigPct; met->maxDiff = maxDiff; met->anyDiff = anyDiff; met->bigDiff = bigDiff; met->totBytes = totBytes; }
        char info[128]; snprintf(info, sizeof info, "meanDiff=%.3f, bigDiff=%.2f%% (maxDiff=%d, %llu/%llu)",
                                 meanDiff, bigPct, maxDiff, (unsigned long long)bigDiff, (unsigned long long)totBytes);
        *why = info;
        if (toleranceMode) {
          // HTP v79 (SM8750) / v81 (SM8850): healthy silicon exhibits benign run-to-run rounding noise
          // (measured on Odin 3: meanDiff ~2.96, bigDiff ~3.85-4.95%, ~38-40 dB); fail only on true corruption.
          if (meanDiff > 12.0 || bigPct > 20.0) res = 0;
        } else {
          // Strict bit-exact repeatability (v73/v75 or explicit FSR4NPUD_SELFCHECK=strict).
          if (anyDiff > 0) res = 0;
        }
      }
      if (!ex.empty()) { sort(ex.begin(), ex.end()); *exMs = ex[ex.size() / 2]; } }
    if (ctx) Q.contextFree(ctx, nullptr); }
  parsedFree(o); return res; }
// Returns 0 to go on, or the exit code. Sets the graphs' paths and gSetTxt.
static int graphSetChoose() {
  const string low = optGraphDir + "/" + kLowDir;
  auto useLow = [&]() {
    int keptBase = 0;
    for (Graph* g : graphs) {
      // ANF graph families (anf*s32) are not built into low4/; also never rewrite any graph whose low4/ variant is absent.
      if (strncmp(g->key.c_str(), "anf", 3) == 0) { keptBase++; continue; }
      if (g->fromWpack) {
        g->path = cacheBinPath(g, true);
        gUseLow4 = true;
        continue;
      }
      const string lp = low + "/" + g->key + ".bin";
      if (access(lp.c_str(), R_OK) == 0) g->path = lp;
      else { keptBase++; logf("graph set: low4 variant missing for %s (%s), keeping base %s", g->key.c_str(), lp.c_str(), g->path.c_str()); }
    }
    if (keptBase > 0) logf("graph set: low4 active (%d graph(s) kept on base dir)", keptBase);
  };
  if (optGraphSet == "released" || optSelfCheck == "off") { gSetTxt = "released (no self-check)"; logf("graph set: released, no self-check (%s)", optSelfCheck == "off" ? "FSR4NPUD_SELFCHECK=off" : "--graph-set released"); return 0; }
  if (optGraphSet == "low") { useLow(); gSetTxt = "low4 (forced)"; logf("graph set: LOW, the 4 MB-plan graphs of %s for every graph, no self-check (--graph-set low)", low.c_str()); return 0; }
  const bool warnOnly = (optSelfCheck == "warn");
  const bool forceStrict = (optSelfCheck == "strict");
  const int arch = effectiveHtpArch();
  const bool isV79Plus = (arch >= 79);
  const bool useTolerance = isV79Plus && !forceStrict;
  string gname; uint64_t want = 0;
  if (!useTolerance) {
    FILE* f = fopen((low + "/SELFCHECK").c_str(), "r"); char n[64], h[32];
    if (f) { if (fscanf(f, "%63s %31s", n, h) == 2 && strlen(h) == 16 && strspn(h, "0123456789abcdef") == 16) { gname = n; want = strtoull(h, nullptr, 16); } fclose(f); }
    if (gname.empty()) {
      for (Graph* g : graphs) {
        if (g->key == "nf4_k1h_360" && g->fromWpack) {
          gname = "nf4_k1h_360";
          want = 0x80543bbaf9b5666dULL;
          break;
        }
      }
    }
  }
  if (useTolerance || gname.empty()) {
    // HTP v79 (SM8750) / v81 (SM8850) under default auto/warn: 3x nf4_k1h_360 quality-tolerance repeatability check.
    // Strict mode (or v73/v75 without low4/SELFCHECK): 3x nf4_k1h_360 bit-exact repeatability check.
    string probe, probePath;
    Graph* gProbe = nullptr;
    for (Graph* g : graphs) if (g->key == "nf4_k1h_360") { probe = g->key; probePath = g->path; gProbe = g; break; }
    if (probe.empty()) { logf("graph set: released, no self-check (no %s/SELFCHECK)", low.c_str()); return 0; }
    if (gProbe && gProbe->fromWpack && !compileGraphIfNeeded(gProbe, probePath, false)) {
      logf("graph set: released. Repeatability self-check could not compile %s", probe.c_str());
      return 0;
    }
    uint64_t got = 0; double ex = 0; string why; SelfCheckMetrics met; const double t0 = now_ms();
    const int r = selfCheckRun(probePath, 0, useTolerance, &got, &ex, &why, &met);
    if (r == 1) {
      if (useTolerance) {
        gSetTxt = "released (v79/v81 tolerance ok)";
        logf("graph set: released. Self-check PASS (v79/v81 rounding tolerance: meanDiff=%.3f, bigDiff=%.2f%%, maxDiff=%d, arch=v%d, %s hash %016llx, execute %.2f ms, %.0f ms in all)",
             met.meanDiff, met.bigPct, met.maxDiff, arch, probe.c_str(), (unsigned long long)got, ex, now_ms() - t0);
      } else {
        gSetTxt = "released (repeatability ok)";
        logf("graph set: released. Repeatability self-check PASS (strict bit-exact: %s hash %016llx, %s, execute %.2f ms, %.0f ms in all)",
             probe.c_str(), (unsigned long long)got, why.c_str(), ex, now_ms() - t0);
      }
      return 0;
    }
    if (r == -1) { logf("graph set: released. Repeatability self-check could not run (%s %s)", probe.c_str(), why.c_str()); return 0; }
    if (warnOnly) {
      gSetTxt = "released (self-check WARN)";
      logf("WARN graph set: released (FSR4NPUD_SELFCHECK=warn). Repeatability self-check differed for %s (%s, last hash %016llx), continuing anyway",
           probe.c_str(), why.c_str(), (unsigned long long)got);
      return 0;
    }
    logf("FAIL graph set: NONE. REPEATABILITY SELF-CHECK FAILED for %s (%s, last hash %016llx, mode=%s, arch=v%d). "
         "The NPU of this unit is unstable: exit 4, no restart; Vela runs FSR 4 on the GPU",
         probe.c_str(), why.c_str(), (unsigned long long)got, useTolerance ? "v79/v81-tolerance" : "strict", arch);
    sdNotify("STATUS=FAIL NPU repeatability self-check: unstable output, NPU off"); return 4; }
  string scPath = optGraphDir + "/" + gname + ".bin";
  Graph* gProbe = nullptr;
  for (Graph* g : graphs) if (g->key == gname) { scPath = g->path; gProbe = g; break; }
  if (gProbe && gProbe->fromWpack && !compileGraphIfNeeded(gProbe, scPath, false)) {
    logf("graph set: released. Self-check could not compile %s", gname.c_str());
    return 0;
  }
  uint64_t got = 0, gotL = 0; double ex = 0, exL = 0; string why, whyL; const double t0 = now_ms();
  const int r = selfCheckRun(scPath, want, false, &got, &ex, &why);
  if (r == 1) { gSetTxt = "released (self-check ok)";
    logf("graph set: released. Self-check ok: %s hash %016llx in 3 of 3 runs, execute %.2f ms without a power vote, %.0f ms in all", gname.c_str(), (unsigned long long)got, ex, now_ms() - t0); return 0; }
  if (r == -1) { logf("graph set: released. The self-check could not run (%s %s): nothing is known about this unit's NPU memory", gname.c_str(), why.c_str()); return 0; }
  const string lowPath = (gProbe && gProbe->fromWpack) ? cacheBinPath(gProbe, true) : (low + "/" + gname + ".bin");
  if (gProbe && gProbe->fromWpack && !compileGraphIfNeeded(gProbe, lowPath, true)) {
    whyL = "on-device low4 compile failed";
  }
  const int rl = (whyL.empty()) ? selfCheckRun(lowPath, want, false, &gotL, &exL, &whyL) : -1;
  if (rl == 1) { useLow(); gSetTxt = "low4 (self-check: released wrong, low4 ok)";
    logf("graph set: LOW. SELF-CHECK FAILED for the released %s: hash %016llx, expected %016llx (this unit's NPU memory gives wrong results in the upper VTCM window). "
         "Every graph is loaded from %s: its %s is right, execute %.2f ms (released %.2f ms), %.0f ms in all",
         gname.c_str(), (unsigned long long)got, (unsigned long long)want, (gProbe && gProbe->fromWpack) ? cacheDirForMode(true).c_str() : low.c_str(), gname.c_str(), exL, ex, now_ms() - t0); return 0; }
  char lw[160]; if (rl < 0) snprintf(lw, sizeof lw, "the 4 MB-plan graph could not run (%s)", whyL.c_str()); else snprintf(lw, sizeof lw, "the 4 MB-plan graph is wrong too (hash %016llx)", (unsigned long long)gotL);
  if (warnOnly) {
    gSetTxt = "released (self-check WARN)";
    logf("WARN graph set: released (FSR4NPUD_SELFCHECK=warn). Self-check failed for %s (hash %016llx, expected %016llx) and %s; continuing anyway",
         gname.c_str(), (unsigned long long)got, (unsigned long long)want, lw);
    return 0;
  }
  logf("FAIL graph set: NONE. SELF-CHECK FAILED for the released %s (hash %016llx, expected %016llx) and %s. The NPU of this unit cannot give right results: "
       "exit 4, no restart; Vela runs FSR 4 on the GPU", gname.c_str(), (unsigned long long)got, (unsigned long long)want, lw);
  sdNotify("STATUS=FAIL NPU self-check: released and low4 graphs wrong, NPU off"); return 4; }

// The process used to reclaim these resources after every early return. An
// embedder may start another run, so every path must stop and join both workers.
struct DaemonResources {
  std::thread loader, watchdog;
  int inotifyFd = -1;
  bool stopped = false;
#ifdef FSR4NPUD_AS_LIBRARY
  cpu_set_t callerAffinity{};
  bool haveCallerAffinity = sched_getaffinity(0, sizeof callerAffinity, &callerAffinity) == 0;
#endif

  void shutdown() {
    if (stopped) return;
    stopped = true;
#ifdef FSR4NPUD_AS_LIBRARY
    fsr4npud_request_stop();
#endif
    gExiting = true;
    if (loader.joinable()) {
      { std::lock_guard<std::mutex> lock(gJobMu); gJobQuit = true; }
      gJobCv.notify_one();
      loader.join();
      resultsApply();
      gJobs.clear();
    }
    while (!clients.empty()) dropClient(clients.front(), "daemon exit");
    if (inotifyFd >= 0) close(inotifyFd);
    for (Graph* g : graphs) if (g->ls >= 0) { close(g->ls); g->ls = -1; }
    if (gEpFd >= 0) { close(gEpFd); gEpFd = -1; }
    {
#ifdef FSR4NPUD_AS_LIBRARY
      std::lock_guard<std::mutex> lock(gControlMu);
#elif defined(__ANDROID__)
      gSignalWakeFd = -1;
#endif
      if (gWakeFd >= 0) { close(gWakeFd); gWakeFd = -1; }
    }
    if (isQnn) {
      powerVote(false, "daemon exit");
      if (gPerf && gPcidValid) { gPerf->destroyPowerConfigId(gPcid); gPcidValid = false; }
      for (Graph* g : graphs) {
        if (g->CTX) {
          gLoadStart = now_ms();
          wdWake(true);
          Q.contextFree(g->CTX, nullptr);
          gLoadStart = 0;
          g->CTX = nullptr;
        }
        if (g->sc) { S.systemContextFree(g->sc); g->sc = nullptr; }
      }
#ifdef FSR4NPUD_AS_LIBRARY
      if (DV && Q.deviceFree) Q.deviceFree(DV);
#endif
      if (BE) Q.backendFree(BE);
      if (rDeinit) rDeinit();
    }
    if (watchdog.joinable()) {
      { std::lock_guard<std::mutex> lock(gWdMu); gWdQuit = true; }
      gWdCv.notify_one();
      watchdog.join();
    }
    if (VA.dev) {
      auto destroy = (PFN_vkDestroyDevice)VA.gipa(VA.inst, "vkDestroyDevice");
      if (destroy) destroy(VA.dev, nullptr);
    }
    if (VA.inst) {
      auto destroy = (PFN_vkDestroyInstance)VA.gipa(VA.inst, "vkDestroyInstance");
      if (destroy) destroy(VA.inst, nullptr);
    }
#ifdef FSR4NPUD_AS_LIBRARY
    if (VA.so) dlclose(VA.so);
    VA = {};
    gCivacPool.stop();
    if (haveCallerAffinity) (void)sched_setaffinity(0, sizeof callerAffinity, &callerAffinity);
    if (gQnnLog && Q.logFree) Q.logFree(gQnnLog);
    if (gQnnHtpSo) dlclose(gQnnHtpSo);
    if (gQnnSystemSo) dlclose(gQnnSystemSo);
    if (gRpcSo) dlclose(gRpcSo);
    gQnnHtpSo = gQnnSystemSo = gRpcSo = nullptr;
    gQnnLog = nullptr;
    BE = DV = nullptr;
    gPerf = nullptr;
    Q = {}; S = {};
    rAlloc = nullptr; rToFd = nullptr; rFree = nullptr; rDeinit = nullptr; rRegDma = nullptr;
#endif
  }

  ~DaemonResources() {
    shutdown();
    for (Graph* g : graphs) delete g;
    graphs.clear();
  }
};

#ifdef FSR4NPUD_AS_LIBRARY
static int daemonMain(int argc, char** argv) {
#else
int main(int argc, char** argv) {
#endif
  T0 = now_ms();
#ifndef FSR4NPUD_AS_LIBRARY
  setvbuf(stderr, nullptr, _IOLBF, 0);
#endif
  DaemonResources resources;
  if (const char* pl = getenv("FSR4NPUD_POWER_LIVE")) optPowerLive = pl;   // NPUPWR: the control file ("" or off: none)
  if (const char* dd = getenv("FSR4NPUD_DIAG_DIR")) optDiagDir = dd;
  if (const char* ps = getenv("FSR4NPUD_POWER_STATS_JOBS")) optPowerStatsJobs = atoi(ps);
  if (const char* gs = getenv("FSR4NPUD_GRAPH_SET")) optGraphSet = gs;
  if (const char* sc = getenv("FSR4NPUD_SELFCHECK")) optSelfCheck = sc;
  if (const char* lc = getenv("FSR4NPUD_LOAD_CONCURRENT")) optLoadConc = atoi(lc) != 0;
  if (const char* ac = getenv("FSR4NPUD_AUTO_CHIP_DIR")) optAutoChipDir = atoi(ac) != 0;
  if (const char* wd = getenv("FSR4NPUD_WPACK_DIR")) optWpackDir = wd;
  if (const char* cd = getenv("FSR4NPUD_CACHE_DIR")) optCacheDir = cd;
  if (const char* cb = getenv("FSR4NPUD_COMPILER_BIN")) optCompilerBin = cb;
  if (const char* ct = getenv("FSR4NPUD_COMPILE_TIMEOUT_MS")) if (atoi(ct) > 0) optCompileTimeoutMs = atoi(ct);
  { const string ge = govEnv(); if (!ge.empty()) { fprintf(stderr, "%s\n", ge.c_str()); return 2; } }   // R4 governor
  if (const char* pc = getenv("FSR4NPUD_POWER_CORNER")) if (*pc && !powerCornerParse(pc)) { fprintf(stderr, "FSR4NPUD_POWER_CORNER must be max, turbo_l3, turbo_l2, turbo_plus, turbo, nom_plus, nom, svs_plus, svs, svs2 or dcvs\n"); return 2; }
  string optPowerPreset;
  if (const char* pm = getenv("VELA_NPU_POWER_MODE")) if (*pm) optPowerPreset = pm;
  for (int i = 1; i < argc; i++) { string a = argv[i]; bool missing = false;
    auto nx = [&]() -> const char* { if (i + 1 >= argc) { missing = true; return ""; } return argv[++i]; };
    if (a == "--name") optName = nx(); else if (a == "--backend") optBackend = nx(); else if (a == "--ctx") optCtx = nx();
    else if (a == "--stub-bytes") optStubBytes = strtoull(nx(), 0, 10); else if (a == "--stub-nout") optStubNout = atoi(nx()); else if (a == "--stub-delay-us") optStubDelayUs = atoi(nx()); else if (a == "--stub-load-ms") optStubLoadMs = atoi(nx());
    else if (a == "--graphs") optGraphs = nx(); else if (a == "--graph-dir") optGraphDir = nx(); else if (a == "--socket-prefix") optSocketPrefix = nx(); else if (a == "--max-loaded") optMaxLoaded = atoi(nx()); else if (a == "--max-loaded-graphs") optMaxGraphs = atoi(nx()); else if (a == "--load-concurrent") optLoadConc = true; else if (a == "--load-serialized") optLoadConc = false;
    else if (a == "--graph-idle-ms") optGraphIdleMs = atoi(nx()); else if (a == "--graph-retry-ms") optGraphRetryMs = atoi(nx()); else if (a == "--load-hard-timeout-ms") optLoadHardMs = atoi(nx());
    else if (a == "--max-clients") optMaxClients = atoi(nx()); else if (a == "--allow-uid") allowUid.push_back((uid_t)atoi(nx())); else if (a == "--allow-gid") allowGid.push_back((gid_t)atoi(nx())); else if (a == "--exec-timeout-ms") optExecTimeoutMs = atoi(nx());
    else if (a == "--exit-after-clients") optExitAfter = atoi(nx()); else if (a == "--max-seconds") optMaxSec = atoi(nx()); else if (a == "--qnn-log") optQnnLog = atoi(nx()); else if (a == "--alloc") optAlloc = nx();
    else if (a == "--exec-hard-timeout-ms") optExecHardMs = atoi(nx()); else if (a == "--power-grace-ms") optPowerGraceMs = atoi(nx());
    else if (a == "--graph-set") optGraphSet = nx(); else if (a == "--selfcheck") optSelfCheck = nx(); else if (a == "--power-live") optPowerLive = nx(); else if (a == "--power-stats-jobs") optPowerStatsJobs = atoi(nx());
    else if (a == "--diag-dir") optDiagDir = nx(); else if (a == "--power-mode-file") optPowerModeFile = nx();
    else if (a == "--power-preset") optPowerPreset = nx();
    else if (a == "--auto-chip-dir") optAutoChipDir = true;
    else if (a == "--wpack-dir") optWpackDir = nx();
    else if (a == "--cache-dir") optCacheDir = nx();
    else if (a == "--compiler-bin") optCompilerBin = nx();
    else if (a == "--compile-timeout-ms") optCompileTimeoutMs = atoi(nx());
    else if (a == "--power-corner") { if (const char* corner = nx(); !missing && !powerCornerParse(corner)) { fprintf(stderr, "--power-corner must be max, turbo_l3, turbo_l2, turbo_plus, turbo, nom_plus, nom, svs_plus, svs, svs2 or dcvs\n"); return 2; } }
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    if (missing) { fprintf(stderr, "missing value for %s\n", a.c_str()); return 2; }
  }
  if (!validAlloc(optAlloc, kAndroidBuild)) {
    fprintf(stderr, "--alloc must be %s\n", kAndroidBuild ? "auto, rpcmem, vk, memfd or ahb" : "auto, rpcmem, vk or memfd");
    return 2;
  }
  if (!optGraphs.empty() && (optGraphDir.empty() || !optCtx.empty())) { fprintf(stderr, "--graphs needs --graph-dir and excludes --ctx\n"); return 2; }
  if (optMaxLoaded < 1) { fprintf(stderr, "--max-loaded must be at least 1\n"); return 2; }
  if (optGraphSet != "auto" && optGraphSet != "released" && optGraphSet != "low") { fprintf(stderr, "--graph-set / FSR4NPUD_GRAPH_SET must be auto, released or low\n"); return 2; }
  if (optSelfCheck != "auto" && optSelfCheck != "strict" && optSelfCheck != "warn" && optSelfCheck != "off") { fprintf(stderr, "--selfcheck / FSR4NPUD_SELFCHECK must be auto, strict, warn or off\n"); return 2; }
  if (optPowerLive == "off" || optPowerLive == "0") optPowerLive.clear();
  if (!optPowerLive.empty() && optPowerLive[0] != '/') { fprintf(stderr, "--power-live / FSR4NPUD_POWER_LIVE must be an absolute path or off\n"); return 2; }
  if (optDiagDir == "off" || optDiagDir == "0") optDiagDir.clear();
  if (optPowerModeFile.empty()) {
    if (!optDiagDir.empty()) optPowerModeFile = optDiagDir + "/power_mode";
    else if (const char* xdg = getenv("XDG_RUNTIME_DIR"); xdg && *xdg == '/') optPowerModeFile = string(xdg) + "/vela-npu/power_mode";
  }
  if (optPowerStatsJobs < 0) optPowerStatsJobs = 0;   // default off (avoids 2s sysfs battery polls unless explicitly requested)
  gPS0 = gPS = powerDefaults();   // NPUPWR: the start values = the package-15 vote of --power-corner
  if (!optPowerPreset.empty()) {
    PowerSet ps; string err = parsePower("preset=" + optPowerPreset, gPS0, ps);
    if (!err.empty()) { fprintf(stderr, "--power-preset / VELA_NPU_POWER_MODE: %s\n", err.c_str()); return 2; }
    gPS0 = gPS = ps;
  }
  gPowerModeName = inferPowerModeName(gPS);
  govReset();
  gMemfd = optAlloc == "memfd";
#ifdef __ANDROID__
  gAllocAhb = optAlloc == "ahb";
#endif
  if (optExecHardMs < optExecTimeoutMs) optExecHardMs = optExecTimeoutMs;
  allowUid.push_back(getuid()); if (getenv("SUDO_UID")) allowUid.push_back((uid_t)atoi(getenv("SUDO_UID")));
#ifndef FSR4NPUD_AS_LIBRARY
  struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = onSig; sigaction(SIGTERM, &sa, nullptr); sigaction(SIGINT, &sa, nullptr); sigaction(SIGALRM, &sa, nullptr);
  signal(SIGPIPE, SIG_IGN);
#ifndef __ANDROID__
  { struct sigaction cs; memset(&cs, 0, sizeof cs); cs.sa_flags = SA_SIGINFO | SA_RESETHAND;   // crash backtrace: print it on a fatal signal, then exit 139
    cs.sa_sigaction = [](int sg, siginfo_t* si, void*) { char b[128]; int n = snprintf(b, sizeof b, "CRASH fsr4npud signal %d fault addr %p backtrace:\n", sg, si->si_addr); if (write(2, b, n) < 0) {}
      void* bt[48]; int m = backtrace(bt, 48); backtrace_symbols_fd(bt, m, 2); _exit(139); };
    sigaction(SIGSEGV, &cs, nullptr); sigaction(SIGBUS, &cs, nullptr); sigaction(SIGABRT, &cs, nullptr); }
#endif
  if (optMaxSec > 0) alarm((unsigned)optMaxSec);
#else
  const double deadline = optMaxSec > 0 ? T0 + 1000.0 * optMaxSec : 0;
#endif
  isQnn = optBackend == "qnn";
  if (!isQnn && optBackend != "stub") { fprintf(stderr, "backend must be stub or qnn\n"); return 2; }
  if (optExecTimeoutMs > 0 || optPowerStatsJobs > 0) resources.watchdog = std::thread([] {
    demoteToSchedOther();   // never run watchdog at RT SCHED_FIFO priority
    uint64_t fired = 0;
    int batTick = 8;
    for (;;) {
      {
        std::unique_lock<std::mutex> wl(gWdMu);
        const bool busy = gWdActive.load(std::memory_order_acquire) ||
                          gHasClients.load(std::memory_order_relaxed) > 0 ||
                          gExecStart.load(std::memory_order_relaxed) > 0.0 ||
                          gLoadStart.load(std::memory_order_relaxed) > 0.0;
        if (!busy) {
          gWdCv.wait(wl, [] {
            return gWdQuit || gWdActive.load(std::memory_order_acquire) ||
                   gHasClients.load(std::memory_order_relaxed) > 0 ||
                   gExecStart.load(std::memory_order_relaxed) > 0.0 ||
                   gLoadStart.load(std::memory_order_relaxed) > 0.0;
          });
        } else {
          if (!gWdQuit) gWdCv.wait_for(wl, std::chrono::milliseconds(250));
        }
        if (gWdQuit) return;
      }
      if (optPowerStatsJobs > 0) {
        if (gHasClients.load(std::memory_order_relaxed) > 0) {
          if (++batTick >= 8) { batTick = 0; gCachedBatW.store(readBatteryWatts(), std::memory_order_relaxed); }
        } else {
          batTick = 8;
        }
      }
      if (optExecTimeoutMs <= 0) continue;
      { double l0 = gLoadStart.load(std::memory_order_acquire); if (l0 > 0 && now_ms() - l0 >= optLoadHardMs && gLoadStart.load(std::memory_order_acquire) == l0) { logf("FAIL a context load or free hung for > %d ms (HTP/DSP session wedged): exiting 75 so systemd restarts a fresh session", optLoadHardMs); diagSetLastErr("context load hung >" + to_string(optLoadHardMs) + "ms"); diagFlushLog(true); sdNotify("STATUS=FAIL context load hung, restarting"); _exit(75); } }
      uint64_t id = gExecId.load(std::memory_order_acquire); double s0 = gExecStart.load(std::memory_order_acquire); if (s0 <= 0 || id != gExecId.load(std::memory_order_acquire)) continue; double el = now_ms() - s0;
      if (el >= optExecTimeoutMs && fired != id) { fired = id; gExecTimedOutId = id;
        logf("WARN execute running > %d ms: client told E_TIMEOUT (falls back); restart only if still stuck at %d ms", optExecTimeoutMs, optExecHardMs);
        diagFlushLog(true);
        fsr4npu_msg m; memset(&m, 0, sizeof m); m.magic = FSR4NPU_MAGIC; m.version = FSR4NPU_VERSION; m.type = M_ERROR; m.status = E_TIMEOUT; m.seq = gExecSeq;
        snprintf(m.text, sizeof m.text, "NPU execute slower than %d ms", optExecTimeoutMs);
        { std::lock_guard<std::mutex> nl(gExecNotifyMu);
          if (gExecId.load(std::memory_order_acquire) == id && gExecStart.load(std::memory_order_acquire) > 0.0) {
            int so = gExecSock.load(std::memory_order_relaxed), dn = gExecDone.load(std::memory_order_relaxed);
            if (so >= 0 && send(so, &m, sizeof m, MSG_NOSIGNAL | MSG_DONTWAIT) < 0) {}
            if (dn >= 0) { uint64_t v = 2 + (uint64_t)(-E_TIMEOUT); if (write(dn, &v, 8) < 0) {} }
          }
        }
        sdNotify("STATUS=WARN execute slow"); }
      if (el >= optExecHardMs && gExecId.load(std::memory_order_acquire) == id &&
          gExecStart.load(std::memory_order_acquire) == s0
#ifdef FSR4NPUD_AS_LIBRARY
          && isQnn
#endif
      ) { logf("FAIL execute hung for > %d ms (HTP/DSP session wedged): exiting 75 so systemd restarts a fresh session", optExecHardMs);
        diagSetLastErr("execute hung >" + to_string(optExecHardMs) + "ms"); diagFlushLog(true);
        sdNotify("STATUS=FAIL execute hung, restarting"); _exit(75); } } });
  if (!optGraphs.empty()) { size_t a = 0; while (a <= optGraphs.size()) { size_t b = optGraphs.find(',', a); if (b == string::npos) b = optGraphs.size(); string n = optGraphs.substr(a, b - a); a = b + 1; if (n.empty()) continue;
      Graph* g = new Graph(); g->sock = optSocketPrefix + n; g->path = optGraphDir + "/" + n + ".bin"; g->key = n; g->name = n; graphs.push_back(g); }
    if (graphs.empty()) { fprintf(stderr, "--graphs is empty\n"); return 2; } }
  else { Graph* g = new Graph(); g->sock = optName; g->path = optCtx; g->key = "ctx"; g->keep = true; graphs.push_back(g); }
  const bool oneGraph = graphs[0]->keep;
  if (getenv("NOTIFY_SOCKET")) sdNotify(isQnn ? "STATUS=opening the QNN backend" : "STATUS=stub backend");
  if (isQnn) { if (qnnOpen()) allocDecide(); else { logf("FAIL qnn init (is cdsprpcd.service or vela-npu-listener.service running?)"); diagSetLastErr("qnn init failed"); diagFlushLog(true); diagWriteStatus(true); sdNotify("STATUS=FAIL qnn init"); return 3; } }
#ifdef __ANDROID__
  if (!isQnn && optAlloc == "auto") {
    const int heap = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (heap >= 0) close(heap);
    else gAllocAhb = heapUnavailable(errno);
  }
  if (gAllocAhb && !ahbGetHandle()) {
    logf("FAIL allocator ahb: AHardwareBuffer_getNativeHandle unavailable");
    return 3;
  }
#endif
  if (optAutoChipDir && !oneGraph) {
    const int arch = effectiveHtpArch();
    const char* sub = (arch == 79) ? "v79" : (arch == 81) ? "v81" : nullptr;
    if (sub) {
      int mapped = 0, kept = 0;
      for (Graph* g : graphs) {
        if (strncmp(g->key.c_str(), "anf", 3) == 0) { kept++; continue; }
        const string cp = optGraphDir + "/" + sub + "/" + g->key + ".bin";
        if (access(cp.c_str(), R_OK) == 0) { g->path = cp; mapped++; }
        else kept++;
      }
      logf("auto-chip-dir: HTP v%d -> %s/%s/ (%d graph(s) mapped, %d kept on base dir)", arch, optGraphDir.c_str(), sub, mapped, kept);
    } else {
      logf("auto-chip-dir: HTP v%d -> base dir %s/ (no chip subdir override)", arch, optGraphDir.c_str());
    }
  }
  if (optWpackDir.empty() && !oneGraph && !optGraphDir.empty()) {
    const string gp = optGraphDir + "/packs";
    if (access((gp + "/fsr4.wpack").c_str(), R_OK) == 0) {
      optWpackDir = gp;
    } else {
      const size_t sl = optGraphDir.rfind('/');
      if (sl != string::npos) {
        const string dp = (sl == 0 ? "" : optGraphDir.substr(0, sl)) + "/packs";
        if (access((dp + "/fsr4.wpack").c_str(), R_OK) == 0) optWpackDir = dp;
      }
    }
  }
  if (!optWpackDir.empty() && !oneGraph) {
    if (optCacheDir.empty()) {
      if (const char* xdg = getenv("XDG_CACHE_HOME"); xdg && *xdg == '/') optCacheDir = string(xdg) + "/vela/npu";
      else if (const char* hm = getenv("HOME"); hm && *hm == '/') optCacheDir = string(hm) + "/.cache/vela/npu";
      else optCacheDir = "/var/cache/vela-npu";
    }
    if (optCompilerBin.empty()) {
      char exe[512]{};
      ssize_t el = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
      if (el > 0) {
        string ep(exe, (size_t)el);
        size_t sl = ep.rfind('/');
        optCompilerBin = (sl == string::npos ? "." : ep.substr(0, sl)) + "/vela-npu-compile";
      } else {
        optCompilerBin = "vela-npu-compile";
      }
    }
    gWpackMap.clear();
    if (scanVwp2Dir(optWpackDir, gWpackMap)) {
      int backed = 0;
      for (Graph* g : graphs) {
        if (access(g->path.c_str(), R_OK) == 0) continue;
        const string canon = resolveGraphAlias(g->key);
        auto it = gWpackMap.find(canon);
        if (it == gWpackMap.end()) continue;
        const Vwp2EntryInfo& info = it->second;
        g->fromWpack = true;
        g->wpackPath = info.wpackPath;
        g->wpackEntry = canon;
        g->wpackTag = info.cacheTag;
        g->ng = (int)info.numSubgraphs;
        g->nt = info.nt;
        memcpy(g->bytes, info.bytes, sizeof g->bytes);
        g->name = info.graphName;
        g->infoReady = true;
        g->path = cacheBinPath(g, false);
        backed++;
      }
      logf("wpack: indexed %zu entries from %s (%d graph(s) backed by on-device compile cache %s)",
           gWpackMap.size(), optWpackDir.c_str(), backed, cacheDirForMode(false).c_str());
    } else {
      logf("WARN wpack: no valid .wpack files found in %s", optWpackDir.c_str());
    }
  }
  if (gStop) return 0;
  if (!oneGraph) { const int gr = graphSetChoose(); if (gr) { logf("fsr4npud exit %d", gr); diagSetLastErr("self-check exit " + to_string(gr)); diagFlushLog(true); diagWriteStatus(true); return gr; } }   // package 16: before any socket is bound
  {
#ifdef FSR4NPUD_AS_LIBRARY
    std::lock_guard<std::mutex> lock(gControlMu);
    if (gStop.load()) return 0;
#endif
    gWakeFd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  }
  if (gWakeFd < 0) { logf("FAIL eventfd: %s", strerror(errno)); return 1; }
#if defined(__ANDROID__) && !defined(FSR4NPUD_AS_LIBRARY)
  gSignalWakeFd = gWakeFd;
#endif
  if (oneGraph) {   // one graph: loaded before READY, a failure ends the process, as always
    Graph* g = graphs[0]; Result r; r.g = g; double t0 = now_ms(); if (!contextLoad(&r)) { parsedFree(r.p); logf("FAIL qnn init (is cdsprpcd.service or vela-npu-listener.service running?)"); diagSetLastErr("oneGraph contextLoad failed"); diagFlushLog(true); diagWriteStatus(true); sdNotify("STATUS=FAIL qnn init"); return 3; }
    loadedApply(g, &r); logf("context loaded %.1f ms", now_ms() - t0); if (!gAllocReady) allocVkTest(g); }
  int bound = 0;
  for (Graph* g : graphs) { int ls = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0); sockaddr_un a{}; a.sun_family = AF_UNIX;
    if (g->sock.size() >= sizeof a.sun_path - 1) { logf("FAIL socket name too long: %s", g->sock.c_str()); if (ls >= 0) close(ls); return 2; } memcpy(a.sun_path + 1, g->sock.data(), g->sock.size());
    if (::bind(ls, (sockaddr*)&a, (socklen_t)(offsetof(sockaddr_un, sun_path) + 1 + g->sock.size())) < 0) { logf("%s bind @%s: %s (another fsr4npud running?)", oneGraph ? "FAIL" : "SKIP", g->sock.c_str(), strerror(errno)); close(ls); continue; }
    if (listen(ls, 8) < 0) { logf("FAIL listen @%s: %s", g->sock.c_str(), strerror(errno)); close(ls); continue; }
    g->ls = ls; bound++; }
  if (!bound) { logf("FAIL no socket could be bound"); diagSetLastErr("no socket bound"); diagFlushLog(true); return 4; }
  { string bs; if (oneGraph) for (uint32_t k = 0; k < graphs[0]->nt; k++) bs += (k ? "," : "") + to_string(graphs[0]->bytes[k]);
    logf("fsr4npud READY name=@%s sockets=%d backend=%s graph=%s tensors=%u bytes=%s max-loaded=%d alloc=%s diag=%s pid=%d uid=%u", graphs[0]->sock.c_str(), bound, optBackend.c_str(), oneGraph ? graphs[0]->name.c_str() : "on demand", graphs[0]->nt, bs.c_str(), optMaxLoaded, isQnn ? gAllocName.c_str() : stubAllocName(), optDiagDir.empty() ? "off" : optDiagDir.c_str(), (int)getpid(), (unsigned)getuid()); }
  sdNotify("READY=1"); statusLine();
  logf("power_live: control file %s (mode file %s), event-driven inotify; window stats every %d executes; start values %s", optPowerLive.empty() ? "off" : optPowerLive.c_str(), optPowerModeFile.empty() ? "off" : optPowerModeFile.c_str(), optPowerStatsJobs, psDesc(gPS0).c_str());
  if (optGov && !gPS0.gov) logf("power_gov OFF: --power-corner dcvs has no corner to steer");
  if (!optGov) logf("power_gov OFF: FSR4NPUD_POWER_GOV=0, the core corner stays at %s 0x%X (the vote of package 15)", cName(gPS0.core), gPS0.core);
  govLogCfg("start values");
  powerLiveCheck(true);
  diagFlushLog(true);
  diagWriteStatus(true);
  resources.loader = std::thread(loaderMain);
  if (!oneGraph) for (Graph* g : graphs) if (g->ls >= 0 && !g->infoReady) post(J_INFO, g);   // the sizes for HELLO and ALLOC, before the first client asks; a missing file shows in the log now
  gEpFd = epoll_create1(EPOLL_CLOEXEC);
  if (gEpFd < 0) { logf("FAIL epoll_create1: %s", strerror(errno)); return 1; }
  for (size_t gi = 0; gi < graphs.size(); gi++) if (graphs[gi]->ls >= 0) {
    epoll_event ev{}; ev.events = EPOLLIN; ev.data.u64 = epTag(EP_LISTEN, gi);
    if (epoll_ctl(gEpFd, EPOLL_CTL_ADD, graphs[gi]->ls, &ev) < 0) { logf("FAIL epoll_ctl listen %s: %s", graphs[gi]->sock.c_str(), strerror(errno)); return 1; }
  }
  { epoll_event ev{}; ev.events = EPOLLIN; ev.data.u64 = epTag(EP_WAKE, 0);
    if (epoll_ctl(gEpFd, EPOLL_CTL_ADD, gWakeFd, &ev) < 0) { logf("FAIL epoll_ctl wakefd: %s", strerror(errno)); return 1; } }
  // Event-driven inotify on power_live and power_mode parent directories -> 0 Hz idle wakeups!
  int& gInotifyFd = resources.inotifyFd;
  bool inotifyOk = false;
  if (!optPowerLive.empty() || !optPowerModeFile.empty()) {
    gInotifyFd = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    if (gInotifyFd >= 0) {
      auto watchParent = [&](const string& p) -> bool {
        if (p.empty()) return true;
        size_t sl = p.rfind('/');
        string dir = (sl == string::npos) ? "." : (sl == 0 ? "/" : p.substr(0, sl));
        return inotify_add_watch(gInotifyFd, dir.c_str(), IN_CLOSE_WRITE | IN_MOVED_TO | IN_CREATE | IN_DELETE | IN_ATTRIB | IN_MODIFY) >= 0;
      };
      bool w1 = watchParent(optPowerLive);
      bool w2 = watchParent(optPowerModeFile);
      if (w1 || w2) {
        epoll_event ev{}; ev.events = EPOLLIN; ev.data.u64 = epTag(EP_INOTIFY, 0);
        if (epoll_ctl(gEpFd, EPOLL_CTL_ADD, gInotifyFd, &ev) == 0) inotifyOk = w1 && w2;
      }
      if (!w1 && !w2) { close(gInotifyFd); gInotifyFd = -1; }
    }
  }
#ifdef FSR4NPUD_AS_LIBRARY
  {
    std::lock_guard<std::mutex> lock(gControlMu);
    if (!gStop.load()) gListeningSockets.store(bound);
  }
  applyLibraryPreset();  // requests queued while starting, before eventfd existed
#endif
  auto findClient = [](int id) -> Client* { for (Client* c : clients) if (c->id == id) return c; return nullptr; };
  epoll_event evs[64];
  while (!gStop) {
    for (Client* c : clients) epSyncClient(c);
    const double tn0 = now_ms();
    int to = -1;   // 0 Hz idle: sleep indefinitely when no timers are pending!
    auto clampTo = [&](int ms) { if (ms < 0) ms = 0; to = (to < 0) ? ms : min(to, ms); };
#ifdef FSR4NPUD_AS_LIBRARY
    if (deadline > 0) {
      if (tn0 >= deadline) break;
      clampTo((int)min<double>(INT_MAX, deadline - tn0 + 1));
    }
#endif
    if (gVoted && clients.empty()) {
      clampTo((int)(gIdleSince + optPowerGraceMs - tn0) + 1);
    } else if (gVoted && !clients.empty()) {
      clampTo((int)(gLastJobDoneMs + kConnIdleVoteMs - tn0) + 1);
    }
    for (Graph* g : graphs) {
      if (g->st == Graph::LOADED && g->pins == 0 && !g->keep) {
        clampTo((int)(g->lastUse + optGraphIdleMs - tn0) + 1);
      }
    }
    if (!inotifyOk && (!optPowerLive.empty() || !optPowerModeFile.empty())) clampTo(1000);
    int nEv = epoll_wait(gEpFd, evs, 64, to); if (nEv < 0) { if (errno == EINTR) continue; logf("epoll_wait: %s", strerror(errno)); gExitCode = 1; break; }
    if (gStop) break;
    bool inotifyFired = false;
    for (int ei = 0; ei < nEv; ei++) {
      if ((EpKind)(evs[ei].data.u64 >> 56) == EP_INOTIFY) { inotifyFired = true; break; }
    }
    if (inotifyFired && gInotifyFd >= 0) {
      alignas(inotify_event) char ibuf[4096];
      const string liveBase = pathBasename(optPowerLive);
      const string modeBase = pathBasename(optPowerModeFile);
      bool matched = false;
      for (;;) {
        ssize_t nr = read(gInotifyFd, ibuf, sizeof ibuf);
        if (nr <= 0) break;
        for (ssize_t off = 0; off < nr; ) {
          const auto* ie = reinterpret_cast<const inotify_event*>(ibuf + off);
          if (ie->len > 0) {
            const char* nm = ie->name;
            if ((!liveBase.empty() && liveBase == nm) || (!modeBase.empty() && modeBase == nm)) matched = true;
          }
          off += (ssize_t)(sizeof(inotify_event) + ie->len);
        }
      }
      if (matched) powerLiveCheck(true);
    } else if (!inotifyOk) {
      powerLiveCheck(false);
    }
    {
      const double tn1 = now_ms();
      if (gVoted && clients.empty() && tn1 - gIdleSince >= optPowerGraceMs) {
        powerVote(false, "no client");
        diagFlushLog(true); diagWriteStatus(true);
      } else if (gVoted && !clients.empty() && gExecStart.load(std::memory_order_relaxed) == 0.0 &&
                 gLoadStart.load(std::memory_order_relaxed) == 0.0 && (tn1 - gLastJobDoneMs) >= kConnIdleVoteMs) {
        powerVote(false, "connected idle >3s");
        diagFlushLog(true); diagWriteStatus(true);
      }
    }
    bool wakeFired = false;
    for (int ei = 0; ei < nEv; ei++) {
      const uint64_t tag = evs[ei].data.u64;
      const EpKind kind = (EpKind)(tag >> 56);
      if (kind == EP_WAKE) {
        wakeFired = true;
#ifdef FSR4NPUD_AS_LIBRARY
        // Drain first so a concurrent request cannot lose its notification.
        uint64_t v;
        if (read(gWakeFd, &v, sizeof v) < 0) {}
        applyLibraryPreset();
#endif
        continue;
      }
      if (kind == EP_INOTIFY) continue;
      if (kind != EP_LISTEN || !(evs[ei].events & EPOLLIN)) continue;
      Graph* g = graphs[(size_t)(tag & 0x00ffffffffffffffULL)];
      int s = accept4(g->ls, nullptr, nullptr, SOCK_CLOEXEC);
      if (s >= 0) { ucred cr{}; socklen_t cl = sizeof cr; getsockopt(s, SOL_SOCKET, SO_PEERCRED, &cr, &cl);
        Client* c = new Client(); c->g = g; g->pins++; c->quiet = g->st == Graph::FAILED && now_ms() < g->retryAt; c->sock = s; c->uid = cr.uid; c->pid = cr.pid; c->id = ++clientSeq; c->tConn = now_ms();
        for (int k = 0; k < FSR4NPU_MAXT; k++) { c->fds[k] = -1; c->map[k] = nullptr; c->mh[k] = nullptr; c->regDma[k] = false; }
        clients.push_back(c);
        gHasClients.store((int)clients.size(), std::memory_order_relaxed);
        wdWake(true);
        bool okUid = find(allowUid.begin(), allowUid.end(), cr.uid) != allowUid.end() || cr.uid == 0 || find(allowGid.begin(), allowGid.end(), cr.gid) != allowGid.end();
        if (!c->quiet) logf("client %d connected to @%s pid %d uid %u%s", c->id, g->sock.c_str(), (int)cr.pid, (unsigned)cr.uid, okUid ? "" : " (uid not allowed)");
        if (!okUid) { sendErr(c, E_PERM, 0, "uid not allowed"); dropClient(c, "uid not allowed"); clientsDone--; }
        else if (g->pins > optMaxClients) { sendErr(c, E_BUSY, 0, "too many clients"); dropClient(c, "busy"); clientsDone--; }
        else { if (!c->quiet) { gLastJobDoneMs = now_ms(); if (isQnn && !gVoted) { char w[48]; snprintf(w, sizeof w, "client %d connected", c->id); powerVote(true, w); } graphWanted(g); diagFlushLog(true); diagWriteStatus(true); } epSyncClient(c); } }   // the vote first: the load runs at the top corner
    }
    // Priority dispatch: run upscaler clients (nf4*, anf*, cunny*, qsr_*, sesr_*) BEFORE async FrameGen (mlfi_*, rife*);
    // after 1 FrameGen job with >1 clients, break back to epoll_wait() so any freshly arrived upscaler kick always preempts!
    bool ranFg = false;
    for (int prio = 0; prio < 2 && !ranFg; prio++) {
      for (int ei = 0; ei < nEv; ei++) {
        const uint64_t tag = evs[ei].data.u64;
        const EpKind kind = (EpKind)(tag >> 56);
        if (kind != EP_SOCK && kind != EP_KICK) continue;
        Client* c = findClient((int)(uint32_t)(tag & 0xffffffffULL));
        if (!c) continue;
        const bool isFg = isFgName(c->g->name);
        if ((prio == 0) == isFg) continue;
        if (kind == EP_KICK) {
          if (evs[ei].events & EPOLLIN) {
            onKick(c);
            if (isFg && clients.size() > 1) { ranFg = true; break; }
          }
          continue;
        }
        if (evs[ei].events & EPOLLIN) {
          handleMsg(c);
          if (isFg && clients.size() > 1) { ranFg = true; break; }
        } else if (evs[ei].events & (EPOLLHUP | EPOLLERR)) dropClient(c, "socket closed (client died?)");
      }
    }
    if (wakeFired) {
#ifndef FSR4NPUD_AS_LIBRARY
      uint64_t v; if (read(gWakeFd, &v, sizeof v) < 0) {}
#endif
      resultsApply();
    }
    { double tn = now_ms(); for (Graph* g : graphs) if (g->st == Graph::LOADED && g->pins == 0 && !g->keep && tn - g->lastUse >= optGraphIdleMs) startUnload(g, "idle"); }
    if (optExitAfter > 0 && clientsDone >= optExitAfter) { logf("served %d clients, exiting", clientsDone); break; }
  }
#ifdef FSR4NPUD_AS_LIBRARY
  if (gStop) logf("stop requested");
#else
  if (gStop) logf("stop signal");
#endif
  sdNotify("STOPPING=1"); winFlush("daemon exit");
  resources.shutdown();
  logf("fsr4npud exit %d", gExitCode);
  diagFlushLog(true);
  diagWriteStatus(true);
  return gExitCode;
}

#ifdef FSR4NPUD_AS_LIBRARY
// Reset per-run values only after the previous run has joined its workers.
static void resetRunState() {
  optDiagDir.clear(); optPowerModeFile.clear(); optPowerLive.clear();
  optName = FSR4NPU_DEFAULT_NAME; optBackend = "stub"; optCtx.clear();
  optStubBytes = 8294400;
  optStubNout = 1; optStubDelayUs = optStubLoadMs = optExitAfter = optMaxSec = optQnnLog = 0;
  optMaxClients = 4; allowUid.clear(); allowGid.clear();
  optGraphs.clear(); optGraphDir.clear(); optSocketPrefix = "fsr4npud_";
  optMaxLoaded = 3; optMaxGraphs = 0; optGraphIdleMs = 120000;
  optGraphRetryMs = 10000; optLoadHardMs = 20000; optAutoChipDir = false;
  optWpackDir.clear(); optCacheDir.clear(); optCompilerBin.clear(); optCompileTimeoutMs = 30000;
  gWpackMap.clear(); gUseLow4 = false;
  optAlloc = "auto"; gAllocVk = gMemfd = false; gAllocReady = true; gAllocName = "?";
  optExecTimeoutMs = 2000; optExecHardMs = 10000; gExitCode = 0;
  optPowerGraceMs = 2000; gVoted = false; gIdleSince = gLastJobDoneMs = 0;
  optPowerCorner = "turbo"; gCornerVal = DCVS_VOLTAGE_VCORNER_TURBO; gCornerDcvs = false;
  gPS = {}; gPS0 = {}; gPSFile = gPSRcKnown = gHmxVoted = false; gPSGen = 0;
  optPowerStatsJobs = -1; optGov = 1; optGovDownUs = 500; optGovUpUs = 150;
  optGovQ = 25; optGovRails = 1; optGovFloorUs = 0; optGovMin = DCVS_VOLTAGE_VCORNER_SVS;
  optPowerSleep = 1; optPowerSleepLat = 1000; optHmxSleepUs = 0; optGovLog = 0;
  optGovFloorPct = 40; optGovWinJobs = 20; optGovWinMs = 500; optGovDownWins = 4;
  gGov = {}; gGovLoggedActive = -1; gGovLastMode = UINT32_MAX; gStubPct = kStubPct;
  gWinEx.clear(); gWinSvc.clear(); gWinT0 = 0; gWinN = 0; gCachedBatW = -1.0;
  gDiagRing.clear(); gDiagRingBytes = 0; gDiagLastLogFlushMs = gDiagLastStatusMs = 0;
  gDiagLastErr.clear(); gConsecQnnErr = 0; gTotalJobs = gTotalErrors = gSoftTotal = 0;
  gPowerModeName = "auto"; gSoftN = 0; std::fill_n(gSoftT, 3, -1e18);
  gExecId = gExecTimedOutId = 0; gExecSeq = 0; gExecStart = gLoadStart = 0.0;
  gExecSock = gExecDone = -1; gHasClients = 0; gWdActive = false; gWdQuit = false;
  isQnn = false; optLoadConc = true; gHtpArch = 0; gShareResSupport = 1;
  gHmxV2Auto = gHmxV2ProbedOk = gExtrasProbed = false;
  gOptRpcLatOk = gOptAdaptPollOk = gOptAdaptNeedsRpcPoll = gOptHmxTmoOk = true;
  gLastRpcLat = gLastAdaptPoll = gLastHmxTmo = UINT32_MAX;
  gLiveNext = 0; gLiveHad = gLiveAbsentLogged = gModeHad = false;
  gLiveSig = {}; gModeSig = {};
  clientSeq = clientsDone = 0; gExiting = gJobQuit = false;
  gDelayUs = dtHash = gStInv = gCivacThreads = -1; gPhaseBad = gSelfCheckRuns = 0;
  optGraphSet = optSelfCheck = "auto"; gSetTxt = "released (no self-check)";
}

int fsr4npud_run_main(int argc, char** argv) {
  if (argc < 1 || !argv) return 2;
  for (int i = 0; i < argc; ++i) if (!argv[i]) return 2;
  {
    std::lock_guard<std::mutex> lock(gControlMu);
    if (gRunning) return -EBUSY;
    gRunning = true;
    gStop.store(false);
    gPendingPreset = nullptr;
  }
  int rc = 1;
#if defined(__cpp_exceptions)
  try {
#endif
    resetRunState();
    rc = daemonMain(argc, argv);
#if defined(__cpp_exceptions)
  } catch (const std::exception& e) {
    logf("FAIL embedded daemon: %s", e.what());
  }
#endif
  {
    std::lock_guard<std::mutex> lock(gControlMu);
    gRunning = false;
  }
  return rc;
}
#endif

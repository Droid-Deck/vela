// SPDX-License-Identifier: GPL-3.0-or-later WITH AdditionRef-Vela-Qualcomm-QNN-linking-exception
#ifndef FSR4NPUD_LIB_H
#define FSR4NPUD_LIB_H

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__)
#define FSR4NPUD_API __attribute__((visibility("default")))
#else
#define FSR4NPUD_API
#endif

// Blocking daemon entry point. Run one instance per process at a time.
// Returns a daemon exit code, or -EBUSY if a run is already active.
FSR4NPUD_API int fsr4npud_run_main(int argc, char** argv);
// Request shutdown from another thread. Join the run thread before unloading the library.
FSR4NPUD_API void fsr4npud_request_stop(void);
// Queue "auto", "eco" or "perf" for the daemon thread (latest request wins).
// Returns 0 on acceptance, -EINVAL for another value, or -ESHUTDOWN if inactive.
FSR4NPUD_API int fsr4npud_set_power_preset(const char* preset);
FSR4NPUD_API int fsr4npud_is_listening(void);
FSR4NPUD_API int fsr4npud_listening_sockets(void);

#undef FSR4NPUD_API

#ifdef __cplusplus
}
#endif

#endif

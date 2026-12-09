// SPDX-License-Identifier: GPL-3.0-or-later WITH AdditionRef-Vela-Qualcomm-QNN-linking-exception
#include "../fsr4npud_lib.h"

_Static_assert(_Generic(&fsr4npud_run_main, int (*)(int, char**): 1, default: 0), "run_main");
_Static_assert(_Generic(&fsr4npud_request_stop, void (*)(void): 1, default: 0), "request_stop");
_Static_assert(_Generic(&fsr4npud_set_power_preset, int (*)(const char*): 1, default: 0), "set_power_preset");
_Static_assert(_Generic(&fsr4npud_is_listening, int (*)(void): 1, default: 0), "is_listening");
_Static_assert(_Generic(&fsr4npud_listening_sockets, int (*)(void): 1, default: 0), "listening_sockets");

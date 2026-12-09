// SPDX-License-Identifier: GPL-3.0-or-later WITH AdditionRef-Vela-Qualcomm-QNN-linking-exception
#include "../qnn_abi_minimal.h"
#include "../fsr4npud_options.h"

#include <cassert>

int main() {
    assert(!kAndroidBuild);
    for (const char* name : {"auto", "rpcmem", "vk", "memfd"}) {
        assert(validAlloc(name, false));
        assert(validAlloc(name, true));
    }
    assert(!validAlloc("ahb", false));
    assert(validAlloc("ahb", true));
    assert(!validAlloc("unknown", true));
    assert(heapUnavailable(EACCES));
    assert(heapUnavailable(ENOENT));
    assert(!heapUnavailable(EMFILE));

    const PowerSet defaults{};
    PowerSet power{};
    assert(parsePower("preset=auto", defaults, power).empty());
    assert(power.gov && power.govAuto && power.sleep && power.govRails);
    assert(power.core == DCVS_VOLTAGE_VCORNER_TURBO);
    assert(power.govMin == DCVS_VOLTAGE_VCORNER_SVS);
    assert(parsePower("preset=eco", defaults, power).empty());
    assert(power.gov && !power.govAuto && power.govDown == 300);
    assert(parsePower("preset=perf", defaults, power).empty());
    assert(!power.gov && !power.sleep);
    assert(power.bus == DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER);
    assert(parsePower("# manual settings\ncore=nom hmx=tur_l2 hmxperf=low", defaults, power).empty());
    assert(power.core == DCVS_VOLTAGE_VCORNER_NOM && power.coreMin == power.core);
    assert(power.hmx == DCVS_EXP_VCORNER_TUR_L2 && power.hmxLow);
    assert(!parsePower("preset=unknown", defaults, power).empty());
    assert(!parsePower("preset=eco preset=perf", defaults, power).empty());
    assert(!parsePower("bus=svs busmin=turbo", defaults, power).empty());
}

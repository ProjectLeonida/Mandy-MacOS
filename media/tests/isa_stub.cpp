#include <gta6rt/isa.h>

extern "C" gta6rt_status gta6rt_isa_call_guest(gta6rt_gva, const gta6rt_guest_args*, gta6rt_guest_ret*) {
    return GTA6RT_E_UNSUPPORTED;
}

#pragma once

#include <cstdio>
#include <cstdlib>

namespace pico {

struct Peak {
    int hist      = 0;
    int expand    = 0;
    int tile      = 0;
    int threshold = 0;
    int groups    = 0;
};

inline thread_local Peak peak_cfg;

inline void update_peak() {
    static const Peak def_cfg = []() {
        Peak d{};
        const char* st = std::getenv("PICO_PP_STAGE");
        const int pp_stage = (st && *st) ? std::atoi(st) : 0;
        const char* ex = std::getenv("PICO_PREFILL_EXPAND");
        const bool want_expand = (ex && *ex) ? (std::atoi(ex) != 0) : (pp_stage == 1 || pp_stage == 2);
        if (want_expand) {
            d.hist      = 1;
            d.expand    = 1;
            d.tile      = 0;
            d.threshold = 64;
            d.groups    = 0;
        }
        return d;
    }();
    peak_cfg = def_cfg;
}

void reset_down_cache();
void reset_moe_expand_cache();
void reset_qsa_expand_cache();

inline void reset_prefill_expand_caches() {
    reset_down_cache();
    reset_moe_expand_cache();
    reset_qsa_expand_cache();
}

} // namespace pico

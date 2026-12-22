#pragma once

#include "engine.cuh"

#include <functional>
#include <vector>

namespace pico {

int  pp_active_stage();
int  pp_active_split_layer();
double pp_live_prefill_tps(bool active);
double pp_live_decode_tps(bool active);

struct PdBench {
    static void serve_stage1(Engine& e);
    static void init_session(Engine& e, Engine::ActiveSession& r, int sid);
    static void pump(Engine& e,
                     std::vector<Engine::ActiveSession*>& p,
                     std::vector<Engine::ActiveSession*>& d,
                     std::function<void()> tick,
                     std::function<bool()> pause);
};

} // namespace pico

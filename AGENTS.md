# pico-thor-qwen4 — Agent Engineering & Cross-Repo Parity Rules

## Mandatory Cross-Repo Protocol & Web Console Parity (`tu95/pico-thor-qwen4` <-> `tu95/sparking`)

Whenever you add, modify, or fix any HTTP/SSE Agent protocol, header handling, error envelope, SGLang operational endpoint, API password management endpoint, or built-in Web Console / Benchmark feature in **`tu95/pico-thor-qwen4`**, you **MUST keep it 1:1 synchronized** with **`https://github.com/tu95/sparking`**:

- **`tu95/pico-thor-qwen4` protocol & console surfaces**:
  - `src/http/http_server.cpp` & `src/http/qwen4_chat.cpp`
  - `web/*` & `tests/test_sglang_api.py`
- **`tu95/sparking` corresponding surfaces**:
  - `ds41f-4xgx10-switchless/frontend/src/agents.rs` & `ds41f-4xgx10-switchless/frontend/src/server.rs`
  - `ds41f-4xgx10-switchless/engine/webui/webui_server.cpp` & `ds41f-4xgx10-switchless/web/*`

Both repositories share the same unified port `:8000` single-page console & Agent gateway specification (OpenAI Chat / Completions / Responses, Anthropic Claude Code Messages + `count_tokens` + probes + `safeguards` fallback, SGLang ops, Prometheus `/metrics`, built-in concurrent `/api/bench`, Request Inspector, and live API key management).

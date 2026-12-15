# MIMIC data handling (decision of 15 Nov 2026)

MIMIC-IV-derived cases are processed **only by open-weights models served locally** (vLLM on ORCD). They are never sent
to a hosted API (OpenAI, DeepSeek or any other third-party service). Hosted APIs are used only for datasets without a
data-use restriction (MedCalc-Bench, public).

Enforced in code:
- `run_medcalc_bench_free_text.py` treats a run as restricted when `--dataset` contains "mimic"
  (`is_restricted_dataset_path`) or `BODHI_RESTRICTED_DATA=1`, and stops with an error, before it loads rows, writes a
  file or makes a call, if the provider is not local.
- `refinement.refiner.create_client` repeats the check (`restricted_data=`, combined fail-closed with `BODHI_RESTRICTED_DATA` from the environment or `.env` so `restricted_data=False` cannot override an active flag).
- Local means an IP in an explicit allowlist (127.0.0.0/8, 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16, `::1`, IPv6 ULA
  `fc00::/7`; IPv4-mapped IPv6 is judged as its IPv4), a `localhost` or `.mit.edu` host, a bare cluster node name (RFC 952/1123
  labels of letters, digits and internal "-", e.g. `node4301`, no leading or trailing hyphens) or `huggingface_local`. An IP literal is always judged as an IP, never as a node
  name, so public IPv6, 6to4 (`2002::/16`), Teredo (`2001::/32`), link-local, unspecified, multicast, documentation and
  benchmarking ranges and dotless IPv4 forms (`134744072`, `0x08080808`) are refused; the allowlist does not depend on
  Python's `ipaddress.is_private`, which varies with the interpreter version. OpenAI, DeepSeek, any other host and an
  unset or malformed `OPENAI_COMPATIBLE_BASE_URL` are refused.
- `BODHI_RESTRICTED_DATA` fails closed: any value other than empty, `0`, `false`, `no` or `off` restricts the run, so
  `true`, `yes` or ` 1` are not silently ignored. `.env` files are loaded before the flag is read.
- Each run manifest records `extra.data_policy` = `{restricted_data, endpoint_host, endpoint_allowed}` (hostname only, no
  URL, port, query or credentials), so the data declaration can be checked against the saved runs. Manifests written
  before this change lack the block.
Tests: `tests/test_restricted_data_guard.py` (hosts, including URL tricks) and `tests/test_restricted_data_runner.py`
(runner stops before anything happens; a local fake server answers through the real client; any non-loopback connection
fails the test).

Limits, stated so nobody over-reads the guard: it does not detect MIMIC data copied to a path without "mimic" in its name
unless the job also exports `BODHI_RESTRICTED_DATA=1`; it covers the MedCalc runner and `create_client`, not a script that
builds its own OpenAI client; a proxy configured in the environment is not inspected. The MIMIC job scripts in #223,
#231 and #258 should export `BODHI_RESTRICTED_DATA=1`.

Suggested sentence for the paper's data declaration:
"MIMIC-IV-derived cases were processed exclusively with open-weights models served on institutional infrastructure
(MIT ORCD); no MIMIC-derived text was transmitted to any third-party service."

To verify before submission: the sentence holds for all MIMIC runs (#222, #223, #231, #258 use vLLM on ORCD).

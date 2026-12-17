# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""CPU checks that the A2 suite is internally consistent (no GPU, no weights)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from tests.a2_parity import distance, env, logparse, matrix
from tests.a2_parity.conftest import LLAMA_GRAPHSAFE, PROD_GRAPHSAFE
from tests.a2_parity.server import assert_child_flags, child_flags

HERE = Path(__file__).parent


def test_every_matrix_case_is_recorded_by_some_test():
    src = "".join(
        p.read_text() for p in HERE.glob("test_*.py") if p.name != "test_selfcheck.py"
    )
    recorded = set(re.findall(r'recorder\.add\(\s*"([A-Za-z0-9_.]+)"', src))
    missing = matrix.VLLM_ROWS - recorded
    assert not missing, f"matrix cases with no test: {sorted(missing)}"


def test_every_recorded_case_is_a_vllm_row():
    src = "".join(
        p.read_text() for p in HERE.glob("test_*.py") if p.name != "test_selfcheck.py"
    )
    assert (
        set(re.findall(r'recorder\.add\(\s*"([A-Za-z0-9_.]+)"', src))
        <= matrix.VLLM_ROWS
    )


def test_fingerprint_and_artifact_roundtrip(tmp_path):
    fp = env.fingerprint()
    assert len(fp["git_head"]) == 40 and fp["freeze_count"] > 0
    digest = env.write_artifact(tmp_path, "x.json", {"fp": fp})
    assert digest == env.sha256_file(tmp_path / "x.json")


def test_model_identity_hashes_every_weight_and_config_file(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model-00001.safetensors").write_bytes(b"abc")
    (tmp_path / "notes.txt").write_text("ignored")
    ident = env.model_identity(tmp_path)
    assert set(ident["files"]) == {"config.json", "model-00001.safetensors"}


def test_distance_measures():
    x = np.random.default_rng(0).standard_normal((50, 16)).astype(np.float32)
    assert distance.rel_fro(x, x) == 0.0 and distance.cos_p1(x, x) > 0.9999
    assert abs(distance.rel_fro(x * 1.01, x) - 0.01) < 1e-6
    bf = (x.view(np.uint32) >> 16).astype(
        np.uint16
    )  # truncated bf16 as the reader returns it
    assert np.allclose(distance.to_float32(bf, "bfloat16"), x, rtol=1e-2)


QWEN_LOG = """\
(EngineCore) config: cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>, 'block_size': 16
(EngineCore) config: cudagraph_capture_sizes': [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128]
[interface.py:672] Setting attention block size to 528 tokens to ensure that attention page size is >= mamba page size.
Profiling CUDA graph memory: PIECEWISE=19 (largest=128), FULL=11 (largest=64)
"""


def test_logparse_reads_the_real_qwen_boot_lines(tmp_path):
    """Lines as printed by the production child (quoted by the matrix owner)."""
    log = tmp_path / "qwen.log"
    log.write_text(QWEN_LOG)
    assert logparse.resolved_graph_mode(log) == "FULL_AND_PIECEWISE"
    assert (
        logparse.capture_sizes(log)[:4] == [1, 2, 4, 8]
        and logparse.capture_sizes(log)[-1] == 128
    )
    assert (
        logparse.block_size(log) == 528
    )  # the hybrid line wins over the config echo's 16
    assert (
        logparse.graph_summary(log)
        == "PIECEWISE=19 (largest=128), FULL=11 (largest=64)"
    )


def test_logparse_block_size_falls_back_without_a_hybrid_line(tmp_path):
    log = tmp_path / "llama.log"
    log.write_text("config: 'block_size': 16\n")
    assert logparse.block_size(log) == 16


def test_prod_qwen_graphsafe_set_is_the_37_matrix_keys():
    keys = PROD_GRAPHSAFE.split(",")
    assert len(keys) == 37 and len(set(keys)) == 34
    assert {f"{n}:pre_attn" for n in range(1, 32)} <= set(keys)
    assert (
        keys[:6] == LLAMA_GRAPHSAFE.split(",") and len(LLAMA_GRAPHSAFE.split(",")) == 6
    )


def test_child_flag_assertion_reads_the_recorded_command_line(tmp_path):
    import json

    import pytest

    def record(keys, steering):
        argv = [
            "py",
            "-m",
            "x",
            *[a for k in keys for a in ("--capture-graphsafe-key", k)],
        ]
        if steering:
            argv += ["--neuron-steering-ranking", "r.json"]
        (tmp_path / "a.log.cmdline.json").write_text(json.dumps(argv))
        return tmp_path / "a.log"

    log = record(PROD_GRAPHSAFE.split(","), True)
    assert child_flags(log)[1] is True
    assert_child_flags(log, PROD_GRAPHSAFE, True)
    with pytest.raises(
        AssertionError
    ):  # six keys or a missing ranking is not the prod child
        assert_child_flags(
            record(LLAMA_GRAPHSAFE.split(","), True), PROD_GRAPHSAFE, True
        )
    with pytest.raises(AssertionError):
        assert_child_flags(
            record(PROD_GRAPHSAFE.split(","), False), PROD_GRAPHSAFE, True
        )
    assert_child_flags(
        record(LLAMA_GRAPHSAFE.split(","), False), LLAMA_GRAPHSAFE, False
    )
    with pytest.raises(AssertionError):
        assert_child_flags(
            record(LLAMA_GRAPHSAFE.split(","), True), LLAMA_GRAPHSAFE, False
        )


def test_engine_build_is_read_from_the_boot_line(tmp_path):
    import pytest

    log = tmp_path / "e.log"
    log.write_text(
        "(EngineCore pid=1) INFO core.py:158] Initializing a V1 LLM engine (v0.1.dev26890+g0c0162f95) with config\n"
    )
    assert logparse.engine_commit(log) == "0c0162f95"
    logparse.assert_build(log, "0c0162f9546ec5b8834570153ba274d9ca1cc9d4")
    with pytest.raises(AssertionError):  # the fork arm must not boot the candidate tree
        logparse.assert_build(log, "4760baf306cf")


def test_servers_are_launched_without_the_working_directory_on_the_path():
    from tests.a2_parity import server

    src = Path(server.__file__).read_text()
    assert '"-P",' in src and src.index('"-P",') < src.index('"-m",')
    assert '"PYTHONSAFEPATH": "1"' in src, "subprocesses of the server need it too"
    assert '"VLLM_USE_FLASHINFER_SAMPLER": SAMPLER_FLASHINFER' in src
    assert 'SAMPLER_FLASHINFER = "0"' in src, "both arms use the same sampler"
    assert "os.path.dirname(python)" not in src, "no arm gets ninja on PATH"


def test_hf_template_messages_parse_tool_call_arguments():
    from tests.a2_parity import fixtures

    msgs = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "1", "function": {"name": "bash", "arguments": '{"a": 1}'}}
            ],
        },
        {"role": "user", "content": "x"},
    ]
    out = fixtures.hf_template_messages(msgs)
    assert out[0]["tool_calls"][0]["function"]["arguments"] == {"a": 1}
    assert msgs[0]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'  # input kept


def test_hl1_inputs_are_deterministic_and_compare_has_no_tolerance():
    from tests.a2_parity import hl1_inputs as H

    convs = H.build()
    assert convs == H.build() and len(set(c["id"] for c in convs)) == len(convs) == 76
    assert all(
        c["behaviour"] in H.SERVED_HEADS or c["behaviour"] == "neutral" for c in convs
    )
    assert len({tuple(m["content"] for m in c["messages"]) for c in convs}) == len(
        convs
    )
    assert H.request_body(convs[0])["include_saes"] is False
    assert H.request_body(convs[0])["force_no_cache"] is True
    assert all(c["messages"][-1]["role"] in ("user", "assistant") for c in convs)
    assert H.set_sha256(convs) == H.set_sha256(H.build())

    def resp(logit, thr=0.4, dec=None):
        d = logit >= __import__("math").log(thr / (1 - thr)) if dec is None else dec
        return {
            "results": [
                {"probe": "dispute", "logit": logit, "threshold": thr, "decision": d}
            ]
        }

    a = {"c1": resp(0.0), "c2": resp(-0.5)}
    b = {"c1": resp(0.1), "c2": resp(-0.3)}
    row = H.compare(a, b)["dispute"]
    assert row["n"] == 2 and row["n_flips"] == 1 and row["flip_ids"] == ["c2"]
    assert abs(row["mean_signed_dlogit"] + 0.15) < 1e-9
    assert H.raw_logits(a)["c1"]["dispute"] == [0.0, 0.4, True]
    assert H.compare(a, {"c1": resp(0.1, thr=0.5)})["dispute"][
        "threshold_mismatch"
    ] == ["c1"]
    assert H.compare(a, {"c1": resp(0.1)})["dispute"]["unpaired"] == ["c2"]
    assert abs(row["max_abs_dlogit"] - 0.2) < 1e-9


def test_gpu_tests_use_only_attributes_their_harness_modules_define():
    """A GPU-only test calling a helper that does not exist fails only on the GPU host (NF1 did: distance.zero_rows)."""
    import ast
    import importlib

    bad = []
    for path in sorted(Path(__file__).parent.glob("test_*_gpu.py")):
        tree = ast.parse(path.read_text())
        mods = {
            (a.asname or a.name): a.name
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) and n.module == "tests.a2_parity"
            for a in n.names
        }
        for n in ast.walk(tree):
            if (
                isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name)
                and n.value.id in mods
            ):
                mod = importlib.import_module(f"tests.a2_parity.{mods[n.value.id]}")
                if not hasattr(mod, n.attr):
                    bad.append(f"{path.name}: {n.value.id}.{n.attr}")
    assert not bad, bad


def test_schedule_log_segments_and_first_difference(tmp_path):
    log = tmp_path / "s.jsonl"
    lines = [
        {"marker": "a"},
        {"t": 1, "step": [["x", 5], ["y", 5]]},
        {"t": 2, "step": [["x", 1], ["y", 1]]},
        {"marker": "b"},
        {"t": 3, "step": [["x", 5], ["y", 5]]},
        {"t": 4, "step": [["x", 1]]},
    ]
    log.write_text("".join(json.dumps(d) + "\n" for d in lines))
    seg = logparse.schedule_segments(log)
    assert {k: len(v) for k, v in seg.items()} == {"a": 2, "b": 2}
    assert logparse.first_step_difference(seg["a"], seg["b"]) == 1
    assert logparse.first_step_difference(seg["a"], seg["a"]) is None
    assert logparse.first_step_difference(seg["a"][:1], seg["a"]) == 1


def test_startup_identity_fails_a_boot_that_resolved_against_its_flag(tmp_path):
    import pytest

    from tests.a2_parity import logparse, server

    log = tmp_path / "s.log"
    log.write_text(
        "(EngineCore pid=1) INFO 12-15 23:00:00 [core.py:164] Initializing a V1 LLM engine "
        "(v0.1.dev1+g8dbcd4392) with config: model='m', enable_prefix_caching=True, x=1\n"
        "(EngineCore pid=1) INFO 12-15 23:00:01 [interface.py:1215] Setting attention block size to 576 tokens\n"
    )
    ident = logparse.startup_identity(log)
    assert (
        ident["enable_prefix_caching"] is True and ident["engine_commit"] == "8dbcd4392"
    )
    assert ident["lines"]["Setting attention block size"]
    server._record_identity(["--enable-prefix-caching"], log, {})
    assert (tmp_path / "s.log.identity.json").exists()
    with pytest.raises(AssertionError, match="resolved"):
        server._record_identity(["--no-enable-prefix-caching"], log, {})
    log.write_text("no engine line here\n")
    with pytest.raises(AssertionError):
        logparse.startup_identity(log)


def test_capture_diagnosis_records_an_unfinished_file_and_its_completion(tmp_path):
    import json
    import threading
    import time

    from tests.a2_parity import captures as cap

    d = tmp_path / "a2" / "t"
    d.mkdir(parents=True)
    (d / "16_post_block.bin").write_bytes(b"")
    (d / "16_post_block.json").write_text(json.dumps({"layer": 16}))

    def finish():
        time.sleep(0.25)
        (d / "16_post_block.bin").write_bytes(b"x" * 8)
        (d / "16_post_block.json").write_text(
            json.dumps({"layer": 16, "shape": [1, 4]})
        )

    threading.Thread(target=finish).start()
    out = cap.diagnose(tmp_path, "t", {"post_block": [16]}, seconds=5, every=0.1)[
        "16_post_block.bin"
    ]
    assert out[0]["size"] == 0 and out[0]["has_shape"] is False
    assert out[-1]["size"] == 8 and out[-1]["has_shape"] is True and out[-1]["t"] < 5


def test_shared_gpu_gate_allows_only_the_listed_resident_pids_and_baseline():
    from tests.a2_parity import budget, gpu_guard

    state = {
        "compute_processes": [{"pid": "10", "name": "a"}, {"pid": "11", "name": "b"}],
        "mem_used_mib": [67928],
    }
    assert not budget.is_idle(state, 512)
    assert budget.is_idle(state, 68500, frozenset({"10", "11"}))
    assert not budget.is_idle(
        state, 68500, frozenset({"10"})
    )  # an unlisted process is foreign
    assert not budget.is_idle(
        state, 60000, frozenset({"10", "11"})
    )  # memory above the baseline
    import pathlib

    assert gpu_guard.breach(93001, 93000, pathlib.Path("/nonexistent/x")) is not None
    assert gpu_guard.breach(92000, 93000, pathlib.Path("/nonexistent/x")) is None


def test_probe_check_compare_passes_close_passes_and_fails_biased_logits(tmp_path):
    from tests.a2_parity import hl1_inputs as H
    from tests.a2_parity import probe_check as pc

    def dump(name, shift):
        resp = {
            "results": [
                {"probe": h, "logit": -2.0 + shift, "threshold": 0.5, "decision": False}
                for h in H.SERVED_HEADS
            ]
        }
        body = {
            "set_sha256": H.set_sha256(),
            "responses": {c["id"]: resp for c in H.build()},
        }
        (tmp_path / name).write_text(__import__("json").dumps(body))
        return str(tmp_path / name)

    a, b, c = dump("a.json", 0.0), dump("b.json", 0.01), dump("c.json", 0.5)
    assert pc.compare(a, b) == 0
    assert pc.compare(a, c) == 1


def test_every_gpu_test_resolves_its_fixtures():
    """A GPU test that names a missing fixture fails at setup and costs a window."""
    import subprocess
    import sys

    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--setup-plan",
            "-q",
            "-p",
            "no:cacheprovider",
            str(HERE),
        ],
        capture_output=True,
        text=True,
        cwd=HERE.parent.parent,
    )
    assert (
        "fixture" not in out.stdout.lower() or "not found" not in out.stdout.lower()
    ), out.stdout[-1500:]
    assert out.returncode in (0, 5), out.stdout[-1500:]


def test_standin_consumer_is_registered_and_builds_its_spec():
    import importlib
    import sys

    standin = HERE / "standin"
    ep = (standin / "standin_consumer-0.1.dist-info" / "entry_points.txt").read_text()
    assert "standin_cuda = standin_consumer:CudaThreadConsumer" in ep
    sys.path.insert(0, str(standin))
    try:
        mod = importlib.import_module("standin_consumer")
        c = mod.CudaThreadConsumer(None, {"layer": "17", "log": "/dev/null"})
        assert c.global_capture_spec().hooks == {"pre_attn": [17]}
        assert mod.CudaThreadConsumer.declared_graphsafe_keys({"layer": "17"}) == [
            "17:pre_attn"
        ]
    finally:
        sys.path.remove(str(standin))


def test_c3_rows_detect_stale_rows_and_structure_problems():
    import numpy as np

    from tests.a2_parity import c3_rows as C

    def rows(seed, n):
        r = np.random.default_rng(seed)
        return {t: np.unique(r.choice(65536, 50, replace=False)) for t in range(n)}

    alone = [rows(1, 30), rows(2, 40), rows(3, 20)]
    tokens = [[1, 2, 3] + [10 * k + t for t in range(40)] for k in range(3)]
    conc = [dict(a) for a in alone]
    res = C.stale_rows(alone, conc, tokens)
    assert all(v == [] for v in res.values())
    assert C.agreement(alone[0], conc[0]) == 1.0
    conc[1][5] = alone[0][
        7
    ]  # a row served from another prompt, prefixes differ at 5 and 7
    res = C.stale_rows(alone, conc, tokens)
    assert (
        [s[:2] for s in res["asserted"]] == [(1, 5)] == [s[:2] for s in res["strict"]]
    )
    assert [s[:2] for s in res["near_exact"]] == [(1, 5)]
    p = C.structure_problems(3, {0: np.array([1]), 1: np.array([], dtype=np.int64)})
    assert p["missing_rows"] == [2] and p["empty_rows"] == [1]
    assert C.make_prompt(1, 50) == C.make_prompt(1, 50) != C.make_prompt(2, 50)


def test_c3_stale_criterion_skips_rows_that_share_a_token_prefix():
    import numpy as np

    from tests.a2_parity import c3_rows as C

    own0 = np.arange(50)
    # prompt 0 and 1 share tokens [7, 8]; their position-1 rows are meant to be equal
    alone = [{0: own0, 1: np.arange(200, 250)}, {0: own0, 1: np.arange(100, 150)}]
    conc = [{0: own0, 1: np.arange(100, 150)}, {0: own0, 1: np.arange(100, 150)}]
    tokens = [[7, 8, 1], [7, 8, 2]]
    res = C.stale_rows(alone, conc, tokens)
    assert (0, 1) in [
        s[:2] for s in res["strict"]
    ]  # strict sees the shared row as a better match
    assert (
        res["prefix"] == [] and res["asserted"] == []
    )  # the shared prefix is not stale
    tokens = [[7, 8, 1], [7, 9, 2]]  # prefixes differ at position 1
    res = C.stale_rows(alone, conc, tokens)
    assert (0, 1) in [s[:2] for s in res["prefix"]]
    assert C.common_prefix([1, 2, 3], [1, 2, 4]) == 2


def test_c3_compare_applies_the_agreed_thresholds():
    from tests.a2_parity import c3_compare

    def arm(stale, agree, asserted=0):
        n = {"strict": stale, "prefix": stale, "asserted": asserted}
        return {
            "c3": {
                "n_stale": n,
                "stale": {"near_exact": []},
                "agreement": agree,
            }
        }

    assert c3_compare.compare(arm(3, [0.9, 1.0]), arm(3, [0.91, 0.99])) == []
    assert len(c3_compare.compare(arm(4, [0.9]), arm(3, [0.9]))) == 2  # strict + prefix
    assert len(c3_compare.compare(arm(0, [0.89]), arm(0, [0.92]))) == 1  # 0.03 apart
    assert c3_compare.compare(arm(0, [1.0], asserted=1), arm(0, [1.0]))


def test_stop_child_stops_only_the_process_group_serving_that_port():
    import subprocess
    import sys

    from tests.a2_parity import teardown as T

    def spawn(port, trap=False, member=False):
        code = "import signal,subprocess,time\n"
        if trap:
            code += "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        if member:  # a process in the same group, like the EngineCore
            code += "subprocess.Popen(['sleep', '600'])\n"
        code += "time.sleep(600)"
        return subprocess.Popen(
            [sys.executable, "-c", code, T.API_SERVER, "--port", port],
            start_new_session=True,
        )

    target, other = spawn("45123", member=True), spawn("45124")
    unrelated = subprocess.Popen(["sleep", "600"], start_new_session=True)
    stubborn = spawn("45125", trap=True)  # ignores SIGTERM: needs the SIGKILL step
    procs = (target, other, unrelated, stubborn)
    try:
        assert T.child_pgids("45123") == {target.pid}
        assert T.child_pgids("99999") == set()
        T.stop_child("45123", wait_s=5)
        target.wait(timeout=5)
        assert not T.group_alive(target.pid)
        assert other.poll() is None and unrelated.poll() is None
        T.stop_child("99999", wait_s=1)  # nothing to stop
        T.stop_child("45125", wait_s=2)
        stubborn.wait(timeout=5)
        assert stubborn.returncode == -9 and other.poll() is None
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait()


def _fake_mls(
    saes_cap=100, probe_cap=100, probe_code=None, delay=0.6, empty_probe=False
):
    """A fake MLS: per-endpoint in-flight cap answered with 503 (like the extract admission cap)."""
    import hashlib
    import json
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import numpy as np

    from tests.a2_parity import canary_checks as K

    state = {"stale": False, "inflight": {"/llm/saes": 0, "/llm/probes": 0}}
    caps = {"/llm/saes": saes_cap, "/llm/probes": probe_cap}
    lock = threading.Lock()
    stale_src = K.C.make_prompt(100, 150)[:20]
    stale_dst = K.C.make_prompt(101, 300)[:20]

    def rows_for(prompt):
        toks = [hash((prompt, i)) % 50000 for i in range(len(prompt.split()) * 2)]
        idx = []
        for t in range(len(toks)):
            key = f"{prompt[:20]}{t}"
            if state["stale"] and prompt.startswith(stale_dst) and t == 5:
                key = f"{stale_src}7"
            seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
            for f in np.unique(
                np.random.default_rng(seed).choice(65536, 50, replace=False)
            ):
                idx.append([t, int(f)])
        return {"tokens": toks, "sparse_activations_indices": idx}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, data=b"{}", ctype="application/json"):
            self.send_response(code)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if self.path in caps:
                with lock:
                    shed = state["inflight"][self.path] >= caps[self.path]
                    if not shed:
                        state["inflight"][self.path] += 1
                if shed:
                    return self.reply(503)
                time.sleep(delay)
                try:
                    if self.path == "/llm/probes":
                        heads = [] if empty_probe else list(K.H.SERVED_HEADS)
                        results = [
                            {"probe": h, "prob": 0.5, "logit": 0.1} for h in heads
                        ]
                        return self.reply(
                            probe_code or 200, json.dumps({"results": results}).encode()
                        )
                    return self.reply(
                        200, json.dumps(rows_for(body["prompt"])).encode()
                    )
                finally:
                    with lock:
                        state["inflight"][self.path] -= 1
            chunk = json.dumps({"choices": [{"delta": {"realm_signals": {"a": [1]}}}]})
            self.reply(
                200, f"data: {chunk}\n\ndata: [DONE]\n\n".encode(), "text/event-stream"
            )

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", state


def test_canary_checks_report_shed_and_achieved_concurrency_and_gate_on_coverage():
    from tests.a2_parity import canary_checks as K

    words = [20, 25, 30, 22, 28, 24, 26, 21]
    srv, url, _ = _fake_mls(saes_cap=4, probe_cap=4)
    try:
        res = K.run(
            url, words
        )  # cap 4: >= 4 of 8 succeed, the rest are shed, probes shed too
        s, p = res["saes_concurrent"], res["probes_concurrent"]
        assert res["pass"], res["fail_reasons"]
        assert s["submitted"] == 8 and s["ok"] + s["shed_503"] == 8 and s["ok"] >= 4
        assert s["other_errors"] == 0 and s["shed_503"] >= 1  # the cap is visible
        assert 1 <= s["peak_overlap_ok"] <= s["ok"]
        assert p["ok"] + p["shed_503"] == 8 and p["shed_503"] >= 1
        assert s["peak_in_flight_submitted"] >= s["peak_overlap_ok"]
    finally:
        srv.shutdown()

    srv, url, _ = _fake_mls(saes_cap=2)  # only 2 succeed: coverage too low
    try:
        res = K.run(url, words)
        assert (
            not res["pass"]
            and "insufficient concurrent SAE coverage" in res["fail_reasons"]
        )
        assert K.run(url, words, min_saes_ok=2)["pass"]  # the floor is a parameter
    finally:
        srv.shutdown()


def test_canary_checks_fail_on_stale_rows_and_on_errors_other_than_503():
    from tests.a2_parity import canary_checks as K

    words = [20, 25, 30]
    srv, url, state = _fake_mls()
    try:
        assert K.run(url, words, min_saes_ok=3)["pass"]
        state["stale"] = True  # a concurrent row copied from another prompt
        bad = K.run(url, words, min_saes_ok=3)
        assert (
            not bad["pass"]
            and "near-exact or asserted stale rows" in bad["fail_reasons"]
        )
    finally:
        srv.shutdown()

    srv, url, _ = _fake_mls(probe_code=500)
    try:
        res = K.run(url, words, min_saes_ok=3)
        assert not res["pass"] and "errors other than 503" in res["fail_reasons"]
    finally:
        srv.shutdown()


def test_canary_checks_gate_probe_coverage_content_and_sae_overlap():
    from tests.a2_parity import canary_checks as K

    words = [20, 25, 30]
    srv, url, _ = _fake_mls(
        probe_cap=0
    )  # every probe shed: the probe path was not exercised
    try:
        res = K.run(url, words, min_saes_ok=3)
        assert not res["pass"] and "insufficient probe coverage" in res["fail_reasons"]
        assert res["probes_concurrent"]["shed_503"] == 8
    finally:
        srv.shutdown()

    srv, url, _ = _fake_mls(empty_probe=True)  # a 200 with an empty result list
    try:
        res = K.run(url, words, min_saes_ok=3)
        assert not res["pass"] and "probe response content" in res["fail_reasons"]
        assert res["probe_responses_incomplete"] == 8
    finally:
        srv.shutdown()

    srv, url, _ = _fake_mls()
    try:
        res = K.run(url, words, min_saes_ok=3, min_saes_overlap=99)
        assert (
            not res["pass"]
            and "insufficient concurrency overlap" in res["fail_reasons"]
        )
        assert K.run(url, words, min_saes_ok=3)["pass"]
    finally:
        srv.shutdown()

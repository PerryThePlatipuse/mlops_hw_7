#!/usr/bin/env python3
"""Benchmark Qwen GGUF on a Mac."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
import hashlib
import http.client
import json
from pathlib import Path
import platform
import random
import re
import shlex
import socket
import statistics
import subprocess
import threading
import time


MODEL = "Qwen2.5-0.5B-Instruct"
DATASET = "Tiny Shakespeare"
REVISION = "370cbcd448eb7daf32f21a6be560b70e0b33c4e3"
DATASET_URL = f"https://github.com/karpathy/char-rnn/blob/{REVISION}/data/tinyshakespeare/input.txt"
DATASET_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
WEIGHT_SHA256 = {
    "Q4_K_M": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    "Q8_0": "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e",
}
COMMON_FLAGS = [
    "--host", "127.0.0.1", "-c", "12288", "-np", "3", "--no-kv-unified",
    "-ctk", "f16", "-ctv", "f16", "-fa", "on", "-t", "10", "-tb", "10",
    "-b", "2048", "-ub", "512", "--cont-batching", "--no-context-shift",
    "--cache-ram", "0", "--no-cache-idle-slots", "-lv", "4",
]
REQUEST_OPTIONS = {"temperature": 0, "seed": 42, "ignore_eos": True, "stream": True, "return_tokens": True}
ORDER_SEED = 42


# Input tokens, output tokens, parallel requests
GRID = {
    "base": (100, 128, 1),
    "long_input": (3000, 128, 1),
    "long_output": (100, 512, 1),
    "parallel_2": (100, 128, 2),
    "parallel_3": (100, 128, 3),
}
CACHE = {"cache_1": (3000, 128, 1), "cache_2": (3000, 128, 1), "cache_3": (3000, 128, 1)}
CASES = {**GRID, **CACHE}


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def hardware():
    displays = command("/usr/sbin/system_profiler", "SPDisplaysDataType")
    gpu_cores = re.search(r"Total Number of Cores:\s*(\d+)", displays)
    return {
        "model": command("/usr/sbin/sysctl", "-n", "hw.model"),
        "chip": command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"),
        "cpu_cores": int(command("/usr/sbin/sysctl", "-n", "hw.ncpu")),
        "gpu_cores": int(gpu_cores[1]) if gpu_cores else None,
        "unified_memory_bytes": int(command("/usr/sbin/sysctl", "-n", "hw.memsize")),
        "macos": command("/usr/bin/sw_vers", "-productVersion"),
        "macos_build": command("/usr/bin/sw_vers", "-buildVersion"),
        "arch": platform.machine(),
        "power_source": command("/usr/bin/pmset", "-g", "batt").splitlines()[0],
    }


def model_file(path, quant):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != WEIGHT_SHA256[quant]:
        raise ValueError(f"SHA-256 mismatch for {path.name} ({quant})")
    return {"file": path.name, "quant": quant, "size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def post_json_response(connection, path, payload):
    connection.request("POST", path, payload, {"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        raise RuntimeError(f"{path} returned HTTP {response.status}")
    return response


def post_json(port, path, data):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        return json.load(post_json_response(connection, path, json.dumps(data)))
    finally:
        connection.close()


def wait_until_ready(port, process, log_path):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and process.poll() is None:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            connection.request("GET", "/health")
            if connection.getresponse().status == 200 and process.poll() is None:
                return
        except OSError:
            pass
        finally:
            connection.close()
        time.sleep(0.1)
    raise RuntimeError(f"llama-server did not become ready. See {log_path}")


@contextmanager
def running_server(server, model, layers, log_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    args = [str(server), "-m", str(model), "--port", str(port), "-ngl", layers,
            "--slot-save-path", str(log_path.parent), *COMMON_FLAGS]
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_until_ready(port, process, log_path)
            startup = log_path.read_text(encoding="utf-8")
            allocation = re.search(r"offloaded (\d+)/(\d+) layers", startup)
            if (not allocation or int(allocation[1]) != (int(allocation[2]) if layers == "all" else 0)
                    or "n_slots = 3, n_ctx_slot = 4096" not in startup):
                raise RuntimeError(f"Unexpected layer placement or slot size. See {log_path}")
            yield port, process.pid, f"{allocation[1]}/{allocation[2]}"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def fixed_prompts(port, text):
    tokens = post_json(port, "/tokenize", {"content": text[:24000], "add_special": False})["tokens"]
    if len(tokens) < 3000:
        raise ValueError("Need at least 3000 tokens from Tiny Shakespeare")
    return {100: tokens[:100], 3000: tokens[:3000]}


def stream_completion(port, payload, case, slot, barrier, origin_ns):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    first_ns = None
    streamed_tokens = 0
    final = None
    try:
        barrier.wait(timeout=10)
        start_ns = time.perf_counter_ns()
        response = post_json_response(connection, "/completion", payload)
        for line in response:
            received_ns = time.perf_counter_ns()
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(f"Streaming error in {case}, slot {slot}")
            tokens = event.get("tokens", [])
            if tokens and first_ns is None:
                first_ns = received_ns
            streamed_tokens += len(tokens)
            if event.get("stop") is True:
                final = event
                end_ns = received_ns
                break
    finally:
        connection.close()

    if final is None or first_ns is None:
        raise RuntimeError(f"Incomplete token stream in {case}, slot {slot}")
    timing = final["timings"]
    n_output = timing["predicted_n"]
    n_evaluated = timing["prompt_n"]
    input_tokens, output_tokens, _ = CASES[case]
    if n_output != output_tokens or streamed_tokens != n_output or final.get("truncated"):
        raise RuntimeError(f"Wrong token count or truncated context in {case}, slot {slot}: "
                           f"{streamed_tokens} streamed and {n_output} generated")
    expected = 1 if case in ("cache_2", "cache_3") else input_tokens
    if n_evaluated != expected:
        raise RuntimeError(f"{case}: expected to process {expected} prompt tokens, got {n_evaluated}")
    if not start_ns < first_ns < end_ns:
        raise RuntimeError(f"Invalid client timings in {case}, slot {slot}")

    decode_ns = end_ns - first_ns
    return {
        "slot": slot, "output_tokens": n_output, "evaluated_prompt_tokens": n_evaluated,
        "prefill_ms": timing["prompt_ms"], "server_decode_ms": timing["predicted_ms"],
        "start_offset_ns": start_ns - origin_ns, "first_token_offset_ns": first_ns - origin_ns,
        "end_offset_ns": end_ns - origin_ns, "ttft_ms": (first_ns - start_ns) / 1e6,
        "e2e_ms": (end_ns - start_ns) / 1e6, "tpot_ms": decode_ns / (1e6 * (n_output - 1)),
        "output_tps": (n_output - 1) * 1e9 / decode_ns,
    }


def measure(pool, port, pid, prompts, case, repeat):
    input_tokens, output_tokens, parallel = CASES[case]
    cache = case in CACHE
    payloads = [json.dumps({
        **REQUEST_OPTIONS, "prompt": prompts[input_tokens], "n_predict": output_tokens,
        "id_slot": slot, "cache_prompt": cache,
    }) for slot in range(parallel)]
    barrier = threading.Barrier(parallel)
    origin_ns = time.perf_counter_ns()
    futures = [pool.submit(stream_completion, port, payload, case, slot, barrier, origin_ns)
               for slot, payload in enumerate(payloads)]
    requests = [future.result() for future in futures]
    elapsed_ns = max(row["end_offset_ns"] for row in requests) - min(row["start_offset_ns"] for row in requests)
    if max(row["first_token_offset_ns"] for row in requests) >= min(row["end_offset_ns"] for row in requests):
        raise RuntimeError(f"No overlap of response streams in {case}, repeat {repeat}")
    rss_kib = int(command("/bin/ps", "-o", "rss=", "-p", str(pid)))
    return {"name": case, "input_tokens": input_tokens, "output_tokens": output_tokens, "parallel": parallel,
            "repeat": repeat, "cache_prompt": cache, "rss_mib": rss_kib / 1024,
            "throughput_tps": output_tokens * parallel * 1e9 / elapsed_ns,
            "requests": requests}


def run(args):
    source = args.dataset.read_bytes()
    if hashlib.sha256(source).hexdigest() != DATASET_SHA256:
        raise ValueError("Wrong Tiny Shakespeare file (SHA-256 mismatch)")
    text = source.decode("utf-8")
    args.out.mkdir(parents=True, exist_ok=False)
    log_dir = args.out / "logs"
    log_dir.mkdir()
    version = command(str(args.server), "--version")
    if "build 10976, commit 987498f45" not in version:
        raise ValueError(f"Use llama.cpp b10976 (987498f45). Found {version}")
    profiles = (
        ("Metal Q4", "all", args.q4, "Q4_K_M"),
        ("CPU Q4", "0", args.q4, "Q4_K_M"),
        ("Metal Q8", "all", args.q8, "Q8_0"),
    )
    files = {quant: model_file(model, quant) for model, quant in ((args.q4, "Q4_K_M"), (args.q8, "Q8_0"))}
    result = {
        "model": MODEL, "engine": "llama.cpp llama-server", "engine_version": version,
        "python_version": platform.python_version(), "hardware": hardware(),
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "repeats": args.repeats, "server_common_flags": COMMON_FLAGS, "request_options": REQUEST_OPTIONS,
        "round_order_seed": ORDER_SEED, "configs": [],
        "dataset": {"name": DATASET, "revision": REVISION, "url": DATASET_URL, "sha256": DATASET_SHA256},
    }

    reference_prompts = None
    with ThreadPoolExecutor(max_workers=3) as pool:
        for label, layers, weights, quant in profiles:
            log_path = log_dir / (label.lower().replace(" ", "_") + ".log")
            with running_server(args.server, weights, layers, log_path) as (port, pid, actual_layers):
                print(f"{label}: {actual_layers} layers on GPU", flush=True)
                prompts = fixed_prompts(port, text)
                if reference_prompts is None:
                    reference_prompts = prompts
                    result["prompt_token_ids"] = prompts
                elif prompts != reference_prompts:
                    raise ValueError("Prompt token IDs differ between configurations")
                post_json(port, "/slots/0?action=erase", {})

                for case in GRID:
                    measure(pool, port, pid, prompts, case, repeat=0)
                print(f"{label}: warmup complete", flush=True)

                batches = []
                rng = random.Random(ORDER_SEED)
                for repeat in range(1, args.repeats + 1):
                    cases = list(GRID)
                    rng.shuffle(cases)
                    for case in cases:
                        batches.append(measure(pool, port, pid, prompts, case, repeat))
                    print(f"{label}: grid {repeat}/{args.repeats}", flush=True)

                for repeat in range(1, args.repeats + 1):
                    post_json(port, "/slots/0?action=erase", {})
                    for case in CACHE:
                        batches.append(measure(pool, port, pid, prompts, case, repeat))
                    print(f"{label}: cache {repeat}/{args.repeats}", flush=True)

                result["configs"].append({"name": label, **files[quant], "ngl": layers,
                                          "gpu_layers": actual_layers, "batches": batches})

    result["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    (args.out / "measurements.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (args.out / "RESULTS.md").write_text(results_markdown(result), encoding="utf-8")


def median_mean(values, digits=1):
    return f"{statistics.median(values):.{digits}f} / {statistics.mean(values):.{digits}f}"


def markdown_table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(cell) for cell in cells) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]


def results_markdown(data):
    hw = data["hardware"]
    dataset = data["dataset"]
    version = " / ".join(data["engine_version"].splitlines())
    intro = f"""# Замеры

- {data['started_at']} → {data['finished_at']}
- {hw['model']}, {hw['chip']}, {hw['cpu_cores']} ядер CPU, {hw['gpu_cores']} ядер GPU, {hw['unified_memory_bytes'] / 2**30:g} ГиБ, macOS {hw['macos']} ({hw['macos_build']}, {hw['arch']}). `{hw['power_source']}`.
- {data['model']}, {data['engine']} {version}. Python {data['python_version']}.
- Промпты — первые 100 и 3000 токенов из [Tiny Shakespeare]({dataset['url']}). Ревизия `{dataset['revision'][:7]}`.
- Общие флаги `llama-server` — `{shlex.join(data['server_common_flags'])}`. Ещё `-m` с путём к GGUF, `--port` со свободным портом и `--slot-save-path` с папкой логов для очистки слота.
- {data['repeats']} повторов на точку. `temperature=0`, `seed=42`, `ignore_eos=true`, SSE. Основная сетка с `cache_prompt=false`.

В парных значениях сначала медиана, потом среднее.

"""
    model_rows, grid_rows, tails, rss_rows, cache_rows = [], [], [], [], []
    for config in data["configs"]:
        label = config["name"]
        model_rows.append((label, config["quant"], config["file"], config["size_bytes"], config["ngl"], config["gpu_layers"]))
        for case, (n_in, n_out, parallel) in CASES.items():
            batches = [b for b in config["batches"] if b["name"] == case]
            requests = [r for batch in batches for r in batch["requests"]]
            ttft = [r["ttft_ms"] for r in requests]
            e2e = [r["e2e_ms"] for r in requests]
            metrics = [median_mean(ttft), median_mean([r["tpot_ms"] for r in requests], 2),
                       median_mean(e2e), median_mean([r["output_tps"] for r in requests])]
            if case in CACHE:
                cache_rows.append((label, case, len(requests),
                                   median_mean([r["evaluated_prompt_tokens"] for r in requests], 0),
                                   median_mean([r["prefill_ms"] for r in requests]), *metrics))
                continue
            grid_rows.append((label, case, n_in, n_out, parallel, len(requests), *metrics,
                              median_mean([b["throughput_tps"] for b in batches])))
            if case == "base" or parallel > 1:
                row = [label, parallel, len(requests)]
                for values in (ttft, e2e):
                    p95 = statistics.quantiles(values, n=20, method="inclusive")[18]
                    row.extend([f"{statistics.median(values):.1f}", f"{p95:.1f}"])
                tails.append(row)
            if case in ("base", "long_input"):
                rss_rows.append((label, n_in, median_mean([b["rss_mib"] for b in batches], 2)))

    sections = [
        ("Конфигурации", ["Запуск", "Квант", "Файл", "Байт", "-ngl", "Слоёв на GPU"], model_rows),
        ("Основная сетка", ["Запуск", "Точка", "Вход", "Выход", "Паралл.", "Запросов", "TTFT, мс", "TPOT, мс",
                           "E2E, мс", "Ток/с на запрос", "Сумма, ток/с"], grid_rows),
        ("p50 и p95, мс", ["Запуск", "Паралл.", "Запросов", "TTFT p50", "TTFT p95", "E2E p50", "E2E p95"], tails),
        ("Память", ["Запуск", "Вход", "RSS, МиБ"], rss_rows),
        ("Кеш", ["Запуск", "Точка", "Запросов", "Пересчитано токенов входа", "Prefill, мс", "TTFT, мс",
                 "TPOT, мс", "E2E, мс", "Ток/с на запрос"], cache_rows),
    ]
    lines = [intro.rstrip(), ""]
    for title, headers, rows in sections:
        lines += [f"## {title}", "", *markdown_table(headers, rows)]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    runner = modes.add_parser("run")
    for option in ("server", "q4", "q8", "dataset", "out"):
        runner.add_argument(f"--{option}", type=lambda s: Path(s).expanduser().resolve(), required=True)
    runner.add_argument("--repeats", type=int, default=5)
    summarize = modes.add_parser("summarize")
    summarize.add_argument("measurements", type=Path)
    args = parser.parse_args()
    if args.mode == "summarize":
        data = json.loads(args.measurements.read_text(encoding="utf-8"))
        print(results_markdown(data), end="")
    else:
        if args.repeats < 3:
            parser.error("At least three repeats are required")
        run(args)


if __name__ == "__main__":
    main()

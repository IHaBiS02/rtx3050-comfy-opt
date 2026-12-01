#!/usr/bin/env python3
"""Flexible A/B benchmark harness for ComfyUI workflows (Anima & Krea2)."""

import argparse
import asyncio
import glob
import json
import os
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import uuid

import aiohttp

ROOT_DIR = "/run/host/home/justpain02/distrobox/comfyui-home"
COMFY_DIR = os.path.join(ROOT_DIR, "ComfyUI")
COMFY_PYTHON = os.path.join(COMFY_DIR, ".venv/bin/python")
OPT_DIR = os.path.join(ROOT_DIR, "rtx3050-comfy-opt")
AB_DIR = os.path.join(OPT_DIR, "benchmarks/ab")

DEFAULT_BASE_ARGS = [
    "--enable-manager",
    "--preview-method",
    "auto",
    "--use-ck-attention",
    "--fast",
    "fp16_accumulation",
]

ANIMA_BASE_PROMPT = (
    "masterpiece, best quality, 1girl, hina \\(dress\\) \\(blue archive\\), "
    "blue archive, horns, white hair, purple eyes, purple dress, strapless dress, "
    "earrings, necklace, jewelry, elbow gloves, halo, demon wings, standing, indoors, "
    "from side, blush, shy"
)


def build_anima_prompt(
    seed: int,
    positive_text: str,
    unet_name: str = "anima-aesthetic-v1.1.safetensors",
    compile_backend: str | None = None,
    save_prefix: str | None = None,
) -> tuple[dict, dict]:
    model_ref = ["44", 0]
    prompt = {
        "45": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "qwen_3_06b_base.safetensors",
                "type": "stable_diffusion",
                "device": "default",
            },
        },
        "15": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "qwen_image_vae.safetensors"},
        },
        "44": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "54": {
            "class_type": "ResolutionSelector",
            "inputs": {
                "aspect_ratio": "3:4 (Portrait Standard)",
                "megapixels": 1.2,
                "multiple": 16,
            },
        },
        "28": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": ["54", 0], "height": ["54", 1], "batch_size": 1},
        },
        "11": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["45", 0], "text": positive_text},
        },
        "12": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["45", 0], "text": ""},
        },
    }
    labels = {
        "45": "CLIPLoader",
        "15": "VAELoader",
        "44": f"UNETLoader ({unet_name})",
        "54": "ResolutionSelector",
        "28": "EmptyLatentImage",
        "11": "CLIPTextEncode (Pos)",
        "12": "CLIPTextEncode (Neg)",
    }

    if compile_backend:
        prompt["90"] = {
            "class_type": "TorchCompileModel",
            "inputs": {"model": ["44", 0], "backend": compile_backend},
        }
        labels["90"] = f"TorchCompileModel ({compile_backend})"
        model_ref = ["90", 0]

    prompt["19"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": ["11", 0],
            "negative": ["12", 0],
            "latent_image": ["28", 0],
            "seed": seed,
            "steps": 24,
            "cfg": 1.0,
            "sampler_name": "res_multistep",
            "scheduler": "simple",
            "denoise": 1.0,
        },
    }
    prompt["8"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["19", 0], "vae": ["15", 0]},
    }
    if save_prefix:
        prompt["1"] = {
            "class_type": "SaveImage",
            "inputs": {"images": ["8", 0], "filename_prefix": save_prefix},
        }
        labels["1"] = "SaveImage"
    else:
        prompt["1"] = {"class_type": "PreviewImage", "inputs": {"images": ["8", 0]}}
        labels["1"] = "PreviewImage"
    labels["19"] = "KSampler (24 steps)"
    labels["8"] = "VAEDecode"
    return prompt, labels


def build_krea2_prompt(
    seed: int,
    capgen_seed: int,
    filename_prefix: str,
    compile_backend: str | None = None,
) -> tuple[dict, dict]:
    raw_model_ref = ["8", 0]
    turbo_model_ref = ["18", 0]
    prompt = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": "tuned/krea2_anime_tuned_raw_int8_convrot.safetensors",
                "weight_dtype": "default",
            },
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "qwen3vl_4b_int8_convrot.safetensors",
                "type": "krea2",
                "device": "default",
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "qwen_image_vae.safetensors"},
        },
        "4": {"class_type": "PrimitiveInt", "inputs": {"value": 1536}},
        "5": {"class_type": "PrimitiveInt", "inputs": {"value": 1024}},
        "21": {"class_type": "PrimitiveInt", "inputs": {"value": seed}},
        "6": {
            "class_type": "Krea2AnimeCapgen",
            "inputs": {
                "tags": "1girl, cel shading, white ponytail, blue eyes, witch hat, dagger",
                "length": "short",
                "seed": capgen_seed,
                "wild": 0.0,
                "overlay_text": False,
                "scene_text": True,
                "mix_look": True,
            },
        },
        "7": {"class_type": "PreviewAny", "inputs": {"source": ["6", 1]}},
        "12": {"class_type": "PreviewAny", "inputs": {"source": ["6", 0]}},
        "8": {
            "class_type": "ModelSamplingFlux",
            "inputs": {
                "model": ["1", 0],
                "max_shift": 1.15,
                "base_shift": 1.15,
                "width": ["4", 0],
                "height": ["5", 0],
            },
        },
        "9": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["2", 0], "text": ["6", 0]},
        },
        "10": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["2", 0], "text": ""},
        },
        "11": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": ["4", 0], "height": ["5", 0], "batch_size": 1},
        },
        "17": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": "tuned/krea2_anime_tuned_turbo_int8_convrot.safetensors",
                "weight_dtype": "default",
            },
        },
        "18": {
            "class_type": "ModelSamplingFlux",
            "inputs": {
                "model": ["17", 0],
                "max_shift": 1.15,
                "base_shift": 1.15,
                "width": ["4", 0],
                "height": ["5", 0],
            },
        },
        "19": {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["9", 0]},
        },
    }
    labels = {
        "1": "UNETLoader (Raw)",
        "2": "CLIPLoader",
        "3": "VAELoader",
        "6": "Krea2AnimeCapgen",
        "9": "CLIPTextEncode (Pos)",
        "10": "CLIPTextEncode (Neg)",
        "17": "UNETLoader (Turbo)",
        "13": "KSamplerAdvanced (Raw 0-2)",
        "20": "KSamplerAdvanced (Turbo 2-8)",
        "14": "VAEDecode",
        "15": "SaveImage",
    }

    if compile_backend:
        prompt["91"] = {
            "class_type": "TorchCompileModel",
            "inputs": {"model": ["8", 0], "backend": compile_backend},
        }
        prompt["92"] = {
            "class_type": "TorchCompileModel",
            "inputs": {"model": ["18", 0], "backend": compile_backend},
        }
        labels["91"] = f"TorchCompileModel Raw ({compile_backend})"
        labels["92"] = f"TorchCompileModel Turbo ({compile_backend})"
        raw_model_ref = ["91", 0]
        turbo_model_ref = ["92", 0]

    prompt["13"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": raw_model_ref,
            "positive": ["9", 0],
            "negative": ["10", 0],
            "latent_image": ["11", 0],
            "add_noise": "enable",
            "noise_seed": ["21", 0],
            "steps": 8,
            "cfg": 2.5,
            "sampler_name": "euler",
            "scheduler": "simple",
            "start_at_step": 0,
            "end_at_step": 2,
            "return_with_leftover_noise": "enable",
        },
    }
    prompt["20"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": turbo_model_ref,
            "positive": ["9", 0],
            "negative": ["19", 0],
            "latent_image": ["13", 0],
            "add_noise": "disable",
            "noise_seed": ["21", 0],
            "steps": 8,
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "start_at_step": 2,
            "end_at_step": 8,
            "return_with_leftover_noise": "disable",
        },
    }
    prompt["14"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["20", 0], "vae": ["3", 0]},
    }
    prompt["15"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["14", 0], "filename_prefix": filename_prefix},
    }
    return prompt, labels


def read_proc_mem(pid: int) -> dict:
    info = {}
    try:
        with open(f"/proc/{pid}/status", "r") as f:
            for line in f:
                if line.startswith(("VmRSS:", "VmSwap:")):
                    k, v = line.split(":", 1)
                    info[k] = int(v.strip().split()[0]) / 1024.0
    except OSError:
        pass
    try:
        with open(f"/proc/{pid}/stat", "r") as f:
            info["majflt"] = int(f.read().split()[11])
    except (OSError, IndexError, ValueError):
        pass
    try:
        meminfo = {}
        with open("/proc/meminfo", "r") as f:
            for line in f:
                k, v = line.split(":", 1)
                meminfo[k] = int(v.strip().split()[0]) / 1024.0
        info["sys_mem_avail_mib"] = meminfo.get("MemAvailable", 0.0)
        info["sys_swap_used_mib"] = meminfo.get("SwapTotal", 0.0) - meminfo.get("SwapFree", 0.0)
    except OSError:
        pass
    return info


class TelemetryMonitor:
    def __init__(self, pid: int, interval: float = 0.25):
        self.pid = pid
        self.interval = interval
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.current_node: str | None = None

    def start(self):
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> list[dict]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return self.samples

    def _loop(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.sm,clocks.mem",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            t0 = time.monotonic()
            sample = {"t": t0, "node": self.current_node}
            try:
                out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=2.0).strip()
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                def _f(x):
                    try:
                        return float(x)
                    except ValueError:
                        return None
                sample.update({
                    "gpu_util": _f(parts[0]),
                    "mem_util": _f(parts[1]),
                    "vram_used_mib": _f(parts[2]),
                    "power_w": _f(parts[3]),
                    "temp_c": _f(parts[4]),
                    "sm_mhz": _f(parts[5]),
                    "mem_mhz": _f(parts[6]),
                })
            except Exception:
                pass
            sample.update(read_proc_mem(self.pid))
            self.samples.append(sample)
            elapsed = time.monotonic() - t0
            if elapsed < self.interval:
                self._stop.wait(self.interval - elapsed)


def summarize_telemetry(samples: list[dict], node_filter: set[str] | None = None) -> dict:
    sub = [s for s in samples if s.get("node") in node_filter] if node_filter is not None else samples
    if not sub:
        return {"count": 0}

    def stats(key):
        vals = [s[key] for s in sub if s.get(key) is not None]
        if not vals:
            return None
        return {
            "avg": round(statistics.mean(vals), 2),
            "median": round(statistics.median(vals), 2),
            "max": round(max(vals), 2),
        }

    majflts = [s["majflt"] for s in sub if s.get("majflt") is not None]
    out = {
        "count": len(sub),
        "gpu_util_pct": stats("gpu_util"),
        "mem_util_pct": stats("mem_util"),
        "vram_used_mib": stats("vram_used_mib"),
        "power_w": stats("power_w"),
        "temp_c": stats("temp_c"),
        "sm_mhz": stats("sm_mhz"),
        "proc_rss_mib": stats("VmRSS"),
        "proc_swap_mib": stats("VmSwap"),
        "sys_mem_avail_mib": stats("sys_mem_avail_mib"),
        "sys_swap_used_mib": stats("sys_swap_used_mib"),
    }
    if len(majflts) >= 2:
        out["proc_majflt_delta"] = majflts[-1] - majflts[0]
    return out


async def wait_server_ready(port: int, proc: subprocess.Popen, timeout: float = 180.0) -> float:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/system_stats"
    async with aiohttp.ClientSession() as session:
        while time.monotonic() - t0 < timeout:
            if proc.poll() is not None:
                raise RuntimeError(f"ComfyUI exited prematurely with code {proc.returncode}")
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=2.0)) as resp:
                    if resp.status == 200:
                        return time.monotonic() - t0
            except Exception:
                pass
            await asyncio.sleep(0.5)
    raise TimeoutError(f"ComfyUI did not become ready within {timeout}s")


async def execute_prompt(port: int, prompt: dict, labels: dict, monitor: TelemetryMonitor, run_name: str) -> dict:
    client_id = str(uuid.uuid4())
    base_url = f"http://127.0.0.1:{port}"
    ws_url = f"ws://127.0.0.1:{port}/ws?clientId={client_id}"

    node_timings: list[dict] = []
    step_events: dict[str, list[dict]] = {}
    cached_nodes: list[str] = []
    error_info = None
    active_node = None
    active_node_start = None

    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(ws_url, heartbeat=30.0) as ws:
            monitor.current_node = None
            monitor.start()
            t_submit = time.monotonic()

            async with session.post(f"{base_url}/prompt", json={"prompt": prompt, "client_id": client_id}) as resp:
                resp_text = await resp.text()
                if resp.status != 200:
                    monitor.stop()
                    raise RuntimeError(f"Prompt submission failed ({resp.status}): {resp_text}")
                prompt_id = json.loads(resp_text)["prompt_id"]

            t_exec_start = None
            t_exec_end = None

            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                now = time.monotonic()
                payload = json.loads(msg.data)
                mtype = payload.get("type")
                data = payload.get("data", {})

                if mtype == "execution_start" and data.get("prompt_id") == prompt_id:
                    t_exec_start = now
                elif mtype == "execution_cached" and data.get("prompt_id") == prompt_id:
                    cached_nodes = list(data.get("nodes", []))
                elif mtype == "executing" and data.get("prompt_id") == prompt_id:
                    if active_node is not None and active_node_start is not None:
                        node_timings.append({
                            "node_id": active_node,
                            "label": labels.get(active_node, active_node),
                            "duration_s": round(now - active_node_start, 4),
                        })
                    next_node = data.get("node")
                    if next_node is None:
                        t_exec_end = now
                        monitor.current_node = None
                        break
                    active_node = str(next_node)
                    active_node_start = now
                    monitor.current_node = active_node
                elif mtype == "progress":
                    nid = str(data.get("node") or active_node or "unknown")
                    step_events.setdefault(nid, []).append({
                        "t": now,
                        "value": data.get("value"),
                        "max": data.get("max"),
                    })
                elif mtype == "execution_error" and data.get("prompt_id") == prompt_id:
                    error_info = {
                        "node_id": data.get("node_id"),
                        "node_type": data.get("node_type"),
                        "exception_type": data.get("exception_type"),
                        "exception_message": data.get("exception_message"),
                    }
                    t_exec_end = now
                    break
                elif mtype == "execution_success" and data.get("prompt_id") == prompt_id:
                    if t_exec_end is None:
                        t_exec_end = now
                    break

            samples = monitor.stop()

    total_wall = (t_exec_end or time.monotonic()) - t_submit
    exec_wall = (t_exec_end - t_exec_start) if (t_exec_end and t_exec_start) else total_wall

    sampler_steps = {}
    for nid, evs in step_events.items():
        diffs = []
        for i in range(1, len(evs)):
            if evs[i]["value"] != evs[i - 1]["value"]:
                diffs.append(evs[i]["t"] - evs[i - 1]["t"])
        node_dur = next((n["duration_s"] for n in node_timings if n["node_id"] == nid), None)
        n_steps = evs[-1]["max"] if evs else 0
        # Exclude the first inter-step diff when >= 3 steps exist because step 1 WS event skews it
        steady_diffs = diffs[1:] if len(diffs) >= 3 else diffs
        entry = {
            "label": labels.get(nid, nid),
            "node_duration_s": node_dur,
            "max_steps": n_steps,
            "inter_step_s": [round(d, 4) for d in diffs],
        }
        if steady_diffs:
            entry["steady_step_median_s"] = round(statistics.median(steady_diffs), 4)
            entry["steady_step_avg_s"] = round(statistics.mean(steady_diffs), 4)
        if node_dur and n_steps:
            entry["overall_s_per_step"] = round(node_dur / n_steps, 4)
        sampler_steps[nid] = entry

    sampler_node_ids = set(sampler_steps.keys())
    return {
        "run_name": run_name,
        "error": error_info,
        "exec_wall_s": round(exec_wall, 3),
        "cached_nodes": cached_nodes,
        "node_timings": node_timings,
        "sampler_steps": sampler_steps,
        "telemetry_all": summarize_telemetry(samples),
        "telemetry_samplers": summarize_telemetry(samples, sampler_node_ids) if sampler_node_ids else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--workflow", required=True, choices=["anima", "krea2"])
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--unet", default="anima-aesthetic-v1.1.safetensors")
    ap.add_argument("--comfy-args", default=None, help="Full replacement ComfyUI args string")
    ap.add_argument("--extra-args", default="", help="Extra ComfyUI args appended to default baseline args")
    ap.add_argument("--compile", default=None, choices=[None, "inductor", "cudagraphs"])
    ap.add_argument("--save-img", default=None, help="Copy final run PNG to this path for fidelity check")
    ap.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env vars for ComfyUI")
    args = ap.parse_args()

    os.makedirs(AB_DIR, exist_ok=True)
    log_path = os.path.join(AB_DIR, f"{args.name}.log")
    out_json_path = os.path.join(AB_DIR, f"{args.name}.json")

    if args.comfy_args is not None:
        comfy_args = shlex.split(args.comfy_args)
    else:
        comfy_args = list(DEFAULT_BASE_ARGS) + shlex.split(args.extra_args)

    cmd = [COMFY_PYTHON, "main.py", *comfy_args, "--listen", "127.0.0.1", "--port", str(args.port)]
    print(f"[{args.name}] Starting: {' '.join(cmd)}", flush=True)

    env = os.environ.copy()
    env["HOME"] = ROOT_DIR
    env["TRITON_CACHE_DIR"] = os.path.join(ROOT_DIR, ".triton", "cache")
    env["XDG_CACHE_HOME"] = os.path.join(ROOT_DIR, ".cache")
    env["CUDA_CACHE_PATH"] = os.path.join(ROOT_DIR, ".nv", "ComputeCache")
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    log_file = open(log_path, "w")
    proc = subprocess.Popen(cmd, cwd=COMFY_DIR, env=env, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)

    tmp_prefix = f"_bench_{args.name}_tmp"
    results = {
        "name": args.name,
        "workflow": args.workflow,
        "unet": args.unet if args.workflow == "anima" else "krea2_hybrid_int8_convrot",
        "compile": args.compile,
        "comfy_args": comfy_args,
        "extra_env": args.env,
        "runs": [],
    }

    try:
        startup_s = asyncio.run(wait_server_ready(args.port, proc, timeout=180.0))
        results["server_startup_s"] = round(startup_s, 3)
        print(f"[{args.name}] Ready in {startup_s:.2f}s", flush=True)
        monitor = TelemetryMonitor(proc.pid, interval=0.25)

        if args.workflow == "anima":
            run_specs = [
                ("run1_cold", 60324632596895, ANIMA_BASE_PROMPT),
                ("run2_warm", 60324632596896, ANIMA_BASE_PROMPT),
                ("run3_warm_new_prompt", 60324632596897, ANIMA_BASE_PROMPT + ", soft lighting"),
            ][:args.runs]
            for idx, (rname, seed, pos) in enumerate(run_specs):
                save_pref = tmp_prefix if (args.save_img and idx == len(run_specs) - 1) else None
                prompt, labels = build_anima_prompt(
                    seed=seed, positive_text=pos, unet_name=args.unet,
                    compile_backend=args.compile, save_prefix=save_pref,
                )
                print(f"[{args.name}] {rname}...", flush=True)
                res = asyncio.run(execute_prompt(args.port, prompt, labels, monitor, rname))
                results["runs"].append(res)
                print(f"[{args.name}] {rname} DONE in {res['exec_wall_s']:.2f}s (err={res['error']})", flush=True)
                if res["error"]:
                    break
        else:
            run_specs = [
                ("run1_cold", 715870710800203, 398243805416209),
                ("run2_warm", 715870710800204, 398243805416209),
                ("run3_warm_new_prompt", 715870710800205, 398243805416210),
            ][:args.runs]
            for rname, seed, cap_seed in run_specs:
                prompt, labels = build_krea2_prompt(
                    seed=seed, capgen_seed=cap_seed, filename_prefix=tmp_prefix,
                    compile_backend=args.compile,
                )
                print(f"[{args.name}] {rname}...", flush=True)
                res = asyncio.run(execute_prompt(args.port, prompt, labels, monitor, rname))
                results["runs"].append(res)
                print(f"[{args.name}] {rname} DONE in {res['exec_wall_s']:.2f}s (err={res['error']})", flush=True)
                if res["error"]:
                    break

        if args.save_img:
            matches = sorted(glob.glob(os.path.join(COMFY_DIR, "output", f"{tmp_prefix}*.png")))
            if matches:
                os.makedirs(os.path.dirname(args.save_img), exist_ok=True)
                shutil.copy2(matches[-1], args.save_img)
                results["saved_image"] = args.save_img

    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_file.close()
        for path in glob.glob(os.path.join(COMFY_DIR, "output", f"{tmp_prefix}*")):
            try:
                os.remove(path)
            except OSError:
                pass

    with open(out_json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[{args.name}] Saved {out_json_path}", flush=True)


if __name__ == "__main__":
    main()

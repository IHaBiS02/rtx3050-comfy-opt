#!/usr/bin/env python3
"""Baseline benchmark runner for ComfyUI workflows with per-node timing and GPU/RAM telemetry."""

import argparse
import asyncio
import copy
import glob
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import uuid

import aiohttp

COMFY_DIR = "/run/host/home/justpain02/distrobox/comfyui-home/ComfyUI"
COMFY_PYTHON = os.path.join(COMFY_DIR, ".venv/bin/python")
SCRATCH_DIR = "/home/justpain02/distrobox/comfyui-home/.gemini/antigravity-cli/brain/c84208ae-155f-4962-bf06-3933589b61d3/scratch"

# Exact args from /home/justpain02/.local/bin/comfyui-launch
BASE_COMFY_ARGS = [
    "--enable-manager",
    "--preview-method",
    "auto",
    "--use-ck-attention",
    "--fast",
    "fp16_accumulation",
]


def build_anima_prompt(seed: int, positive_text: str) -> tuple[dict, dict]:
    """Exact API prompt representation of `anima workflow.json`."""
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
            "inputs": {
                "vae_name": "qwen_image_vae.safetensors",
            },
        },
        "44": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": "anima-aesthetic-v1.1.safetensors",
                "weight_dtype": "default",
            },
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
            "inputs": {
                "width": ["54", 0],
                "height": ["54", 1],
                "batch_size": 1,
            },
        },
        "11": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["45", 0],
                "text": positive_text,
            },
        },
        "12": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["45", 0],
                "text": "",
            },
        },
        "19": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["44", 0],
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
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["19", 0],
                "vae": ["15", 0],
            },
        },
        "1": {
            "class_type": "PreviewImage",
            "inputs": {
                "images": ["8", 0],
            },
        },
    }
    labels = {
        "45": "CLIPLoader (qwen_3_06b_base)",
        "15": "VAELoader (qwen_image_vae)",
        "44": "UNETLoader (anima-aesthetic-v1.1)",
        "54": "ResolutionSelector (3:4, 1.2MP, x16)",
        "28": "EmptyLatentImage",
        "11": "CLIPTextEncode (Positive)",
        "12": "CLIPTextEncode (Negative)",
        "19": "KSampler (24 steps, cfg=1, res_multistep/simple)",
        "8": "VAEDecode",
        "1": "PreviewImage",
    }
    return prompt, labels


def build_krea2_prompt(seed: int, capgen_seed: int, filename_prefix: str) -> tuple[dict, dict]:
    """Exact API prompt representation of `Krea2 anima workflow.json`."""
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
            "inputs": {
                "vae_name": "qwen_image_vae.safetensors",
            },
        },
        "4": {
            "class_type": "PrimitiveInt",
            "inputs": {
                "value": 1536,
            },
        },
        "5": {
            "class_type": "PrimitiveInt",
            "inputs": {
                "value": 1024,
            },
        },
        "21": {
            "class_type": "PrimitiveInt",
            "inputs": {
                "value": seed,
            },
        },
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
        "7": {
            "class_type": "PreviewAny",
            "inputs": {
                "source": ["6", 1],
            },
        },
        "12": {
            "class_type": "PreviewAny",
            "inputs": {
                "source": ["6", 0],
            },
        },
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
            "inputs": {
                "clip": ["2", 0],
                "text": ["6", 0],
            },
        },
        "10": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["2", 0],
                "text": "",
            },
        },
        "11": {
            "class_type": "EmptyLatentImage",
            "inputs": {
                "width": ["4", 0],
                "height": ["5", 0],
                "batch_size": 1,
            },
        },
        "13": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["8", 0],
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
            "inputs": {
                "conditioning": ["9", 0],
            },
        },
        "20": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["18", 0],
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
        },
        "14": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["20", 0],
                "vae": ["3", 0],
            },
        },
        "15": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["14", 0],
                "filename_prefix": filename_prefix,
            },
        },
    }
    labels = {
        "1": "UNETLoader (krea2_raw_int8_convrot)",
        "2": "CLIPLoader (qwen3vl_4b_int8_convrot)",
        "3": "VAELoader (qwen_image_vae)",
        "4": "PrimitiveInt (Width=1536)",
        "5": "PrimitiveInt (Height=1024)",
        "21": "PrimitiveInt (Seed)",
        "6": "Krea2AnimeCapgen",
        "7": "PreviewAny (Tag info)",
        "12": "PreviewAny (Caption)",
        "8": "ModelSamplingFlux (Raw)",
        "9": "CLIPTextEncode (Positive)",
        "10": "CLIPTextEncode (Negative)",
        "11": "EmptyLatentImage (1536x1024)",
        "13": "KSamplerAdvanced (Raw steps 0-2, cfg=2.5)",
        "17": "UNETLoader (krea2_turbo_int8_convrot)",
        "18": "ModelSamplingFlux (Turbo)",
        "19": "ConditioningZeroOut",
        "20": "KSamplerAdvanced (Turbo steps 2-8, cfg=1.0)",
        "14": "VAEDecode",
        "15": "SaveImage",
    }
    return prompt, labels


def read_proc_mem(pid: int) -> dict:
    info = {}
    try:
        with open(f"/proc/{pid}/status", "r") as f:
            for line in f:
                if line.startswith(("VmRSS:", "VmSize:", "VmSwap:", "VmHWM:")):
                    k, v = line.split(":", 1)
                    info[k] = int(v.strip().split()[0]) / 1024.0  # MiB
    except OSError:
        pass
    try:
        with open(f"/proc/{pid}/stat", "r") as f:
            parts = f.read().split()
            info["majflt"] = int(parts[11])
            info["minflt"] = int(parts[9])
    except (OSError, IndexError, ValueError):
        pass
    try:
        meminfo = {}
        with open("/proc/meminfo", "r") as f:
            for line in f:
                k, v = line.split(":", 1)
                meminfo[k] = int(v.strip().split()[0]) / 1024.0  # MiB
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
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.free,power.draw,temperature.gpu,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current",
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
                    "vram_free_mib": _f(parts[3]),
                    "power_w": _f(parts[4]),
                    "temp_c": _f(parts[5]),
                    "sm_mhz": _f(parts[6]),
                    "mem_mhz": _f(parts[7]),
                    "pcie_gen": _f(parts[8]),
                    "pcie_width": _f(parts[9]),
                })
            except Exception:
                pass
            sample.update(read_proc_mem(self.pid))
            self.samples.append(sample)
            elapsed = time.monotonic() - t0
            if elapsed < self.interval:
                self._stop.wait(self.interval - elapsed)


def summarize_telemetry(samples: list[dict], node_filter: set[str] | None = None) -> dict:
    if node_filter is not None:
        sub = [s for s in samples if s.get("node") in node_filter]
    else:
        sub = samples
    if not sub:
        return {"count": 0}

    def stats(key):
        vals = [s[key] for s in sub if s.get(key) is not None]
        if not vals:
            return None
        return {
            "avg": round(statistics.mean(vals), 2),
            "median": round(statistics.median(vals), 2),
            "min": round(min(vals), 2),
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
        "mem_mhz": stats("mem_mhz"),
        "pcie_gen": stats("pcie_gen"),
        "pcie_width": stats("pcie_width"),
        "proc_rss_mib": stats("VmRSS"),
        "proc_swap_mib": stats("VmSwap"),
        "sys_mem_avail_mib": stats("sys_mem_avail_mib"),
        "sys_swap_used_mib": stats("sys_swap_used_mib"),
    }
    if len(majflts) >= 2:
        out["proc_majflt_delta"] = majflts[-1] - majflts[0]
    return out


async def wait_server_ready(port: int, proc: subprocess.Popen, timeout: float = 180.0) -> tuple[float, dict]:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/system_stats"
    async with aiohttp.ClientSession() as session:
        while time.monotonic() - t0 < timeout:
            if proc.poll() is not None:
                raise RuntimeError(f"ComfyUI exited prematurely with code {proc.returncode}")
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=2.0)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return time.monotonic() - t0, data
            except Exception:
                pass
            await asyncio.sleep(0.5)
    raise TimeoutError(f"ComfyUI did not become ready within {timeout}s")


async def execute_prompt(
    port: int,
    prompt: dict,
    labels: dict,
    monitor: TelemetryMonitor,
    run_name: str,
) -> dict:
    client_id = str(uuid.uuid4())
    base_url = f"http://127.0.0.1:{port}"
    ws_url = f"ws://127.0.0.1:{port}/ws?clientId={client_id}"

    node_timings: list[dict] = []
    step_events: dict[str, list[dict]] = {}
    cached_nodes: list[str] = []
    error_info = None
    active_node = None
    active_node_start = None
    prompt_id = None

    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(ws_url, heartbeat=30.0) as ws:
            monitor.current_node = None
            monitor.start()
            t_submit = time.monotonic()

            async with session.post(
                f"{base_url}/prompt",
                json={"prompt": prompt, "client_id": client_id},
            ) as resp:
                resp_text = await resp.text()
                if resp.status != 200:
                    monitor.stop()
                    raise RuntimeError(f"Prompt submission failed ({resp.status}): {resp_text}")
                resp_json = json.loads(resp_text)
                prompt_id = resp_json["prompt_id"]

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
                    error_info = data
                    t_exec_end = now
                    break
                elif mtype == "execution_success" and data.get("prompt_id") == prompt_id:
                    if t_exec_end is None:
                        t_exec_end = now
                    break

            samples = monitor.stop()

            # Fetch history for outputs / metadata
            history_entry = None
            try:
                async with session.get(f"{base_url}/history/{prompt_id}") as hresp:
                    if hresp.status == 200:
                        hdata = await hresp.json()
                        history_entry = hdata.get(prompt_id)
            except Exception:
                pass

    total_wall = (t_exec_end or time.monotonic()) - t_submit
    exec_wall = (t_exec_end - t_exec_start) if (t_exec_end and t_exec_start) else total_wall

    # Compute per-step stats for sampler nodes
    sampler_steps = {}
    for nid, evs in step_events.items():
        # Filter deduplicated progress steps in order
        # First step duration = evs[0].t - node_start; subsequent step durations = diff(t)
        node_start_ts = None
        # Estimate from first event and total node duration
        diffs = []
        for i in range(1, len(evs)):
            if evs[i]["value"] != evs[i - 1]["value"]:
                diffs.append(evs[i]["t"] - evs[i - 1]["t"])
        node_dur = next((n["duration_s"] for n in node_timings if n["node_id"] == nid), None)
        n_steps = evs[-1]["max"] if evs else 0
        done_steps = len({e["value"] for e in evs if e.get("value") is not None})
        step_summary = {
            "label": labels.get(nid, nid),
            "node_duration_s": node_dur,
            "steps_reported": done_steps,
            "max_steps": n_steps,
        }
        if diffs:
            step_summary["inter_step_s"] = [round(d, 4) for d in diffs]
            step_summary["steady_step_avg_s"] = round(statistics.mean(diffs), 4)
            step_summary["steady_step_median_s"] = round(statistics.median(diffs), 4)
            step_summary["steady_it_per_s"] = round(1.0 / statistics.mean(diffs), 4) if statistics.mean(diffs) > 0 else None
        if node_dur and n_steps:
            step_summary["overall_s_per_step"] = round(node_dur / n_steps, 4)
            step_summary["overall_it_per_s"] = round(n_steps / node_dur, 4)
        sampler_steps[nid] = step_summary

    sampler_node_ids = set(sampler_steps.keys())
    return {
        "run_name": run_name,
        "prompt_id": prompt_id,
        "error": error_info,
        "total_wall_s": round(total_wall, 3),
        "exec_wall_s": round(exec_wall, 3),
        "cached_nodes": cached_nodes,
        "node_timings": node_timings,
        "sampler_steps": sampler_steps,
        "telemetry_all": summarize_telemetry(samples),
        "telemetry_samplers": summarize_telemetry(samples, sampler_node_ids) if sampler_node_ids else None,
        "outputs": history_entry.get("outputs") if history_entry else None,
    }


def run_benchmark(workflow: str, port: int, runs: int):
    os.makedirs(SCRATCH_DIR, exist_ok=True)
    log_path = os.path.join(SCRATCH_DIR, f"server_{workflow}.log")
    out_json_path = os.path.join(SCRATCH_DIR, f"baseline_{workflow}.json")

    cmd = [COMFY_PYTHON, "main.py", *BASE_COMFY_ARGS, "--listen", "127.0.0.1", "--port", str(port)]
    print(f"[{workflow}] Starting ComfyUI: {' '.join(cmd)}", flush=True)
    log_file = open(log_path, "w")
    env = os.environ.copy()
    writable_home = "/run/host/home/justpain02/distrobox/comfyui-home"
    env["HOME"] = writable_home
    env["TRITON_CACHE_DIR"] = os.path.join(writable_home, ".triton", "cache")
    env["XDG_CACHE_HOME"] = os.path.join(writable_home, ".cache")
    env["CUDA_CACHE_PATH"] = os.path.join(writable_home, ".nv", "ComputeCache")
    proc = subprocess.Popen(
        cmd,
        cwd=COMFY_DIR,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    tmp_prefix = f"_bench_{workflow}_tmp"
    results = {
        "workflow": workflow,
        "launch_args": BASE_COMFY_ARGS,
        "server_log": log_path,
        "runs": [],
    }

    try:
        startup_s, sys_stats = asyncio.run(wait_server_ready(port, proc, timeout=180.0))
        results["server_startup_s"] = round(startup_s, 3)
        results["system_stats"] = sys_stats
        print(f"[{workflow}] Server ready in {startup_s:.2f}s", flush=True)

        monitor = TelemetryMonitor(proc.pid, interval=0.25)

        if workflow == "anima":
            base_pos = (
                "masterpiece, best quality, 1girl, hina \\(dress\\) \\(blue archive\\), "
                "blue archive, horns, white hair, purple eyes, purple dress, strapless dress, "
                "earrings, necklace, jewelry, elbow gloves, halo, demon wings, standing, indoors, "
                "from side, blush, shy"
            )
            alt_pos = base_pos + ", soft lighting"
            run_specs = [
                ("run1_cold", 60324632596895, base_pos),
                ("run2_warm_same_prompt", 60324632596896, base_pos),
                ("run3_warm_new_prompt", 60324632596897, alt_pos),
            ][:runs]

            for run_name, seed, pos in run_specs:
                prompt, labels = build_anima_prompt(seed=seed, positive_text=pos)
                print(f"[{workflow}] Executing {run_name} (seed={seed})...", flush=True)
                res = asyncio.run(execute_prompt(port, prompt, labels, monitor, run_name))
                results["runs"].append(res)
                print(
                    f"[{workflow}] {run_name} DONE in {res['exec_wall_s']:.2f}s "
                    f"(error={res['error'] is not None})",
                    flush=True,
                )
                if res["error"]:
                    break

        elif workflow == "krea2":
            run_specs = [
                ("run1_cold", 715870710800203, 398243805416209),
                ("run2_warm_same_prompt", 715870710800204, 398243805416209),
                ("run3_warm_new_prompt", 715870710800205, 398243805416210),
            ][:runs]

            for run_name, seed, cap_seed in run_specs:
                prompt, labels = build_krea2_prompt(
                    seed=seed,
                    capgen_seed=cap_seed,
                    filename_prefix=tmp_prefix,
                )
                print(
                    f"[{workflow}] Executing {run_name} (seed={seed}, capgen_seed={cap_seed})...",
                    flush=True,
                )
                res = asyncio.run(execute_prompt(port, prompt, labels, monitor, run_name))
                results["runs"].append(res)
                print(
                    f"[{workflow}] {run_name} DONE in {res['exec_wall_s']:.2f}s "
                    f"(error={res['error'] is not None})",
                    flush=True,
                )
                if res["error"]:
                    break
        else:
            raise ValueError(f"Unknown workflow: {workflow}")

    finally:
        # Cleanly terminate ComfyUI server
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_file.close()

        # Clean up temporary benchmark images in ComfyUI/output
        for path in glob.glob(os.path.join(COMFY_DIR, "output", f"{tmp_prefix}*")):
            try:
                os.remove(path)
            except OSError:
                pass

    with open(out_json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[{workflow}] Saved results to {out_json_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workflow", required=True, choices=["anima", "krea2"])
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    run_benchmark(args.workflow, args.port, args.runs)

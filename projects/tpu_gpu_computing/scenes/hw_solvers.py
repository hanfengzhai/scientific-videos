"""Authoritative double-precision numerical hardware and quantum computing models plus Manim helpers.

Every 3D chip power surface, die silicon budget, CPU pipeline IPC, cache AMAT,
Amdahl speedup curve, SIMT warp divergence and latency hiding timeline, GPU SM
register/shared-memory occupancy curve, 3D cycle-accurate TPU systolic array
wave, GPU Tensor Core vs TPU MXU tile efficiency, memory coalescing and 32-bank
conflict map, Roofline ceiling across CPU/GPU/TPU, SRAM tiling and exact online
softmax FlashAttention, bit-level IEEE/ML floating-point quantization and
cancellation study, mixed-precision iterative refinement, Kahan/FP32 summation,
3D torus vs fat-tree scaling, alpha-beta Ring vs Tree AllReduce, ZeRO memory
sharding, 1F1B vs GPipe pipeline schedules, compiler kernel fusion, 3D Bloch
sphere unitary gate evolution, Grover amplitude boost, decoherence fidelity,
surface-code threshold logical error scaling, and 4-chip workload advisor is
computed directly by these double-precision NumPy kernels.
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# 1. CPU Architecture: Clock Power Wall, Die Budgets, Pipeline, Cache, Amdahl
# ---------------------------------------------------------------------------

class CpuArchitectureModel:
    """Thermal clock power wall, silicon die area budgets, pipeline, cache, and Amdahl's law."""

    DIE_BUDGETS = {
        "cpu": {"label": "Server CPU", "control": 0.28, "sram": 0.42, "vector": 0.14, "matrix": 0.02, "io": 0.14},
        "gpu": {"label": "Datacenter GPU", "control": 0.12, "sram": 0.24, "vector": 0.24, "matrix": 0.24, "io": 0.16},
        "tpu": {"label": "Google TPU", "control": 0.04, "sram": 0.30, "vector": 0.10, "matrix": 0.40, "io": 0.16},
    }

    @staticmethod
    def core_power_w(freq_ghz, base_freq_ghz=2.0, base_core_w=9.0):
        f = np.asarray(freq_ghz, dtype=float)
        ratio = np.maximum(f, 0.2) / float(base_freq_ghz)
        return np.where(f <= base_freq_ghz, base_core_w * (ratio ** 1.4), base_core_w * (ratio ** 3.2))

    @staticmethod
    def evaluate_power_wall(freq_ghz=4.0, num_cores=1, thermal_limit_w=160.0):
        f = float(freq_ghz)
        p_core = float(CpuArchitectureModel.core_power_w(f))
        total_w = float(num_cores) * p_core
        single_work = f / 2.0
        total_work = float(num_cores) * single_work
        ratio_lim = float(thermal_limit_w) / max(1e-9, float(num_cores) * 9.0)
        max_f = 2.0 * (ratio_lim ** (1.0 / 3.2)) if ratio_lim >= 1.0 else 2.0 * (ratio_lim ** (1.0 / 1.4))
        return {
            "freq_ghz": f,
            "num_cores": int(num_cores),
            "per_core_w": p_core,
            "total_power_w": total_w,
            "throughput": total_work,
            "overheated": bool(total_w > float(thermal_limit_w)),
            "max_safe_freq_ghz": float(max_f),
            "thermal_limit_w": float(thermal_limit_w),
        }

    @staticmethod
    def power_wall_curves(freqs_ghz=None, thermal_limit_w=160.0):
        if freqs_ghz is None:
            freqs_ghz = np.linspace(1.5, 5.5, 81)
        fs = np.asarray(freqs_ghz, dtype=float)
        p1 = CpuArchitectureModel.core_power_w(fs)
        p16 = 16.0 * p1
        return {
            "freqs": fs,
            "power_1core": p1,
            "power_16core": p16,
            "work_1core": fs / 2.0,
            "work_16core": 16.0 * (fs / 2.0),
            "thermal_limit_w": float(thermal_limit_w),
        }

    @staticmethod
    def evaluate_pipeline(mispredict_pct=0.0, stages=5):
        prob = max(0.0, min(1.0, float(mispredict_pct) / 100.0))
        flush_penalty = max(1, int(stages) - 2)
        cpi = 1.0 + prob * float(flush_penalty)
        ipc = 1.0 / cpi
        bubble_pct = (1.0 - ipc) * 100.0
        return {
            "stages": int(stages),
            "mispredict_pct": float(mispredict_pct),
            "flush_penalty": int(flush_penalty),
            "cpi": float(cpi),
            "ipc": float(ipc),
            "bubble_pct": float(bubble_pct),
        }

    @staticmethod
    def evaluate_cache_amat(hit_rates=None, l1_cycles=4.0, ram_cycles=200.0):
        if hit_rates is None:
            hit_rates = np.linspace(0.50, 0.995, 60)
        hr = np.asarray(hit_rates, dtype=float)
        miss = 1.0 - hr
        amat = float(l1_cycles) + miss * float(ram_cycles)
        speedup = float(ram_cycles) / np.maximum(1e-9, amat)
        return {
            "hit_rates": hr,
            "miss_rates": miss,
            "amat_cycles": amat,
            "speedup_vs_ram": speedup,
            "l1_cycles": float(l1_cycles),
            "ram_cycles": float(ram_cycles),
        }

    @staticmethod
    def amdahl_curves(parallel_fracs=(0.50, 0.75, 0.90, 0.95, 0.99), cores=None):
        if cores is None:
            cores = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024], dtype=float)
        p_arr = np.asarray(cores, dtype=float)
        curves = {}
        ceilings = {}
        for f in parallel_fracs:
            fv = float(f)
            curves[fv] = 1.0 / ((1.0 - fv) + fv / p_arr)
            ceilings[fv] = 1.0 / max(1e-12, 1.0 - fv)
        return {"cores": p_arr, "curves": curves, "ceilings": ceilings}


def evaluate_power_wall(freq_ghz=4.0, num_cores=1, thermal_limit_w=160.0):
    return CpuArchitectureModel.evaluate_power_wall(freq_ghz, num_cores, thermal_limit_w)


def power_wall_curves(freqs_ghz=None, thermal_limit_w=160.0):
    return CpuArchitectureModel.power_wall_curves(freqs_ghz, thermal_limit_w)


def evaluate_pipeline(mispredict_pct=0.0, stages=5):
    return CpuArchitectureModel.evaluate_pipeline(mispredict_pct, stages)


def evaluate_cache_amat(hit_rates=None, l1_cycles=4.0, ram_cycles=200.0):
    return CpuArchitectureModel.evaluate_cache_amat(hit_rates, l1_cycles, ram_cycles)


def amdahl_curves(parallel_fracs=(0.50, 0.75, 0.90, 0.95, 0.99), cores=None):
    return CpuArchitectureModel.amdahl_curves(parallel_fracs, cores)


# ---------------------------------------------------------------------------
# 2. GPU & TPU Parallel Math: Warps, Occupancy, Systolic Arrays, Tensor Cores
# ---------------------------------------------------------------------------

class GpuTpuArchitectureModel:
    """Published dense hardware specs, SIMT warp scheduler, SM occupancy, and systolic MXU."""

    PRECISION_BYTES = {"fp64": 8, "fp32": 4, "tf32": 4, "bf16": 2, "fp16": 2, "fp8": 1}

    HARDWARE_SPECS = {
        "server_cpu": {
            "name": "64-Core Server CPU", "short": "CPU", "arch": "cpu",
            "peak_tflops": {"fp64": 4.5, "fp32": 9.0, "tf32": 9.0, "bf16": 18.0, "fp16": 18.0, "fp8": 18.0},
            "hbm_tbps": 0.46, "hbm_gb": 512.0, "sram_mb": 256.0, "link_gbps": 64.0,
            "tile": (4, 4, 4), "base_eff": 0.72, "irreg_sens": 0.10, "native_fp64": True,
        },
        "a100": {
            "name": "A100 80GB SXM", "short": "A100", "arch": "gpu",
            "peak_tflops": {"fp64": 19.5, "fp32": 19.5, "tf32": 156.0, "bf16": 312.0, "fp16": 312.0, "fp8": 312.0},
            "hbm_tbps": 2.039, "hbm_gb": 80.0, "sram_mb": 40.0, "link_gbps": 600.0,
            "tile": (16, 8, 16), "base_eff": 0.80, "irreg_sens": 0.35, "native_fp64": True,
        },
        "h100": {
            "name": "H100 80GB SXM", "short": "H100", "arch": "gpu",
            "peak_tflops": {"fp64": 67.0, "fp32": 67.0, "tf32": 495.0, "bf16": 989.0, "fp16": 989.0, "fp8": 1979.0},
            "hbm_tbps": 3.35, "hbm_gb": 80.0, "sram_mb": 50.0, "link_gbps": 900.0,
            "tile": (16, 8, 16), "base_eff": 0.82, "irreg_sens": 0.35, "native_fp64": True,
        },
        "b200": {
            "name": "B200 192GB SXM", "short": "B200", "arch": "gpu",
            "peak_tflops": {"fp64": 40.0, "fp32": 80.0, "tf32": 1125.0, "bf16": 2250.0, "fp16": 2250.0, "fp8": 4500.0},
            "hbm_tbps": 8.0, "hbm_gb": 192.0, "sram_mb": 126.0, "link_gbps": 1800.0,
            "tile": (16, 8, 16), "base_eff": 0.84, "irreg_sens": 0.35, "native_fp64": True,
        },
        "tpu_v5e": {
            "name": "TPU v5e", "short": "TPU v5e", "arch": "tpu",
            "peak_tflops": {"fp64": 1.5, "fp32": 49.2, "tf32": 98.5, "bf16": 197.0, "fp16": 197.0, "fp8": 393.0},
            "hbm_tbps": 0.819, "hbm_gb": 16.0, "sram_mb": 128.0, "link_gbps": 400.0,
            "tile": (128, 128, 128), "base_eff": 0.90, "irreg_sens": 0.78, "native_fp64": False,
        },
        "tpu_v5p": {
            "name": "TPU v5p", "short": "TPU v5p", "arch": "tpu",
            "peak_tflops": {"fp64": 3.5, "fp32": 114.8, "tf32": 229.5, "bf16": 459.0, "fp16": 459.0, "fp8": 918.0},
            "hbm_tbps": 2.765, "hbm_gb": 95.0, "sram_mb": 256.0, "link_gbps": 600.0,
            "tile": (128, 128, 128), "base_eff": 0.90, "irreg_sens": 0.78, "native_fp64": False,
        },
    }

    @staticmethod
    def simulate_warp_execution(branch_prob=0.25, resident_warps=8, mem_latency=24, num_cycles=40):
        warp_size = 32
        p = max(0.0, min(1.0, float(branch_prob)))
        lanes_b = int(round(p * warp_size))
        lanes_a = warp_size - lanes_b
        divergent = (lanes_a > 0) and (lanes_b > 0)
        program = (
            [("masked", lanes_a), ("masked", lanes_b), ("issue", warp_size // 2)]
            if divergent
            else [("active", 32), ("active", 32), ("issue", 32)]
        )
        n_work = len(program)
        nw = max(1, int(resident_warps))
        pcs = [0] * nw
        stalls = [0] * nw
        timeline = [["ready"] * int(num_cycles) for _ in range(nw)]
        next_w = 0
        issued = 0
        useful_lanes = 0

        for cyc in range(int(num_cycles)):
            for w in range(nw):
                if stalls[w] > 0:
                    stalls[w] -= 1
            chosen = -1
            for off in range(nw):
                w = (next_w + off) % nw
                if stalls[w] == 0:
                    chosen = w
                    break
            for w in range(nw):
                if w == chosen:
                    st, ln = program[pcs[w]]
                    timeline[w][cyc] = st
                    issued += 1
                    useful_lanes += ln
                    pcs[w] = (pcs[w] + 1) % n_work
                    if st == "issue":
                        stalls[w] = int(mem_latency) + 1
                        next_w = (w + 1) % nw
                elif stalls[w] > 0:
                    timeline[w][cyc] = "stalled"
                else:
                    timeline[w][cyc] = "ready"

        issue_util = float(issued) / float(num_cycles)
        branch_eff = 0.5 if divergent else 1.0
        eff_eff = issue_util * branch_eff if divergent else float(useful_lanes) / float(int(num_cycles) * warp_size)
        warps_req = int(math.ceil(float(mem_latency) / float(n_work))) + 1
        littles_util = min(1.0, float(nw * n_work) / float(n_work + int(mem_latency)))
        return {
            "warp_size": warp_size,
            "lanes_a": lanes_a,
            "lanes_b": lanes_b,
            "divergent": divergent,
            "eta_warp": branch_eff,
            "issue_utilization": issue_util,
            "effective_efficiency": eff_eff,
            "littles_utilization": littles_util,
            "warps_required": warps_req,
            "timeline": timeline,
        }

    @staticmethod
    def compute_sm_occupancy(threads_per_block=256, regs_per_thread=32, smem_kb=0.0,
                             max_warps=64, max_blocks=32, reg_file=65536,
                             reg_granularity=256, max_smem_kb=228.0):
        warp_size = 32
        tb = max(1, min(1024, int(threads_per_block)))
        r = max(0, min(255, int(regs_per_thread)))
        sb = max(0.0, float(smem_kb))
        warps_per_block = int(math.ceil(tb / float(warp_size)))
        b_threads = min(int(max_warps) // warps_per_block, (int(max_warps) * warp_size) // tb)
        if r == 0:
            regs_per_warp = 0
            b_regs = int(max_blocks)
        else:
            regs_per_warp = int(math.ceil((r * warp_size) / float(reg_granularity))) * int(reg_granularity)
            b_regs = int(reg_file) // (regs_per_warp * warps_per_block)
        b_smem = int(math.floor(float(max_smem_kb) / sb)) if sb > 0.0 else int(max_blocks)
        active_blocks = max(0, min(b_threads, b_regs, b_smem, int(max_blocks)))
        active_warps = active_blocks * warps_per_block
        occ = max(0.0, min(1.0, float(active_warps) / float(max_warps)))
        if active_blocks == b_smem and sb > 0.0 and b_smem < b_threads and b_smem <= b_regs:
            limiter = "Shared Mem"
        elif active_blocks == b_regs and r > 0 and b_regs < b_threads:
            limiter = "Registers"
        elif active_blocks == int(max_blocks) and int(max_blocks) < b_threads:
            limiter = "Block Cap"
        else:
            limiter = "Threads"
        return {
            "active_blocks": active_blocks,
            "active_warps": active_warps,
            "warps_per_block": warps_per_block,
            "max_warps": int(max_warps),
            "occupancy": occ,
            "limiter": limiter,
            "b_threads": b_threads,
            "b_regs": b_regs,
            "b_smem": b_smem,
        }

    @staticmethod
    def occupancy_sweeps(threads_per_block=256):
        regs = np.arange(16, 161, 1, dtype=int)
        occ_regs = np.array([
            GpuTpuArchitectureModel.compute_sm_occupancy(threads_per_block=threads_per_block, regs_per_thread=int(r), smem_kb=16.0)["occupancy"]
            for r in regs
        ], dtype=float)
        smems = np.arange(0.0, 229.0, 1.0, dtype=float)
        occ_smem = np.array([
            GpuTpuArchitectureModel.compute_sm_occupancy(threads_per_block=threads_per_block, regs_per_thread=32, smem_kb=float(s))["occupancy"]
            for s in smems
        ], dtype=float)
        return {"regs": regs, "occ_regs": occ_regs, "smems_kb": smems, "occ_smem": occ_smem}

    @staticmethod
    def simulate_systolic_array(n=4, m=6, bytes_per_elem=2):
        ni, mi = int(n), int(m)
        A = np.array([[((i * 2 + k + 1) % 3) + 1 for k in range(ni)] for i in range(mi)], dtype=float)
        B = np.array([[((k + j * 2) % 3) + 1 for j in range(ni)] for k in range(ni)], dtype=float)
        C_exact = A @ B
        total_cycles = 2 * ni + mi - 1
        partial = np.zeros((mi, ni), dtype=float)
        C = np.zeros((mi, ni), dtype=float)
        snapshots = []
        active_pe_cycles = 0

        for t in range(total_cycles):
            active_mask = np.zeros((ni, ni), dtype=bool)
            psum_grid = np.zeros((ni, ni), dtype=float)
            for r in range(ni):
                for c in range(ni):
                    out_row = t - r - c
                    if 0 <= out_row < mi:
                        active_mask[r, c] = True
                        active_pe_cycles += 1
                        partial[out_row, c] += A[out_row, r] * B[r, c]
                        psum_grid[r, c] = partial[out_row, c]
                        if r == ni - 1:
                            C[out_row, c] = partial[out_row, c]
            snapshots.append({
                "cycle": t,
                "active_mask": active_mask,
                "psum_grid": psum_grid,
                "active_count": int(np.sum(active_mask)),
            })

        max_err = float(np.max(np.abs(C - C_exact)))
        util_analytic = float(mi) / float(total_cycles)
        util_sim = float(active_pe_cycles) / float(ni * ni * total_cycles)
        fill_drain_ratio = float(2 * ni - 1) / float(total_cycles)
        reuse_i = float(ni) / float(bytes_per_elem)
        return {
            "N": ni, "M": mi, "A": A, "B": B, "C": C, "C_exact": C_exact,
            "max_abs_err": max_err,
            "total_cycles": total_cycles,
            "utilization": util_analytic,
            "simulated_utilization": util_sim,
            "fill_drain_ratio": fill_drain_ratio,
            "reuse_intensity": reuse_i,
            "snapshots": snapshots,
        }

    @staticmethod
    def tile_padding_comparison(dims=None):
        if dims is None:
            dims = np.arange(16, 385, 1, dtype=int)
        ds = np.asarray(dims, dtype=float)
        pad_gpu = np.ceil(ds / 16.0) * 16.0
        pad_tpu = np.ceil(ds / 128.0) * 128.0
        eff_gpu = (ds * ds) / (pad_gpu * pad_gpu)
        eff_tpu = (ds * ds) / (pad_tpu * pad_tpu)
        return {"dims": ds, "eff_gpu_16": eff_gpu, "eff_tpu_128": eff_tpu}


def simulate_warp_execution(branch_prob=0.25, resident_warps=8, mem_latency=24, num_cycles=40):
    return GpuTpuArchitectureModel.simulate_warp_execution(branch_prob, resident_warps, mem_latency, num_cycles)


def compute_sm_occupancy(threads_per_block=256, regs_per_thread=32, smem_kb=0.0):
    return GpuTpuArchitectureModel.compute_sm_occupancy(threads_per_block, regs_per_thread, smem_kb)


def occupancy_sweeps(threads_per_block=256):
    return GpuTpuArchitectureModel.occupancy_sweeps(threads_per_block)


def simulate_systolic_array(n=4, m=6, bytes_per_elem=2):
    return GpuTpuArchitectureModel.simulate_systolic_array(n, m, bytes_per_elem)


def tile_padding_comparison(dims=None):
    return GpuTpuArchitectureModel.tile_padding_comparison(dims)


# ---------------------------------------------------------------------------
# 3. Memory Hierarchy, Bank Jams, Roofline Model & IO-Aware FlashAttention
# ---------------------------------------------------------------------------

class MemoryRooflineModel:
    """Memory speed ladder, coalescing, 32-bank jams, Roofline curves, and FlashAttention."""

    MEMORY_LADDER = (
        {"name": "Registers", "bw_tbps": 200.0, "cap_label": "256 KB/SM", "lat_cyc": 1},
        {"name": "SRAM", "bw_tbps": 30.0, "cap_label": "228 KB/SM", "lat_cyc": 25},
        {"name": "L2 Cache", "bw_tbps": 12.0, "cap_label": "50 MB", "lat_cyc": 180},
        {"name": "HBM3", "bw_tbps": 3.35, "cap_label": "80 GB", "lat_cyc": 450},
    )

    @staticmethod
    def simulate_memory_access(step_size=1, offset=0, warp_size=32):
        s = max(0, int(step_size))
        off = max(0, int(offset))
        ws = int(warp_size)
        word_bytes = 4
        line_bytes = 128
        n_banks = 32
        lines = set()
        bank_counts = np.zeros(n_banks, dtype=int)
        bank_addrs = [set() for _ in range(n_banks)]
        banks = []
        for t in range(ws):
            w_idx = off + t * s
            lines.add((w_idx * word_bytes) // line_bytes)
            b = w_idx % n_banks
            banks.append(b)
            bank_counts[b] += 1
            bank_addrs[b].add(w_idx)
        n_trans = len(lines)
        eta_coal = 1.0 / float(max(1, n_trans))
        max_way = max(1, max(len(st) for st in bank_addrs))
        return {
            "step_size": s,
            "offset": off,
            "n_trans": n_trans,
            "eta_coal": eta_coal,
            "banks": np.asarray(banks, dtype=int),
            "bank_counts": bank_counts,
            "max_conflict_way": int(max_way),
            "smem_efficiency": 1.0 / float(max_way),
        }

    @staticmethod
    def evaluate_roofline_curves(intensities=None, precision="bf16"):
        if intensities is None:
            intensities = np.geomspace(0.1, 4500.0, 150)
        xs = np.asarray(intensities, dtype=float)
        prec = str(precision).lower()
        out = {}
        for key in ("server_cpu", "a100", "h100", "b200", "tpu_v5p"):
            hw = GpuTpuArchitectureModel.HARDWARE_SPECS[key]
            peak = float(hw["peak_tflops"][prec])
            bw = float(hw["hbm_tbps"])
            ridge = peak / bw
            attained = np.minimum(peak, xs * bw)
            out[key] = {
                "name": hw["short"],
                "peak_tflops": peak,
                "hbm_tbps": bw,
                "ridge_i": ridge,
                "attained_tflops": attained,
            }
        return {"intensities": xs, "precision": prec, "devices": out}

    @staticmethod
    def kernel_roofline_points(batch_size=1024, hidden_dim=4096, seq_len=2048, precision="bf16", hw_key="h100"):
        B, D, S = float(batch_size), float(hidden_dim), float(seq_len)
        bpe = float(GpuTpuArchitectureModel.PRECISION_BYTES[precision.lower()])
        hw = GpuTpuArchitectureModel.HARDWARE_SPECS[hw_key]
        peak = float(hw["peak_tflops"][precision.lower()])
        bw = float(hw["hbm_tbps"])
        items = [
            # FP64 CSR SpMV: 2 FLOPs per nonzero over 8-byte value + 4-byte col index -> I = 0.167
            ("SpMV", 2.0 * 16.0 * D, 16.0 * D * (8.0 + 4.0)),
            ("AXPY", 2.0 * B * D, 3.0 * B * D * bpe),
            ("Decode", 4.0 * B * S * D, (2.0 * B * S * D + 2.0 * B * D) * bpe),
            ("GEMM", 2.0 * B * D * D, (2.0 * B * D + D * D) * bpe),
        ]
        pts = []
        for label, fl, by in items:
            i_val = fl / max(1.0, by)
            perf = min(peak, i_val * bw)
            pts.append({"label": label, "intensity": i_val, "tflops": perf, "bound": "Memory" if i_val < peak / bw else "Compute"})
        return pts

    @staticmethod
    def gemm_intensity_vs_batch(batches=None, n_dim=4096, k_dim=4096, bytes_per_elem=2):
        if batches is None:
            batches = np.geomspace(1.0, 2048.0, 80)
        ms = np.asarray(batches, dtype=float)
        nd, kd, b = float(n_dim), float(k_dim), float(bytes_per_elem)
        intens = (2.0 * ms * nd * kd) / (b * (ms * kd + kd * nd + ms * nd))
        return {"batches": ms, "intensity": intens}

    @staticmethod
    def evaluate_tiling_and_flash(seq_lens=None, head_dim=64, sram_kb=192.0, tile_br=128, tile_bc=128, bytes_per_elem=2):
        if seq_lens is None:
            seq_lens = np.array([512, 1024, 2048, 4096, 8192, 16384], dtype=float)
        ns = np.asarray(seq_lens, dtype=float)
        d = float(head_dim)
        bpe = float(bytes_per_elem)
        tr = np.ceil(ns / float(tile_br))
        std_bytes = (4.0 * ns * d + 4.0 * ns * ns) * bpe
        flash_bytes = (2.0 * ns * d + 2.0 * tr * ns * d) * bpe
        std_peak_bytes = (4.0 * ns * d + 2.0 * ns * ns) * bpe
        flash_peak_bytes = 4.0 * ns * d * bpe
        sram_req_kb = ((2.0 * tile_br * d + 2.0 * tile_bc * d + tile_br * tile_bc) * bpe + 8.0 * tile_br) / 1024.0
        reduction = std_bytes / np.maximum(1.0, flash_bytes)
        peak_reduction = std_peak_bytes / np.maximum(1.0, flash_peak_bytes)
        tiles = np.array([16, 32, 64, 128, 256], dtype=float)
        tile_intensity = tiles / bpe
        return {
            "seq_lens": ns,
            "standard_hbm_mb": std_bytes / 1e6,
            "flash_hbm_mb": flash_bytes / 1e6,
            "standard_peak_mb": std_peak_bytes / 1e6,
            "flash_peak_mb": flash_peak_bytes / 1e6,
            "hbm_reduction": reduction,
            "peak_memory_reduction": peak_reduction,
            "sram_required_kb": float(sram_req_kb),
            "fits_sram": bool(sram_req_kb <= float(sram_kb)),
            "tiles": tiles,
            "tile_intensity": tile_intensity,
            "sram_kb": float(sram_kb),
        }

    @staticmethod
    def exact_online_softmax_attention(seq_len=64, head_dim=16, block_r=16, block_c=16, seed=7):
        """Exact tiled online-softmax FlashAttention checked against dense softmax(Q K^T / sqrt(d)) V."""
        rng = np.random.default_rng(int(seed))
        n, d = int(seq_len), int(head_dim)
        scale = 1.0 / math.sqrt(float(d))
        Q = rng.standard_normal((n, d))
        K = rng.standard_normal((n, d))
        V = rng.standard_normal((n, d))

        # Standard materialized N x N attention
        S_full = (Q @ K.T) * scale
        S_shift = S_full - np.max(S_full, axis=1, keepdims=True)
        P_full = np.exp(S_shift)
        P_full /= np.sum(P_full, axis=1, keepdims=True)
        O_ref = P_full @ V

        # Tiled online-softmax FlashAttention (never builds N x N matrix)
        O_flash = np.zeros((n, d), dtype=float)
        for i0 in range(0, n, int(block_r)):
            i1 = min(n, i0 + int(block_r))
            qi = Q[i0:i1]
            m_run = np.full((i1 - i0, 1), -np.inf, dtype=float)
            l_run = np.zeros((i1 - i0, 1), dtype=float)
            acc = np.zeros((i1 - i0, d), dtype=float)
            for j0 in range(0, n, int(block_c)):
                j1 = min(n, j0 + int(block_c))
                s_ij = (qi @ K[j0:j1].T) * scale
                m_blk = np.max(s_ij, axis=1, keepdims=True)
                m_new = np.maximum(m_run, m_blk)
                alpha = np.exp(m_run - m_new)
                p_ij = np.exp(s_ij - m_new)
                l_new = alpha * l_run + np.sum(p_ij, axis=1, keepdims=True)
                acc = alpha * acc + p_ij @ V[j0:j1]
                m_run, l_run = m_new, l_new
            O_flash[i0:i1] = acc / l_run

        max_err = float(np.max(np.abs(O_flash - O_ref)))
        return {"O_ref": O_ref, "O_flash": O_flash, "max_abs_err": max_err}


def simulate_memory_access(step_size=1, offset=0, warp_size=32):
    return MemoryRooflineModel.simulate_memory_access(step_size, offset, warp_size)


def evaluate_roofline_curves(intensities=None, precision="bf16"):
    return MemoryRooflineModel.evaluate_roofline_curves(intensities, precision)


def kernel_roofline_points(batch_size=1024, hidden_dim=4096, seq_len=2048, precision="bf16", hw_key="h100"):
    return MemoryRooflineModel.kernel_roofline_points(batch_size, hidden_dim, seq_len, precision, hw_key)


def gemm_intensity_vs_batch(batches=None, n_dim=4096, k_dim=4096, bytes_per_elem=2):
    return MemoryRooflineModel.gemm_intensity_vs_batch(batches, n_dim, k_dim, bytes_per_elem)


def evaluate_tiling_and_flash(seq_lens=None, head_dim=64, sram_kb=192.0, tile_br=128, tile_bc=128, bytes_per_elem=2):
    return MemoryRooflineModel.evaluate_tiling_and_flash(seq_lens, head_dim, sram_kb, tile_br, tile_bc, bytes_per_elem)


def exact_online_softmax_attention(seq_len=64, head_dim=16, block_r=16, block_c=16, seed=7):
    return MemoryRooflineModel.exact_online_softmax_attention(seq_len, head_dim, block_r, block_c, seed)


# ---------------------------------------------------------------------------
# 4. Floating-Point Formats, Rounding/Cancellation & Mixed-Precision Refinement
# ---------------------------------------------------------------------------

class FloatingPointPrecisionModel:
    """Bit-level IEEE/ML float formats, summation swamping, Kahan sums, and iterative refinement."""

    FORMATS = {
        "FP64": {"bits": 64, "exp": 11, "mant": 52, "bias": 1023, "eps": 2.0 ** -52, "max_val": 1.7976931348623157e308, "min_norm": 2.2250738585072014e-308, "has_inf": True},
        "FP32": {"bits": 32, "exp": 8, "mant": 23, "bias": 127, "eps": 2.0 ** -23, "max_val": (2.0 - 2.0 ** -23) * (2.0 ** 127), "min_norm": 2.0 ** -126, "has_inf": True},
        "TF32": {"bits": 19, "exp": 8, "mant": 10, "bias": 127, "eps": 2.0 ** -10, "max_val": (2.0 - 2.0 ** -10) * (2.0 ** 127), "min_norm": 2.0 ** -126, "has_inf": True},
        "BF16": {"bits": 16, "exp": 8, "mant": 7, "bias": 127, "eps": 2.0 ** -7, "max_val": (2.0 - 2.0 ** -7) * (2.0 ** 127), "min_norm": 2.0 ** -126, "has_inf": True},
        "FP16": {"bits": 16, "exp": 5, "mant": 10, "bias": 15, "eps": 2.0 ** -10, "max_val": (2.0 - 2.0 ** -10) * (2.0 ** 15), "min_norm": 2.0 ** -14, "has_inf": True},
        "FP8_E4M3": {"bits": 8, "exp": 4, "mant": 3, "bias": 7, "eps": 2.0 ** -3, "max_val": 448.0, "min_norm": 2.0 ** -6, "has_inf": False},
        "FP8_E5M2": {"bits": 8, "exp": 5, "mant": 2, "bias": 15, "eps": 2.0 ** -2, "max_val": 57344.0, "min_norm": 2.0 ** -14, "has_inf": True},
    }

    @staticmethod
    def _round_even(val):
        fl = math.floor(val)
        diff = val - fl
        if diff > 0.5:
            return fl + 1
        if diff < 0.5:
            return fl
        return fl if (fl % 2 == 0) else (fl + 1)

    @staticmethod
    def quantize_float(value, fmt_key="BF16"):
        key = str(fmt_key).upper()
        spec = FloatingPointPrecisionModel.FORMATS[key]
        x = float(value)
        if key == "FP64" or x == 0.0:
            return {"format": key, "input": x, "quantized": x, "rel_error": 0.0, "overflow": False, "underflow": False}
        sign = -1.0 if x < 0.0 else 1.0
        av = abs(x)
        mb = spec["mant"]
        bias = spec["bias"]
        m_scale = float(1 << mb)
        min_sub = spec["min_norm"] / m_scale
        if av > spec["max_val"]:
            q = sign * (math.inf if spec["has_inf"] else spec["max_val"])
            return {"format": key, "input": x, "quantized": q, "rel_error": math.inf if math.isinf(q) else abs(q - x) / av, "overflow": True, "underflow": False}
        if av < spec["min_norm"]:
            su = FloatingPointPrecisionModel._round_even(av / min_sub)
            if su <= 0:
                return {"format": key, "input": x, "quantized": 0.0, "rel_error": 1.0, "overflow": False, "underflow": True}
            q = sign * float(su) * min_sub
            return {"format": key, "input": x, "quantized": q, "rel_error": abs(q - x) / av, "overflow": False, "underflow": False}
        e_un = int(math.floor(math.log2(av)))
        p2 = math.ldexp(1.0, e_un)
        frac = av / p2 - 1.0
        m_int = FloatingPointPrecisionModel._round_even(frac * m_scale)
        if m_int >= int(m_scale):
            m_int = 0
            e_un += 1
        q = sign * (1.0 + float(m_int) / m_scale) * math.ldexp(1.0, e_un)
        if abs(q) > spec["max_val"]:
            q = sign * (math.inf if spec["has_inf"] else spec["max_val"])
            return {"format": key, "input": x, "quantized": q, "rel_error": math.inf if math.isinf(q) else abs(q - x) / av, "overflow": True, "underflow": False}
        return {"format": key, "input": x, "quantized": q, "rel_error": abs(q - x) / av, "overflow": False, "underflow": False}

    @staticmethod
    def accumulation_error_study(n_terms=512, small_val=1e-3):
        """Compare pure BF16, pure FP16, BF16->FP32 accumulation, FP32 naive, and FP32 Kahan sums."""
        k_steps = np.array([1, 4, 16, 32, 64, 128, 256, int(n_terms)], dtype=int)
        delta = float(small_val)
        bf16_d = FloatingPointPrecisionModel.quantize_float(delta, "BF16")["quantized"]
        fp16_d = FloatingPointPrecisionModel.quantize_float(delta, "FP16")["quantized"]

        s_bf16 = 1.0
        s_fp16 = 1.0
        s_mix32 = np.float32(1.0)
        s_fp32 = np.float32(1.0)
        s_kahan = np.float32(1.0)
        c_kahan = np.float32(0.0)

        err_bf16, err_fp16, err_mix32, err_fp32, err_kahan = [], [], [], [], []
        k_set = set(int(v) for v in k_steps)
        for step in range(1, int(n_terms) + 1):
            s_bf16 = FloatingPointPrecisionModel.quantize_float(s_bf16 + bf16_d, "BF16")["quantized"]
            s_fp16 = FloatingPointPrecisionModel.quantize_float(s_fp16 + fp16_d, "FP16")["quantized"]
            s_mix32 = np.float32(s_mix32 + np.float32(bf16_d))
            s_fp32 = np.float32(s_fp32 + np.float32(delta))
            y = np.float32(np.float32(delta) - c_kahan)
            t = np.float32(s_kahan + y)
            c_kahan = np.float32(np.float32(t - s_kahan) - y)
            s_kahan = t
            if step in k_set:
                exact = 1.0 + float(step) * delta
                err_bf16.append(max(1e-16, abs(s_bf16 - exact) / exact))
                err_fp16.append(max(1e-16, abs(s_fp16 - exact) / exact))
                err_mix32.append(max(1e-16, abs(float(s_mix32) - exact) / exact))
                err_fp32.append(max(1e-16, abs(float(s_fp32) - exact) / exact))
                err_kahan.append(max(1e-16, abs(float(s_kahan) - exact) / exact))

        return {
            "steps": k_steps,
            "err_bf16": np.asarray(err_bf16, dtype=float),
            "err_fp16": np.asarray(err_fp16, dtype=float),
            "err_mix_fp32": np.asarray(err_mix32, dtype=float),
            "err_fp32": np.asarray(err_fp32, dtype=float),
            "err_kahan_fp32": np.asarray(err_kahan, dtype=float),
        }

    @staticmethod
    def mixed_precision_iterative_refinement(n=24, kappa=120.0, max_iter=8, seed=11):
        """Factor the exact same linear system A once in FP32 or FP16 and refine in FP64."""
        rng = np.random.default_rng(int(seed))
        U, _ = np.linalg.qr(rng.standard_normal((int(n), int(n))))
        V, _ = np.linalg.qr(rng.standard_normal((int(n), int(n))))
        s = np.geomspace(1.0, 1.0 / float(kappa), int(n))
        A = (U * s) @ V.T
        x_true = rng.standard_normal(int(n))
        b = A @ x_true
        b_norm = float(np.linalg.norm(b))

        # Pure FP32 direct solve baseline
        A32 = A.astype(np.float32)
        b32 = b.astype(np.float32)
        x_fp32 = np.linalg.solve(A32, b32).astype(np.float64)
        res_fp32 = float(np.linalg.norm(b - A @ x_fp32)) / b_norm

        # Pure FP16-factorized baseline on the exact same system A, b
        A16 = A.astype(np.float16).astype(np.float64)
        x_fp16 = np.linalg.solve(A16, b.astype(np.float16).astype(np.float64))
        res_fp16 = float(np.linalg.norm(b - A @ x_fp16)) / b_norm

        # Iterative refinement using FP32 LU factor + FP64 residuals
        x = x_fp32.copy()
        hist_fp32_ir = [max(1e-16, res_fp32)]
        for _ in range(int(max_iter)):
            r = b - A @ x
            d = np.linalg.solve(A32, r.astype(np.float32)).astype(np.float64)
            x = x + d
            hist_fp32_ir.append(max(1e-16, float(np.linalg.norm(b - A @ x)) / b_norm))

        # Iterative refinement using FP16 factor + FP64 residuals on the exact same A, b
        x16 = x_fp16.copy()
        hist_fp16_ir = [max(1e-16, res_fp16)]
        for _ in range(int(max_iter)):
            r = b - A @ x16
            d = np.linalg.solve(A16, r)
            x16 = x16 + d
            hist_fp16_ir.append(max(1e-16, float(np.linalg.norm(b - A @ x16)) / b_norm))

        return {
            "iters": np.arange(0, int(max_iter) + 1, dtype=int),
            "fp32_only_res": res_fp32,
            "fp16_only_res": res_fp16,
            "fp32_ir_res": np.asarray(hist_fp32_ir, dtype=float),
            "fp16_ir_res": np.asarray(hist_fp16_ir, dtype=float),
            "final_rel_err": float(np.linalg.norm(x - x_true) / np.linalg.norm(x_true)),
        }


def quantize_float(value, fmt_key="BF16"):
    return FloatingPointPrecisionModel.quantize_float(value, fmt_key)


def accumulation_error_study(n_terms=512, small_val=1e-3):
    return FloatingPointPrecisionModel.accumulation_error_study(n_terms, small_val)


def mixed_precision_iterative_refinement(n=24, kappa=120.0, max_iter=8, seed=11):
    return FloatingPointPrecisionModel.mixed_precision_iterative_refinement(n, kappa, max_iter, seed)


# ---------------------------------------------------------------------------
# 5. Multi-Chip Scaling: Topologies, Ring vs Tree AllReduce, ZeRO, 1F1B, Fusion
# ---------------------------------------------------------------------------

class DistributedScalingModel:
    """Interconnect topology scaling, alpha-beta collectives, ZeRO sharding, 1F1B, and kernel fusion."""

    @staticmethod
    def topology_scaling(chip_counts=None):
        if chip_counts is None:
            chip_counts = np.array([8, 27, 64, 216, 512, 1000, 4096], dtype=float)
        ps = np.asarray(chip_counts, dtype=float)
        torus3d_hops = 1.5 * np.cbrt(ps)
        fattree_hops = np.full_like(ps, 4.0)
        torus3d_bisect = ps ** (2.0 / 3.0)
        fattree_bisect = 0.5 * ps
        return {
            "chips": ps,
            "torus3d_hops": torus3d_hops,
            "fattree_hops": fattree_hops,
            "torus3d_bisect": torus3d_bisect,
            "fattree_bisect": fattree_bisect,
        }

    @staticmethod
    def allreduce_alpha_beta(msg_mb=None, num_chips=64, alpha_us=5.0, bw_gbps=400.0):
        if msg_mb is None:
            msg_mb = np.geomspace(0.01, 1024.0, 90)
        ms = np.asarray(msg_mb, dtype=float)
        P = float(num_chips)
        a_ms = float(alpha_us) / 1000.0
        bw = float(bw_gbps)
        log2_p = math.ceil(math.log2(P))
        ring_steps = 2.0 * (P - 1.0)
        ring_bw = 2.0 * (P - 1.0) / P
        tree_steps = 2.0 * float(log2_p)
        tree_bw = 2.0 * float(log2_p)
        t_ring_ms = ring_steps * a_ms + ring_bw * (ms / bw)
        t_tree_ms = tree_steps * a_ms + tree_bw * (ms / bw)
        crossover_mb = bw * a_ms * (ring_steps - tree_steps) / max(1e-9, tree_bw - ring_bw)
        return {
            "msg_mb": ms,
            "num_chips": int(num_chips),
            "t_ring_ms": t_ring_ms,
            "t_tree_ms": t_tree_ms,
            "crossover_mb": float(crossover_mb),
        }

    @staticmethod
    def zero_sharding_memory(params_b=70.0, dp_chips=64):
        psi = float(params_b)
        nd = float(dp_chips)
        stages = {}
        for st in (0, 1, 2, 3):
            w_gb = (2.0 * psi) / (nd if st >= 3 else 1.0)
            g_gb = (2.0 * psi) / (nd if st >= 2 else 1.0)
            o_gb = (12.0 * psi) / (nd if st >= 1 else 1.0)
            stages[st] = {"weights_gb": w_gb, "grads_gb": g_gb, "opt_gb": o_gb, "total_gb": w_gb + g_gb + o_gb}
        return {"params_b": psi, "dp_chips": int(dp_chips), "stages": stages}

    @staticmethod
    def pipeline_1f1b_analysis(stages=4, microbatches=None):
        if microbatches is None:
            microbatches = np.array([1, 2, 4, 6, 8, 12, 16, 24, 32], dtype=float)
        ms = np.asarray(microbatches, dtype=float)
        p = float(stages)
        bubble = (p - 1.0) / (ms + p - 1.0)
        eff = 1.0 - bubble
        mem_ratio_1f1b_vs_gpipe = np.minimum(p, ms) / ms
        return {
            "stages": int(stages),
            "microbatches": ms,
            "bubble_frac": bubble,
            "efficiency": eff,
            "activation_ratio": mem_ratio_1f1b_vs_gpipe,
        }

    @staticmethod
    def kernel_fusion_analysis(chain_lens=None, elem_m=16.0, launch_us=8.0, hbm_tbps=3.35, bytes_per_elem=2):
        if chain_lens is None:
            chain_lens = np.arange(1, 11, dtype=int)
        ls = np.asarray(chain_lens, dtype=float)
        one_xfer_us = (float(elem_m) * float(bytes_per_elem)) / float(hbm_tbps)
        comp_per_op_us = (float(elem_m) * 2.0) / 60000.0
        eager_us = ls * (float(launch_us) + 2.0 * one_xfer_us + comp_per_op_us)
        fused_us = float(launch_us) + 2.0 * one_xfer_us + ls * comp_per_op_us
        hbm_ratio = 1.0 / ls
        return {
            "chain_lens": ls,
            "eager_us": eager_us,
            "fused_us": fused_us,
            "speedup": eager_us / fused_us,
            "hbm_ratio": hbm_ratio,
        }


def topology_scaling(chip_counts=None):
    return DistributedScalingModel.topology_scaling(chip_counts)


def allreduce_alpha_beta(msg_mb=None, num_chips=64, alpha_us=5.0, bw_gbps=400.0):
    return DistributedScalingModel.allreduce_alpha_beta(msg_mb, num_chips, alpha_us, bw_gbps)


def zero_sharding_memory(params_b=70.0, dp_chips=64):
    return DistributedScalingModel.zero_sharding_memory(params_b, dp_chips)


def pipeline_1f1b_analysis(stages=4, microbatches=None):
    return DistributedScalingModel.pipeline_1f1b_analysis(stages, microbatches)


def kernel_fusion_analysis(chain_lens=None, elem_m=16.0, launch_us=8.0, hbm_tbps=3.35, bytes_per_elem=2):
    return DistributedScalingModel.kernel_fusion_analysis(chain_lens, elem_m, launch_us, hbm_tbps, bytes_per_elem)


# ---------------------------------------------------------------------------
# 6. Quantum Computing: Unitary Bloch Qubit, Grover, Noise, Surface Code & Advisor
# ---------------------------------------------------------------------------

class QuantumComputingModel:
    """Exact 2x2 unitary qubit evolution, Grover search, decoherence, surface code, and chip advisor."""

    GATE_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    GATE_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    GATE_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    GATE_H = (1.0 / math.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128)
    GATE_T = np.array([[1.0, 0.0], [0.0, np.exp(1.0j * math.pi / 4.0)]], dtype=np.complex128)

    @staticmethod
    def state_to_bloch(psi):
        v = np.asarray(psi, dtype=np.complex128).reshape(2)
        v = v / max(1e-15, float(np.linalg.norm(v)))
        a, b = v[0], v[1]
        x = float(2.0 * np.real(np.conj(a) * b))
        y = float(2.0 * np.imag(np.conj(a) * b))
        z = float(abs(a) ** 2 - abs(b) ** 2)
        return {
            "psi": v,
            "bloch": np.array([x, y, z], dtype=float),
            "p0": float(abs(a) ** 2),
            "p1": float(abs(b) ** 2),
        }

    @staticmethod
    def apply_gate_sequence(gates, psi0=None):
        gate_map = {
            "X": QuantumComputingModel.GATE_X,
            "Y": QuantumComputingModel.GATE_Y,
            "Z": QuantumComputingModel.GATE_Z,
            "H": QuantumComputingModel.GATE_H,
            "T": QuantumComputingModel.GATE_T,
        }
        v = np.array([1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128) if psi0 is None else np.asarray(psi0, dtype=np.complex128).copy()
        hist = [QuantumComputingModel.state_to_bloch(v)]
        for g in gates:
            u = gate_map[str(g).upper()]
            v = u @ v
            hist.append(QuantumComputingModel.state_to_bloch(v))
        return {"gates": list(gates), "history": hist, "final": hist[-1]}

    @staticmethod
    def bloch_rotation_arc(axis, angle_rad, psi0, n_steps=36):
        """Continuous exact unitary rotation U(s) = exp(-i * (s * angle/2) * (n . sigma)) on Bloch sphere."""
        n_vec = np.asarray(axis, dtype=float)
        n_vec = n_vec / max(1e-12, float(np.linalg.norm(n_vec)))
        n_sigma = (
            n_vec[0] * QuantumComputingModel.GATE_X
            + n_vec[1] * QuantumComputingModel.GATE_Y
            + n_vec[2] * QuantumComputingModel.GATE_Z
        )
        v0 = np.asarray(psi0, dtype=np.complex128).reshape(2)
        eye2 = np.eye(2, dtype=np.complex128)
        pts = []
        states = []
        for s in np.linspace(0.0, 1.0, int(n_steps)):
            ang = 0.5 * float(angle_rad) * float(s)
            U = math.cos(ang) * eye2 - 1.0j * math.sin(ang) * n_sigma
            st = QuantumComputingModel.state_to_bloch(U @ v0)
            pts.append(st["bloch"])
            states.append(st)
        return {"bloch_pts": np.asarray(pts, dtype=float), "states": states}

    @staticmethod
    def grover_search_simulation(n_qubits=6, target_idx=0, n_steps=None):
        """Exact 2^n state-vector Grover oracle + diffusion wave boost."""
        N = 1 << int(n_qubits)
        opt_steps = int(math.floor((math.pi / 4.0) * math.sqrt(float(N))))
        steps = int(n_steps) if n_steps is not None else max(opt_steps + 2, 6)
        psi = np.full(N, 1.0 / math.sqrt(float(N)), dtype=float)
        target_probs = [float(psi[int(target_idx)] ** 2)]
        other_probs = [float(psi[(int(target_idx) + 1) % N] ** 2)]
        for _ in range(steps):
            psi[int(target_idx)] *= -1.0
            mean_amp = float(np.mean(psi))
            psi = 2.0 * mean_amp - psi
            target_probs.append(float(psi[int(target_idx)] ** 2))
            other_probs.append(float(psi[(int(target_idx) + 1) % N] ** 2))
        return {
            "n_qubits": int(n_qubits),
            "N": N,
            "optimal_steps": opt_steps,
            "steps": np.arange(0, steps + 1, dtype=int),
            "target_probs": np.asarray(target_probs, dtype=float),
            "other_probs": np.asarray(other_probs, dtype=float),
        }

    @staticmethod
    def quantum_noise_and_surface_code(depths=None, gate_errors=(0.001, 0.003, 0.015), t2_steps=600.0):
        if depths is None:
            depths = np.linspace(0.0, 400.0, 81)
        ds = np.asarray(depths, dtype=float)
        fidelities = {}
        for eps in gate_errors:
            ev = float(eps)
            fidelities[ev] = np.exp(-ds / float(t2_steps)) * ((1.0 - ev) ** ds)

        # Surface-code logical error p_L = 0.1 * (p / p_th)^((d + 1) / 2) around threshold p_th = 0.01
        p_phys = np.geomspace(1e-3, 1.35e-2, 70)
        p_th = 0.01
        logical = {}
        for d in (3, 5, 7, 9):
            logical[d] = np.minimum(0.5, 0.1 * ((p_phys / p_th) ** (0.5 * (d + 1))))
        return {
            "depths": ds,
            "fidelities": fidelities,
            "p_phys": p_phys,
            "p_th": p_th,
            "logical_errors": logical,
        }

    @staticmethod
    def workload_advisor_matrix():
        return [
            {"id": "web_logic", "label": "Branchy Logic", "scores": {"cpu": 96, "gpu": 26, "tpu": 12, "quantum": 5}, "winner": "CPU"},
            {"id": "physics_pde", "label": "FP64 PDE / FEM", "scores": {"cpu": 56, "gpu": 96, "tpu": 24, "quantum": 16}, "winner": "GPU"},
            {"id": "llm_train", "label": "Dense AI Train", "scores": {"cpu": 14, "gpu": 92, "tpu": 95, "quantum": 8}, "winner": "TPU / GPU"},
            {"id": "molecule_sim", "label": "Quantum Chem", "scores": {"cpu": 20, "gpu": 44, "tpu": 22, "quantum": 95}, "winner": "Quantum"},
        ]


def state_to_bloch(psi):
    return QuantumComputingModel.state_to_bloch(psi)


def apply_gate_sequence(gates, psi0=None):
    return QuantumComputingModel.apply_gate_sequence(gates, psi0)


def bloch_rotation_arc(axis, angle_rad, psi0, n_steps=36):
    return QuantumComputingModel.bloch_rotation_arc(axis, angle_rad, psi0, n_steps)


def grover_search_simulation(n_qubits=6, target_idx=0, n_steps=None):
    return QuantumComputingModel.grover_search_simulation(n_qubits, target_idx, n_steps)


def quantum_noise_and_surface_code(depths=None, gate_errors=(0.001, 0.003, 0.015), t2_steps=600.0):
    return QuantumComputingModel.quantum_noise_and_surface_code(depths, gate_errors, t2_steps)


def workload_advisor_matrix():
    return QuantumComputingModel.workload_advisor_matrix()


# ---------------------------------------------------------------------------
# 7. Fast Pure-Vector 3D & 4-Spine Framed 2D Manim Visual Helpers
# ---------------------------------------------------------------------------

def _vec_arrow3d(start, end, color, stroke_width=4.4, tip_len=0.18, tip_r=0.065):
    """Fast pure-vector 3D arrow built from Line plus 3 tip Lines."""
    from manim import Line, VGroup
    p0 = np.asarray(start, dtype=float)
    p1 = np.asarray(end, dtype=float)
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        return VGroup(Line(p0, p1, color=color, stroke_width=stroke_width))
    u = v / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, ref)
    e1 = e1 / max(1e-9, float(np.linalg.norm(e1)))
    e2 = np.cross(u, e1)
    tl = min(float(tip_len), 0.35 * L)
    base = p1 - tl * u
    parts = [Line(p0, p1, color=color, stroke_width=stroke_width)]
    for ang in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0):
        wing = base + float(tip_r) * (math.cos(ang) * e1 + math.sin(ang) * e2)
        parts.append(Line(p1, wing, color=color, stroke_width=stroke_width * 0.90))
    return VGroup(*parts)


def _make_cube_wireframe(center=(0.0, 0.0, 0.0), side=3.1, color="#8FA4C2", stroke_width=1.4):
    """Exact 1:1:1 pure-vector wireframe cube for 3D scenes."""
    from manim import Line, ManimColor, VGroup
    cx, cy, cz = center
    h = 0.5 * float(side)
    corners = [
        np.array([cx + sx * h, cy + sy * h, cz + sz * h])
        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
    ]
    edges = [
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
    ]
    col = ManimColor(color)
    box = VGroup()
    for a, b in edges:
        box.add(Line(corners[a], corners[b], color=col, stroke_width=stroke_width))
    return box


def _make_sphere_wireframe(center=(0.0, 0.0, 0.0), radius=1.0, color="#4A98B8", stroke_width=1.3, stroke_opacity=0.50):
    """Pure-vector wireframe sphere (latitudes + meridians) for fast 3D rendering."""
    from manim import ManimColor, VGroup, VMobject
    c = np.asarray(center, dtype=float)
    r = float(radius)
    col = ManimColor(color)
    grp = VGroup()
    for lat_deg in (-60.0, -30.0, 0.0, 30.0, 60.0):
        lat = math.radians(lat_deg)
        ths = np.linspace(0.0, 2.0 * math.pi, 49)
        pts = [c + r * np.array([math.cos(lat) * math.cos(t), math.cos(lat) * math.sin(t), math.sin(lat)]) for t in ths]
        sw = stroke_width * (1.35 if abs(lat_deg) < 1.0 else 0.90)
        op = min(0.85, stroke_opacity * (1.4 if abs(lat_deg) < 1.0 else 0.95))
        grp.add(VMobject(color=col, stroke_width=sw, stroke_opacity=op).set_points_as_corners(pts))
    for lon_deg in (0.0, 45.0, 90.0, 135.0):
        lon = math.radians(lon_deg)
        phs = np.linspace(0.0, 2.0 * math.pi, 49)
        pts = [c + r * np.array([math.sin(p) * math.cos(lon), math.sin(p) * math.sin(lon), math.cos(p)]) for p in phs]
        grp.add(VMobject(color=col, stroke_width=stroke_width * 0.85, stroke_opacity=stroke_opacity * 0.85).set_points_as_corners(pts))
    return grp


def _make_prism_3d(center, dx, dy, dz, fill_color, fill_opacity=0.82, stroke_color="#101826", stroke_width=0.9):
    """Build a crisp 6-face 3D rectangular prism from flat shaded Polygons."""
    from manim import ManimColor, Polygon, VGroup
    cx, cy, cz = center
    hx, hy, hz = 0.5 * float(dx), 0.5 * float(dy), 0.5 * float(dz)
    v = [
        np.array([cx - hx, cy - hy, cz - hz]),
        np.array([cx + hx, cy - hy, cz - hz]),
        np.array([cx + hx, cy + hy, cz - hz]),
        np.array([cx - hx, cy + hy, cz - hz]),
        np.array([cx - hx, cy - hy, cz + hz]),
        np.array([cx + hx, cy - hy, cz + hz]),
        np.array([cx + hx, cy + hy, cz + hz]),
        np.array([cx - hx, cy + hy, cz + hz]),
    ]
    faces = [
        (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
        (2, 3, 7, 6), (3, 0, 4, 7), (0, 3, 2, 1),
    ]
    fc = ManimColor(fill_color) if isinstance(fill_color, str) else fill_color
    sc = ManimColor(stroke_color) if isinstance(stroke_color, str) else stroke_color
    grp = VGroup()
    for f in faces:
        poly = Polygon(
            v[f[0]], v[f[1]], v[f[2]], v[f[3]],
            fill_color=fc, fill_opacity=fill_opacity,
            stroke_color=sc, stroke_width=stroke_width, stroke_opacity=0.75,
        )
        poly.set_shade_in_3d(False)
        grp.add(poly)
    return grp


def _step_curve_points(axes, xs, ys, y_lo=0.5, y_hi=104.0):
    """Build exact vertical-cliff piecewise-constant staircase vertices (zero slanted ramps)."""
    pts = []
    n = len(xs)
    for idx in range(n):
        xv = float(xs[idx])
        yv = float(np.clip(ys[idx], y_lo, y_hi))
        if idx == 0:
            pts.append(axes.c2p(xv, yv))
            continue
        prev_y = float(np.clip(ys[idx - 1], y_lo, y_hi))
        if abs(yv - prev_y) > 1e-9:
            pts.append(axes.c2p(xv, prev_y))
            pts.append(axes.c2p(xv, yv))
        elif idx == n - 1:
            pts.append(axes.c2p(xv, yv))
    return pts


class LocalSway3DController:
    """Continuous bounded local-axis 3D sway around a fixed left-half cube center."""

    def __init__(self, center, max_deg=20.0, omega=0.42):
        self.center = np.asarray(center, dtype=float)
        self.max_rad = math.radians(float(max_deg))
        self.omega = float(omega)
        self.t = 0.0
        self.angle = 0.0
        self.tracked = []
        self.in_flight = []

    def attach(self, *mobjects):
        for mob in mobjects:
            if mob not in self.tracked:
                self.tracked.append(mob)

    def detach(self, *mobjects):
        for mob in mobjects:
            if mob in self.tracked:
                self.tracked.remove(mob)

    def align_to_current(self, *mobjects):
        from manim import OUT
        if abs(self.angle) > 1e-12:
            for mob in mobjects:
                mob.rotate(self.angle, axis=OUT, about_point=self.center)

    def begin_anim(self, *mobjects):
        for mob in mobjects:
            self.detach(mob)
            self.in_flight.append((mob, self.angle))

    def end_anim(self, *mobjects, keep=True):
        self.in_flight = [(m, a) for (m, a) in self.in_flight if m not in mobjects]
        if keep:
            self.attach(*mobjects)

    def update(self, dt):
        from manim import OUT
        if dt <= 0.0:
            return
        self.t += float(dt)
        target = self.max_rad * math.sin(self.omega * self.t)
        dtheta = target - self.angle
        self.angle = target
        if abs(dtheta) > 1e-12:
            for mob in self.tracked:
                mob.rotate(dtheta, axis=OUT, about_point=self.center)
        for mob, ang0 in self.in_flight:
            diff = self.angle - ang0
            if abs(diff) > 1e-12:
                mob.rotate(diff, axis=OUT, about_point=self.center)


def _frame_axes(scene, axes, x_range, y_range, stroke_width=2.0):
    from manim import Polygon
    p00 = axes.c2p(x_range[0], y_range[0])
    p10 = axes.c2p(x_range[1], y_range[0])
    p11 = axes.c2p(x_range[1], y_range[1])
    p01 = axes.c2p(x_range[0], y_range[1])
    return Polygon(p00, p10, p11, p01, color=scene.ink(), stroke_width=stroke_width, fill_opacity=0.0)


def _make_tick_groups(scene, axes, x_range, y_range, x_ticks=None, y_ticks=None, tick_font_size=18):
    """Build separated tick-mark Lines (stroke) and MathTex tick labels (text) for 2D & 3D HUD plots."""
    from manim import DOWN, LEFT, Line, MathTex, VGroup
    tick_marks = VGroup()
    tick_labels = VGroup()
    if x_ticks is not None:
        for val, lbl in x_ticks:
            p = axes.c2p(float(val), float(y_range[0]))
            mk = Line(p, p + DOWN * 0.08, color=scene.ink(), stroke_width=1.4)
            tick_marks.add(mk)
            if lbl:
                mt = MathTex(str(lbl), font_size=tick_font_size, color=scene.ink())
                mt.next_to(mk, DOWN, buff=0.09)
                tick_labels.add(mt)
    else:
        x_step = float(x_range[2])
        xv = float(x_range[0]) + x_step
        while xv < float(x_range[1]) - 1e-6:
            p = axes.c2p(xv, float(y_range[0]))
            tick_marks.add(Line(p, p + DOWN * 0.08, color=scene.ink(), stroke_width=1.4))
            xv += x_step
    if y_ticks is not None:
        for val, lbl in y_ticks:
            p = axes.c2p(float(x_range[0]), float(val))
            mk = Line(p, p + LEFT * 0.08, color=scene.ink(), stroke_width=1.4)
            tick_marks.add(mk)
            if lbl:
                mt = MathTex(str(lbl), font_size=tick_font_size, color=scene.ink())
                mt.next_to(mk, LEFT, buff=0.10)
                tick_labels.add(mt)
    return tick_marks, tick_labels


def _make_plot_axes(scene, center=(-2.10, 0.15, 0.0), x_len=5.8, y_len=3.6,
                    x_range=(0.0, 10.0, 2.0), y_range=(0.0, 10.0, 2.0),
                    x_ticks=None, y_ticks=None, tick_font_size=18):
    from manim import Axes, VGroup
    ax = Axes(
        x_range=list(x_range), y_range=list(y_range),
        x_length=x_len, y_length=y_len,
        axis_config={
            "color": scene.ink(), "stroke_width": 0.0,
            "include_numbers": False, "include_tip": False, "include_ticks": False,
        },
    )
    ax.move_to(list(center))
    frame = _frame_axes(scene, ax, (x_range[0], x_range[1]), (y_range[0], y_range[1]), stroke_width=2.1)
    tick_marks, tick_labels = _make_tick_groups(
        scene, ax, x_range, y_range, x_ticks=x_ticks, y_ticks=y_ticks, tick_font_size=tick_font_size,
    )
    return ax, frame, VGroup(frame, tick_marks, tick_labels)


def _legend_entry(scene, label, color, scale_f=0.62):
    from manim import Line, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.46, 0.0, 0.0], color=color, stroke_width=4.6)
    txt = scene.make_text(label, color=color).scale(scale_f)
    return VGroup(swatch, txt).arrange(RIGHT, buff=0.16)


def _math_legend_entry(scene, tex, color, font_size=24):
    from manim import Line, MathTex, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.46, 0.0, 0.0], color=color, stroke_width=4.6)
    mt = MathTex(tex, font_size=font_size, color=color)
    return VGroup(swatch, mt).arrange(RIGHT, buff=0.16)

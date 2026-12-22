#!/usr/bin/env python3
import argparse
import concurrent.futures
import glob
import os
import shutil
import subprocess
import sys
import time

KERNEL_CU_SRCS = [
    "src/weights.cu",
    "src/kernels/dense.cu",
    "src/kernels/hc4.cu",
    "src/kernels/ple.cu",
    "src/kernels/gdn.cu",
    "src/kernels/qsa.cu",
    "src/kernels/moe_nvfp4.cu",
    "src/kernels/dflash2.cu",
    "src/kernels/vision.cu",
    "src/kv_l2_cache.cu",
]

ENGINE_CU_SRCS = [
    "src/engine.cu",
    "src/http/pico_engine_runner.cu",
    "src/main.cu",
]

CPP_SRCS = [
    "src/safetensors.cpp",
    "src/http/tokenizer.cpp",
    "src/http/qwen4_chat.cpp",
    "src/http/vision_prep.cpp",
    "src/http/metrics_store.cpp",
    "src/http/http_server.cpp",
]


def find_cxx() -> str:
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        return env_cxx
    tc_root = os.environ.get("PICO_TOOLCHAIN_ROOT", "")
    if tc_root:
        cand = os.path.join(tc_root, "bin", "g++")
        if os.path.exists(cand):
            return cand
    found = shutil.which("g++")
    if found:
        return found
    raise RuntimeError("g++ not found (set CXX or PICO_TOOLCHAIN_ROOT)")


def find_nvcc() -> str:
    env_nvcc = os.environ.get("NVCC")
    if env_nvcc:
        return env_nvcc
    cuda_dir = os.environ.get("PICO_CUDA13_DIR", "cuda13")
    cand = os.path.join(cuda_dir, "rt", "bin", "nvcc")
    if os.path.exists(cand):
        return cand
    found = shutil.which("nvcc")
    if found:
        return found
    raise RuntimeError("nvcc not found (set NVCC or install user-space CUDA 13.5 under ./cuda13)")


def obj_path(src: str) -> str:
    rel = src[len("src/"):]
    base, _ = os.path.splitext(rel)
    return os.path.join("build", base + ".o")


def newest_mtime(patterns) -> float:
    mt = 0.0
    for pat in patterns:
        for p in glob.glob(pat):
            mt = max(mt, os.path.getmtime(p))
    return mt


def src_hdr_mtime(src: str) -> float:
    core_pats = ("src/common.cuh", "src/weights.cuh", "src/safetensors.hpp", "src/kernels/*.cuh")
    all_pats = ("src/*.cuh", "src/*.hpp", "src/kernels/*.cuh", "src/http/*.hpp", "src/http/*.cuh")
    if src in ("src/engine.cu", "src/kv_l2_cache.cu", "src/main.cu", "src/http/pico_engine_runner.cu"):
        return newest_mtime(all_pats)
    if src.startswith("src/http/"):
        return newest_mtime(("src/http/*.hpp", "src/http/*.cuh"))
    return newest_mtime(core_pats)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels-only", action="store_true", help="Compile only the 16 non-engine .o files")
    ap.add_argument("--force", action="store_true", help="Recompile all selected objects")
    ap.add_argument("-j", "--jobs", type=int, default=8)
    ap.add_argument("-o", "--output", default="build/pico-qwen38")
    args = ap.parse_args()

    env = os.environ.copy()
    tc_root = os.environ.get("PICO_TOOLCHAIN_ROOT", "")
    if tc_root:
        tc_dirs = [os.path.join(tc_root, "bin"), os.path.join(tc_root, "usr", "bin")]
        existing_tc = [d for d in tc_dirs if os.path.isdir(d)]
        if existing_tc:
            env["PATH"] = ":".join(existing_tc) + ":" + env.get("PATH", "")
        tc_libs = [
            os.path.join(tc_root, "usr", "lib", "aarch64-linux-gnu"),
            os.path.join(tc_root, "lib", "aarch64-linux-gnu"),
            os.path.join(tc_root, "usr", "lib", "gcc", "aarch64-linux-gnu", "13"),
        ]
        existing_libs = [d for d in tc_libs if os.path.isdir(d)]
        if existing_libs:
            env["LD_LIBRARY_PATH"] = ":".join(existing_libs) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
            env["LIBRARY_PATH"] = ":".join(existing_libs) + (":" + env["LIBRARY_PATH"] if env.get("LIBRARY_PATH") else "")

    cxx = find_cxx()
    nvcc = find_nvcc()
    os.makedirs("build/kernels", exist_ok=True)
    os.makedirs("build/http", exist_ok=True)

    cu_srcs = list(KERNEL_CU_SRCS) + ([] if args.kernels_only else list(ENGINE_CU_SRCS))
    cpp_srcs = list(CPP_SRCS)

    tasks = []
    all_objs = []
    for src in cu_srcs:
        out = obj_path(src)
        all_objs.append(out)
        h_mt = src_hdr_mtime(src)
        need = args.force or (not os.path.exists(out)) or (os.path.getmtime(out) < max(os.path.getmtime(src), h_mt))
        if need:
            cmd = [
                nvcc,
                "-ccbin", cxx,
                "-O3", "-std=c++20",
                "-gencode", "arch=compute_110a,code=sm_110a",
                "--use_fast_math",
                "-Xcompiler", "-O3 -pthread -fopenmp -Wall -Wno-unused-parameter -Wno-sign-compare",
                "-Xptxas", "-v",
                "-Isrc",
                "-c", src, "-o", out,
            ]
            tasks.append((src, out, cmd))

    for src in cpp_srcs:
        out = obj_path(src)
        all_objs.append(out)
        h_mt = src_hdr_mtime(src)
        need = args.force or (not os.path.exists(out)) or (os.path.getmtime(out) < max(os.path.getmtime(src), h_mt))
        if need:
            cmd = [
                cxx,
                "-O3", "-std=c++20",
                "-Wall", "-Wextra", "-Wno-unused-parameter",
                "-pthread", "-fopenmp",
                "-Isrc",
                "-c", src, "-o", out,
            ]
            tasks.append((src, out, cmd))

    print(f"[build_thor] nvcc={nvcc} cxx={cxx} selected_objs={len(all_objs)} to_compile={len(tasks)} jobs={args.jobs}", flush=True)
    t0 = time.time()

    def run_one(item):
        src, out, cmd = item
        s0 = time.time()
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        dt = time.time() - s0
        return src, out, p.returncode, dt, p.stdout

    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(run_one, it) for it in tasks]
        for fut in concurrent.futures.as_completed(futs):
            src, out, rc, dt, log = fut.result()
            status = "OK" if rc == 0 else f"FAIL(rc={rc})"
            print(f"[{status}] {src} -> {out} ({dt:.1f}s)", flush=True)
            if rc != 0:
                failed += 1
                print(log, flush=True)
            else:
                for line in log.splitlines():
                    if "spill" in line and ("0 bytes spill" not in line):
                        print(f"  [ptxas] {line}", flush=True)
                    elif "warning:" in line.lower() or "error:" in line.lower():
                        print(f"  [diag]  {line}", flush=True)

    if failed:
        print(f"[build_thor] FAILED: {failed} object(s) failed to compile.", flush=True)
        return 1

    if args.kernels_only:
        print(f"[build_thor] All {len(all_objs)} kernel/HTTP objects ready in {time.time() - t0:.1f}s.", flush=True)
        return 0

    cuda_dir = os.environ.get("PICO_CUDA13_DIR", "cuda13")
    link_cmd = [
        nvcc, "-ccbin", cxx,
        "-gencode", "arch=compute_110a,code=sm_110a",
        *all_objs,
        "-o", args.output,
    ]
    for sub in ("cublas/lib", "compat", "rt/lib"):
        libdir = os.path.join(cuda_dir, sub)
        if os.path.isdir(libdir):
            link_cmd.append(f"-L{libdir}")
    rpath_entries = [
        "$ORIGIN/../cuda13/cublas/lib",
        "$ORIGIN/../cuda13/compat",
        "$ORIGIN/../cuda13/rt/lib",
    ]
    if os.path.isabs(cuda_dir):
        rpath_entries.extend([
            os.path.join(cuda_dir, "cublas/lib"),
            os.path.join(cuda_dir, "compat"),
            os.path.join(cuda_dir, "rt/lib"),
        ])
    link_cmd.extend([
        "-Xlinker", "--disable-new-dtags",
        "-Xlinker", "-rpath," + ":".join(rpath_entries),
        "-lcublas", "-lcublasLt", "-lcuda", "-lcudart", "-lpthread", "-lgomp",
    ])
    print(f"[build_thor] Linking {args.output} ...", flush=True)
    p = subprocess.run(link_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        print(p.stdout, flush=True)
        return p.returncode
    print(f"[build_thor] Linked {args.output} in {time.time() - t0:.1f}s total.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

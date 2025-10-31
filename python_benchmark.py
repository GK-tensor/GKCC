import numpy as np
import time
import subprocess
import re

def run_command(cmd):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return result.stdout

def benchmark_matmul(sizes):
    print("Benchmarking GEMM (size x time x GFlops)")
    for n in sizes:
        flops = 2 * n ** 3

        # NumPy
        A = np.ones((n, n), dtype=np.float32)
        B = np.ones((n, n), dtype=np.float32)
        start = time.time()
        C = np.dot(A, B)
        numpy_time = time.time() - start
        numpy_gflops = flops / numpy_time / 1e9

        # PyTorch
        output = run_command("python3 benchmarks/pytorch_benchmark.py")
        pytorch_times = re.findall(r"PyTorch GEMM time for (\d+)x\d+: ([\d.]+)", output)
        pytorch_time = float(pytorch_times[0][1]) if pytorch_times else 0.0
        pytorch_gflops = flops / pytorch_time / 1e9 if pytorch_time > 0 else 0.0

        # GKCC
        output = run_command("./benchmark_matmul")
        gkcc_times = re.findall(r"GKCC GEMM time for (\d+)x\d+ \(adaptive\): ([\d.]+)", output)
        gkcc_time = float(gkcc_times[0][1]) if gkcc_times else 0.0
        gkcc_gflops = flops / gkcc_time / 1e9 if gkcc_time > 0 else 0.0

        print(f"Size {n}x{n}:")
        print(f"  NumPy: {numpy_time:.4f}s, {numpy_gflops:.2f} GFlops")
        print(f"  PyTorch: {pytorch_time:.4f}s, {pytorch_gflops:.2f} GFlops")
        print(f"  GKCC: {gkcc_time:.4f}s, {gkcc_gflops:.2f} GFlops")

if __name__ == "__main__":
    sizes = [500, 1000, 1500]
    benchmark_matmul(sizes)
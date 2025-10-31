import torch
import time

sizes = [500, 1000, 1500]

for n in sizes:
    A = torch.ones(n, n)
    B = torch.ones(n, n)

    start = time.time()
    C = torch.mm(A, B)
    end = time.time()

    print(f"PyTorch GEMM time for {n}x{n}: {end - start} s")
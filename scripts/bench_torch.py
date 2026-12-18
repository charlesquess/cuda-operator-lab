import torch
import time

torch.manual_seed(0)
rows, hidden = 4096, 4096
x = torch.randn(rows, hidden, device="cuda", dtype=torch.float32)
gamma = torch.randn(hidden, device="cuda", dtype=torch.float32) + 1.0
beta = torch.randn(hidden, device="cuda", dtype=torch.float32)
torch.nn.functional.layer_norm(x, (hidden,), gamma, beta)
torch.softmax(x, dim=-1)
torch.cuda.synchronize()

def bench(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters

ln = bench(lambda: torch.nn.functional.layer_norm(x, (hidden,), gamma, beta))
sm = bench(lambda: torch.softmax(x, dim=-1))
bytes_rw = 2 * rows * hidden * 4
print(f"torch layernorm_ms={ln:.4f} effective_gbps={bytes_rw / (ln * 1e6):.1f}")
print(f"torch softmax_ms={sm:.4f} effective_gbps={bytes_rw / (sm * 1e6):.1f}")

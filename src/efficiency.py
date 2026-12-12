import os
from pathlib import Path

def peak_vram_mb():
    import torch
    if not torch.cuda.is_available():
        return 0.0
    peak = torch.cuda.max_memory_allocated() / (1024*1024)
    torch.cuda.reset_peak_memory_stats()
    return round(peak, 1)

def dir_size_mb(path):
    total=0
    for dirpath,_,filenames in os.walk(path):
        for f in filenames:
            total += os.path.getsize(os.path.join(dirpath, f))
    return round(total / (1024*1024), 1)

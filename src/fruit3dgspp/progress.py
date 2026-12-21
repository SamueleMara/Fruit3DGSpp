"""Progress bars, phase timing and memory reporting for long stage phases (one shared helper set, so every
stage reports alike: a tqdm bar per loop, a start / done line per phase with elapsed time and memory)."""

import contextlib
import resource
import sys
import time


def progress(iterable, desc, total=None, unit="it"):
    """Wrap `iterable` in a tqdm bar on stderr.

    Args:
        iterable: what the phase loops over.
        desc: phase name shown before the bar (e.g. "[semantic-debug] consistency").
        total: number of items when len(iterable) is unknown (generators).
        unit: item unit shown in the rate (e.g. "view", "file").

    Returns the tqdm iterator (use .set_postfix_str for live per-item numbers). The bar always draws (also
    when stderr is a pipe, e.g. the launchers tee it into the log) and refreshes at most once per second so
    logs stay small.
    """
    from tqdm import tqdm
    return tqdm(iterable, desc=desc, total=total, unit=unit, file=sys.stderr, mininterval=1.0, leave=True)


def memory_gb():
    """(current RSS, peak RSS, current GPU allocated, peak GPU allocated) in GB; GPU values None without CUDA.

    RSS from /proc/self/statm (Linux) and getrusage (peak); GPU from torch's caching allocator (tensors only,
    not the CUDA context).
    """
    try:
        with open("/proc/self/statm") as f:
            rss = int(f.read().split()[1]) * resource.getpagesize() / 2 ** 30
    except OSError:
        rss = float("nan")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20      # kB on Linux
    gpu = gpu_peak = None
    torch = sys.modules.get("torch")                                         # never import torch just to report
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        gpu = torch.cuda.memory_allocated() / 2 ** 30
        gpu_peak = torch.cuda.max_memory_allocated() / 2 ** 30
    return rss, peak, gpu, gpu_peak


def memory_note():
    """Short text 'RAM 4.1 GB (peak 9.8) | GPU 1.2 GB (peak 3.4)' for logs and tqdm postfixes."""
    rss, peak, gpu, gpu_peak = memory_gb()
    s = "RAM {:.1f} GB (peak {:.1f})".format(rss, peak)
    if gpu is not None:
        s += " | GPU {:.1f} GB (peak {:.1f})".format(gpu, gpu_peak)
    return s


@contextlib.contextmanager
def phase(name, log=print):
    """Log '<name> ...' on entry and '<name> done in Xs | memory' on exit (also on failure, then 'FAILED').

    Args:
        name: phase label including the stage prefix, e.g. "[lift] finalize".
        log: logger (print or pipeline.make_logger output).
    """
    t0 = time.time()
    log("{} ...".format(name))
    try:
        yield
    except BaseException:
        log("{} FAILED after {:.1f}s | {}".format(name, time.time() - t0, memory_note()))
        raise
    log("{} done in {:.1f}s | {}".format(name, time.time() - t0, memory_note()))

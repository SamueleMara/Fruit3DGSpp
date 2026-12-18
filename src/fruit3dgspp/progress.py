"""Progress bars for long stage phases (one shared helper, so every stage reports alike)."""

import sys


def progress(iterable, desc, total=None, unit="it"):
    """Wrap `iterable` in a tqdm bar on stderr.

    Args:
        iterable: what the phase loops over.
        desc: phase name shown before the bar (e.g. "[semantic-debug] consistency").
        total: number of items when len(iterable) is unknown (generators).
        unit: item unit shown in the rate (e.g. "view", "file").

    Returns the tqdm iterator. The bar always draws (also when stderr is a
    pipe, e.g. the launchers tee it into the log) and refreshes at most once
    per second so logs stay small.
    """
    from tqdm import tqdm
    return tqdm(iterable, desc=desc, total=total, unit=unit, file=sys.stderr, mininterval=1.0, leave=True)

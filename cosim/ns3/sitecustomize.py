"""Imported at start-up by the Python that ns-3 embeds for Sionna RT (see ns3_bridge.ns3_env).

Sets Dr.Jit's worker pool to COOPUQ_DRJIT_THREADS threads (0 by default: no pool, ray tracing
runs on the calling thread). Dr.Jit's thread pool (nanothread) intermittently aborts ns-3 with
"queue.cpp:357: remain == 1"; it hit about 30% of the 10-robot co-simulations, also with only
2 workers. Without the pool, ray tracing is several times slower per call.
"""
import os
import sys

try:
    import drjit as _dr
    _dr.set_thread_count(int(os.environ["COOPUQ_DRJIT_THREADS"]))
    print(f"[sitecustomize] Dr.Jit worker threads: {_dr.thread_count()}", file=sys.stderr, flush=True)
except Exception as e:
    print(f"[sitecustomize] thread cap not applied: {e!r}", file=sys.stderr, flush=True)

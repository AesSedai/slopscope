"""Run independent work on each selected GPU with a single progress display."""

from __future__ import annotations

import multiprocessing
import os
from multiprocessing.connection import wait


def _run_worker(target, gpu, args, log_dir, events):
    # Native CUDA warnings bypass Python and tqdm. Keep stderr and any fatal
    # traceback in the worker's own log until this child exits.
    with (log_dir / f"gpu_{gpu}.log").open("a") as log:
        os.dup2(log.fileno(), 2)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with events:
        target(events.send, *args)


def run_gpu_workers(target, assignments, log_dir, report):
    """Start one process per GPU and forward its events to the caller."""
    ctx = multiprocessing.get_context("spawn")
    log_dir.mkdir(parents=True, exist_ok=True)
    workers = {}
    pipes = []
    try:
        for gpu, args in assignments:
            recv, send = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=_run_worker, args=(target, gpu, args, log_dir, send))
            proc.start()
            send.close()
            pipes.append(recv)
            workers[gpu] = proc

        while pipes:
            for pipe in wait(pipes):
                try:
                    event = pipe.recv()
                except EOFError:
                    pipe.close()
                    pipes.remove(pipe)
                else:
                    report(event)

        for proc in workers.values():
            proc.join()
        failed = {gpu: proc.exitcode for gpu, proc in workers.items() if proc.exitcode}
        if failed:
            raise RuntimeError(f"GPU workers failed (GPU: exit code) {failed}. See {log_dir}/gpu_*.log.")
    finally:
        for pipe in pipes:
            pipe.close()
        for proc in workers.values():
            if proc.is_alive():
                proc.terminate()
                proc.join()

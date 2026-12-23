"""Run independent CPU experiments in input order, or serially for debugging."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import pickle


def _packed(function, job):
    # Return ordinary bytes so PyTorch does not need a shared-memory daemon
    # to transfer state_dict tensors from the worker to the parent.
    return pickle.dumps(function(job), protocol=pickle.HIGHEST_PROTOCOL)


def run_many(function, jobs, workers):
    if workers == 1:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return [pickle.loads(data) for data in pool.map(partial(_packed, function), jobs)]

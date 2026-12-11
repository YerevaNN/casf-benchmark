from casf_benchmark.validation.slurm_workflow import (
    slurm_array_batches,
    slurm_array_spec,
)


def test_slurm_array_spec_collapses_contiguous_indices() -> None:
    assert slurm_array_spec([]) == ""
    assert slurm_array_spec([0, 1, 2, 4, 7, 8, 8]) == "0-2,4,7-8"


def test_slurm_array_batches_use_scheduler_safe_local_indices() -> None:
    assert slurm_array_batches([0, 1000, 1001, 1003, 7041], 1001) == [
        (0, [0, 1000]),
        (1001, [0, 2]),
        (7007, [34]),
    ]

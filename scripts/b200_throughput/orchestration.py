"""Four independent GPU replicas with one shared experiment budget and decision."""
from collections import Counter


def partition(items, rank, world_size):
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError('Invalid worker rank/world size')
    return items[rank::world_size]


def worker_limits(limits, world_size):
    if any(limit % world_size for limit in limits.values()):
        raise ValueError('Budget cannot be divided evenly among workers')
    return {stage: limit // world_size for stage, limit in limits.items()}


def aggregate_stage(stage, reports, complete_wall_seconds, expected_attempts):
    if sum(r['attempts'] for r in reports) != expected_attempts:
        raise ValueError('Four-GPU stage coverage does not match the frozen budget')
    if len({r['cap'] for r in reports}) != 1:
        raise ValueError('Workers used different pipeline settings')
    successes = sum(r['successes'] for r in reports)
    failures = Counter()
    for report in reports:
        failures.update(report['failure_counts'])
    if successes + sum(failures.values()) != expected_attempts:
        raise ValueError('Missing terminal attempt outcomes')
    start = min(r['started_at_unix'] for r in reports)
    end = max(r['finished_at_unix'] for r in reports)
    if complete_wall_seconds <= 0 or end <= start or complete_wall_seconds + .01 < end - start:
        raise ValueError('Invalid complete-stage timing')
    return {
        'stage': stage, 'gpu_count': len(reports), 'attempts': expected_attempts,
        'successes': successes, 'failure_counts': dict(failures), 'cap': reports[0]['cap'],
        'wall_seconds': complete_wall_seconds, 'cold_wall_seconds': complete_wall_seconds,
        'successful_conformers_per_second': successes / complete_wall_seconds,
        'attempts_per_second': expected_attempts / complete_wall_seconds,
        'generation_to_final_commit_span_seconds': end - start,
        'steady_successful_conformers_per_second': successes / (end - start),
        'eligible': all(r['eligible'] for r in reports),
        'parity_passed': all(r['parity_passed'] for r in reports),
        'coordinate_max_difference': max(r['coordinate_max_difference'] for r in reports),
        'minimum_free_vram_fraction': min(r['minimum_free_vram_fraction'] for r in reports),
        'node_inflight_upper_bound': sum(r['cap'] for r in reports),
        'gpu_seconds_allocated': len(reports) * complete_wall_seconds,
        'workers': reports,
        'timing_note': 'Complete wall time measures the Slurm step including all four model loads, warmup/replay, work, draining, storage and process teardown. The work-span metric runs from the first worker beginning generation to the last committing; it includes any startup skew. Worker durations are not summed to calculate throughput.',
    }


def choose_screen(screens, minimum_gain):
    if not screens or not screens[0]['eligible']:
        raise ValueError('No valid control configuration')
    selected = screens[0]
    for result in screens[1:]:
        if result['eligible'] and result['wall_seconds'] < selected['wall_seconds'] * (1 - minimum_gain) and result['successful_conformers_per_second'] > selected['successful_conformers_per_second']:
            selected = result
    return selected

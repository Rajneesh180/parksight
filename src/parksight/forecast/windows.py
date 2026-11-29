from __future__ import annotations


def window_starts(steps: int, lookback: int, horizon: int) -> list[int]:
    return list(range(lookback, steps - horizon + 1))


def time_split(count: int, train: float = 0.7, val: float = 0.15) -> tuple[list[int], list[int], list[int]]:
    first = int(count * train)
    second = int(count * (train + val))
    return list(range(first)), list(range(first, second)), list(range(second, count))


def purged_split(
    starts: list[int], horizon: int, train: float = 0.7, val: float = 0.15
) -> tuple[list[int], list[int], list[int]]:
    """Separate target dates across train, validation and test partitions."""
    if horizon < 1 or not 0 < train < train + val < 1:
        raise ValueError("invalid split parameters")
    if starts != sorted(set(starts)):
        raise ValueError("window starts must be strictly increasing")
    first, second, third = time_split(len(starts), train, val)
    if not first or not second or not third:
        raise ValueError("insufficient windows for chronological evaluation")
    val_boundary = starts[second[0]]
    test_boundary = starts[third[0]]
    train_starts = [starts[i] for i in first if starts[i] + horizon <= val_boundary]
    val_starts = [starts[i] for i in second if starts[i] + horizon <= test_boundary]
    test_starts = [starts[i] for i in third]
    if not train_starts or not val_starts:
        raise ValueError("insufficient windows after purging overlapping targets")
    return train_starts, val_starts, test_starts

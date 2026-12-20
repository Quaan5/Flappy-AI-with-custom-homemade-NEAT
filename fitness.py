def fitness_delta(
    time_alive: float = 0.0,
    *,
    passed_pipe: bool = False,
    collided: bool = False,
) -> float:
    return time_alive + (5 if passed_pipe else 0) - (5 if collided else 0)

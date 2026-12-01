import numpy as np


def evaluate(x, objective):
    value = np.asarray(objective(x))
    if (
        value.ndim != 0
        or not np.issubdtype(value.dtype, np.number)
        or np.iscomplexobj(value)
    ):
        raise ValueError("Objective must return one real number.")

    value = float(value)
    if not np.isfinite(value):
        raise ValueError("Objective returned a non-finite value.")
    return value


def bat_algorithm(
    objective, dim=10, lb=-5.12, ub=5.12, n=10, t_max=1000,
    f_min=0, f_max=2, A0=1.0, r0=0.5,
    alpha=0.97, gamma=0.1, sigma=0.1, seed=None,
):
    rng = np.random.default_rng(seed)

    positions = lb + (ub - lb) * rng.random((n, dim))
    velocities = np.zeros((n, dim))
    
    A = np.full(n, A0, dtype=float)
    r = np.full(n, r0, dtype=float)
    r0 = r.copy()

    fitness = np.array([evaluate(pos, objective) for pos in positions], dtype=float)
    best_idx = np.argmin(fitness)
    best = positions[best_idx].copy()
    f_best = fitness[best_idx]

    for t in range(t_max):
        for i in range(n):
            frequency = f_min + (f_max - f_min) * rng.random()
            velocities[i] += (positions[i] - best) * frequency
            candidate = positions[i] + velocities[i]
            
            if rng.random() > r[i]:
                candidate = best + sigma * rng.standard_normal(dim) * np.mean(A)

            if np.any(candidate < lb) or np.any(candidate > ub):
                np.clip(candidate, lb, ub, out=candidate)

            f_new = evaluate(candidate, objective)
            if f_new <= f_best:
                best = candidate.copy()
                f_best = f_new

            if f_new <= fitness[i] and rng.random() < A[i]:
                positions[i] = candidate
                fitness[i] = f_new
                A[i] = alpha * A[i]
                r[i] = r0[i] * (1 - np.exp(-gamma * (t + 1)))

    return best, f_best


def bat_algorithm_steps(
    objective,
    dim=10,
    lb=-5.12,
    ub=5.12,
    n=10,
    t_max=1000,
    f_min=0,
    f_max=2,
    A0=1.0,
    r0=0.5,
    alpha=0.97,
    gamma=0.1,
    sigma=0.1,
    seed=None,
):
    rng = np.random.default_rng(seed)

    positions = lb + (ub - lb) * rng.random((n, dim))
    velocities = np.zeros((n, dim))

    A = np.full(n, A0, dtype=float)
    r = np.full(n, r0, dtype=float)
    r0 = r.copy()

    fitness = np.array([evaluate(pos, objective) for pos in positions], dtype=float)
    best_idx = np.argmin(fitness)
    best = positions[best_idx].copy()
    f_best = fitness[best_idx]

    yield dict(
        iteration=0,
        pos=positions.copy(),
        best=best.copy(),
        f=float(f_best),
        A=float(np.mean(A)),
        r=float(np.mean(r)),
        cands=np.empty((0, dim)),
    )

    for t in range(t_max):
        cands = []

        for i in range(n):
            frequency = f_min + (f_max - f_min) * rng.random()
            velocities[i] += (positions[i] - best) * frequency
            candidate = positions[i] + velocities[i]

            if rng.random() > r[i]:
                candidate = best + sigma * rng.standard_normal(dim) * np.mean(A)

            cands.append(candidate.copy())

            if np.any(candidate < lb) or np.any(candidate > ub):
                np.clip(candidate, lb, ub, out=candidate)

            f_new = evaluate(candidate, objective)

            if f_new <= f_best:
                best = candidate.copy()
                f_best = f_new

            if f_new <= fitness[i] and rng.random() < A[i]:
                positions[i] = candidate
                fitness[i] = f_new
                A[i] = alpha * A[i]
                r[i] = r0[i] * (1 - np.exp(-gamma * (t + 1)))

        yield dict(
            iteration=t + 1,
            pos=positions.copy(),
            best=best.copy(),
            f=float(f_best),
            A=float(np.mean(A)),
            r=float(np.mean(r)),
            cands=np.array(cands),
        )

import numpy as np

DEFAULTS = dict(mode="hybrid", grid_size=111, ants=40, elite=5,
                evaporation=0.18, exploration=0.25, local_share=0.4)


class Budget:
    def __init__(self, f, bounds, max_nfe, constraints):
        self.f, self.max_nfe = f, max_nfe
        self.lo, self.hi = np.asarray(bounds, dtype=float).T
        self.constraints = constraints or ()
        self.nfe = 0
        self.best_x, self.best_f = (self.lo + self.hi) / 2, np.inf
        self.history, self.switches, self.snapshots, self.path = [], [], [], []

    @property
    def left(self):
        return self.max_nfe - self.nfe

    def eval(self, x):
        if not self.left:
            return np.inf
        self.nfe += 1
        value = float(self.f(x))
        violation = sum(max(0.0, g(x)) for g in self.constraints)
        if violation == 0 and value < self.best_f:
            self.best_x, self.best_f = x.copy(), value
            self.path.append(self.best_x)
        self.history.append(self.best_f)
        return value + 1e6 * violation

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points)))


def axes(lo, hi, size):
    return [np.linspace(a, b, size) for a, b in zip(lo, hi)]


def probabilities(trail, exploration):
    return (1 - exploration) * trail / trail.sum() + exploration / trail.size


def ant_search(B, rng, stop, p):
    B.stage("Муравьи")
    size = p["grid_size"]
    x_axis, y_axis = axes(B.lo, B.hi, size)
    first_trail = np.ones(size)
    second_trail = np.ones((size, size))

    points = None
    while B.nfe < stop:
        count = min(p["ants"], stop - B.nfe)
        p_first = probabilities(first_trail, p["exploration"])
        first = rng.choice(size, size=count, p=p_first)
        second = np.array([
            rng.choice(size, p=probabilities(second_trail[i], p["exploration"]))
            for i in first
        ])
        points = np.column_stack((x_axis[first], y_axis[second]))
        scores = [B.eval(point) for point in points]
        if not B.snapshots:
            B.snap("Первая группа", points)

        first_trail *= 1 - p["evaporation"]
        second_trail *= 1 - p["evaporation"]
        leaders = np.argsort(scores, kind="stable")[:p["elite"]]
        for rank, leader in enumerate(leaders, 1):
            i, j = first[leader], second[leader]
            first_trail[i] += 1 / rank
            second_trail[i, j] += 1 / rank

    if points is not None:
        B.snap("Конец поиска муравьев", points)


def scan_grid(B, lo, hi, size, limit):
    x_axis, y_axis = axes(lo, hi, size)
    points = np.array([(x, y) for x in x_axis for y in y_axis])[:limit]
    for point in points:
        B.eval(point)
    return points


def refine_grid(B, half_width):
    B.stage("Сгущение сетки")
    tolerance = (B.hi - B.lo) * 1e-9
    points = None
    while B.left and np.any(half_width > tolerance):
        center = B.best_x
        lo = np.maximum(B.lo, center - half_width)
        hi = np.minimum(B.hi, center + half_width)
        points = scan_grid(B, lo, hi, 7, B.left)
        half_width = half_width * 0.5
    if points is not None:
        B.snap("Последняя мелкая сетка", points)


def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    B = Budget(f, bounds, max_nfe, constraints)
    rng = np.random.default_rng(seed)
    global_budget = max_nfe - int(max_nfe * p["local_share"])
    width = B.hi - B.lo

    if p["mode"] == "grid":
        B.stage("Грубая сетка")
        size = max(1, int(np.sqrt(global_budget)))
        scan_grid(B, B.lo, B.hi, size, global_budget)
    else:
        size = p["grid_size"]
        stop = max_nfe if p["mode"] == "ants" else global_budget
        ant_search(B, rng, stop, p)

    if B.left and p["mode"] != "ants":
        refine_grid(B, 2 * width / max(1, size - 1))

    return dict(x=B.best_x, f=B.best_f, nfe=B.nfe, history=B.history,
                switches=B.switches, snapshots=B.snapshots, path=np.array(B.path))

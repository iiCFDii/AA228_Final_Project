"""Ten room Skeld map."""
import numpy as np

ROOMS = ["Cafeteria", "Weapons", "MedBay", "Upper Engine", "Reactor",
         "Security", "Lower Engine", "Electrical", "Storage", "Admin"]
(CAFETERIA, WEAPONS, MEDBAY, UPPER_ENGINE, REACTOR,
 SECURITY, LOWER_ENGINE, ELECTRICAL, STORAGE, ADMIN) = range(10)
N_ROOMS = len(ROOMS)

EDGES = [(CAFETERIA, WEAPONS), (CAFETERIA, MEDBAY), (CAFETERIA, UPPER_ENGINE),
         (CAFETERIA, ADMIN), (CAFETERIA, STORAGE), (MEDBAY, UPPER_ENGINE),
         (UPPER_ENGINE, REACTOR), (UPPER_ENGINE, SECURITY), (REACTOR, SECURITY),
         (REACTOR, LOWER_ENGINE), (SECURITY, LOWER_ENGINE), (LOWER_ENGINE, ELECTRICAL),
         (ELECTRICAL, STORAGE), (STORAGE, ADMIN)]

CAMERA_ROOMS = (CAFETERIA, MEDBAY, ADMIN, ELECTRICAL)

_nb = [[] for _ in range(N_ROOMS)]
for a, b in EDGES:
    _nb[a].append(b)
    _nb[b].append(a)
NEIGHBORS = tuple(tuple(sorted(n)) for n in _nb)


def _distances():
    d = np.full((N_ROOMS, N_ROOMS), -1, dtype=int)
    for s in range(N_ROOMS):
        d[s, s] = 0
        frontier = [s]
        while frontier:
            nxt = []
            for u in frontier:
                for v in NEIGHBORS[u]:
                    if d[s, v] < 0:
                        d[s, v] = d[s, u] + 1
                        nxt.append(v)
            frontier = nxt
    return d


DIST = _distances()

# STEPS[a][b]: neighbors of a that lie on a shortest path from a to b (empty when a == b)
STEPS = tuple(tuple(tuple(n for n in NEIGHBORS[a] if DIST[n, b] == DIST[a, b] - 1)
                    for b in range(N_ROOMS)) for a in range(N_ROOMS))

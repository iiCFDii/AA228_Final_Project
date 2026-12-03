from detective.map import (EDGES, NEIGHBORS, DIST, STEPS, N_ROOMS, CAFETERIA, WEAPONS,
                           LOWER_ENGINE, SECURITY, ADMIN, ELECTRICAL)


def test_edges():
    assert len(EDGES) == 14
    assert len({frozenset(e) for e in EDGES}) == 14
    for a in range(N_ROOMS):
        for b in NEIGHBORS[a]:
            assert a in NEIGHBORS[b]
    assert NEIGHBORS[WEAPONS] == (CAFETERIA,)


def test_distances():
    assert (DIST >= 0).all()            # connected
    assert (DIST == DIST.T).all()
    assert DIST[WEAPONS, LOWER_ENGINE] == 4
    assert DIST[CAFETERIA, SECURITY] == 2
    assert DIST[ADMIN, ELECTRICAL] == 2


def test_steps():
    for a in range(N_ROOMS):
        assert STEPS[a][a] == ()
        for b in range(N_ROOMS):
            if a != b:
                assert STEPS[a][b]
                for n in STEPS[a][b]:
                    assert n in NEIGHBORS[a] and DIST[n, b] == DIST[a, b] - 1

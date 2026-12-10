"""Maze graph over the raw tile grid (31 rows x 28 columns, see pacman_gym.env).

Tile codes: 0 empty, 1 wall, 2 dot, 3 power pellet, 4 ghost-house door. Walls and the door are not traversable;
everything else is. A row whose first and last tiles are both traversable is a tunnel: moving left from column 0
arrives at column 27 and vice versa (pacman.c wraps the same way, see ph_bfs_dir).

Tiles are (x, y) with x the column 0..27 (right is +x) and y the playfield row 0..30 (down is +y); the same indexing
as raw["tiles"][y][x]. Actions are the env's primitive ids: 0 noop, 1 up, 2 down, 3 left, 4 right.
Used by the skill helpers and by the evaluator, so both measure distances the same way."""
import functools

import numpy as np

ROWS, COLS = 31, 28
NOOP, UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3, 4
ACTION_VEC = {UP: (0, -1), DOWN: (0, 1), LEFT: (-1, 0), RIGHT: (1, 0)}
MOVE_ACTIONS = (UP, DOWN, LEFT, RIGHT)          # fixed order: iteration over moves is deterministic
WALL, DOOR, DOT, PILL = 1, 4, 2, 3
PIXELS_PER_TILE, SCREEN_ROW0 = 8, 3


def blocked_bytes(tiles):
    """1 where a tile is a wall or the door, as bytes (hashable cache key for the static maze layout)."""
    t = np.asarray(tiles)
    return ((t == WALL) | (t == DOOR)).astype(np.uint8).tobytes()


def step_tile(x, y, action):
    """Tile after one step in `action`, wrapping horizontally; ignores walls. NOOP stays."""
    dx, dy = ACTION_VEC.get(action, (0, 0))
    return (x + dx) % COLS, y + dy


class MazeGraph:
    """Static traversability graph with BFS distances. Nodes are indices y * COLS + x."""

    def __init__(self, blocked):
        self.blocked = blocked
        free = [[not blocked[y * COLS + x] for x in range(COLS)] for y in range(ROWS)]
        adjacency, moves = [], []
        for y in range(ROWS):
            for x in range(COLS):
                options = []
                if free[y][x]:
                    for a in MOVE_ACTIONS:
                        nx, ny = step_tile(x, y, a)
                        if not (0 <= ny < ROWS) or not free[ny][nx]:
                            continue
                        if a in (LEFT, RIGHT) and abs(nx - x) > 1 and not (free[y][0] and free[y][COLS - 1]):
                            continue
                        options.append((a, ny * COLS + nx))
                moves.append(tuple(options))
                adjacency.append(tuple(n for _, n in options))
        self.adjacency, self.moves = tuple(adjacency), tuple(moves)

    def walkable(self, x, y):
        return 0 <= x < COLS and 0 <= y < ROWS and not self.blocked[y * COLS + x]

    def bfs(self, sources, limit=None):
        """Distances (list, -1 = unreachable) from the nearest of `sources` (node indices). Returns (dist, visited)."""
        dist = [-1] * (ROWS * COLS)
        frontier = []
        for s in sources:
            if 0 <= s < len(dist) and dist[s] < 0 and not self.blocked[s]:
                dist[s] = 0
                frontier.append(s)
        visited, d = len(frontier), 0
        while frontier and (limit is None or d < limit):
            d += 1
            nxt = []
            for n in frontier:
                for m in self.adjacency[n]:
                    if dist[m] < 0:
                        dist[m] = d
                        nxt.append(m)
            visited += len(nxt)
            frontier = nxt
        return dist, visited

    def path(self, src, dst, avoid=()):
        """Shortest path as a list of node indices src..dst (None when unreachable). `avoid` nodes are not entered."""
        if self.blocked[src] or self.blocked[dst]:
            return None
        avoid = set(avoid)
        if dst in avoid:
            return None
        prev, frontier = {src: None}, [src]
        while frontier and dst not in prev:
            nxt = []
            for n in frontier:
                for m in self.adjacency[n]:
                    if m not in prev and m not in avoid:
                        prev[m] = n
                        nxt.append(m)
            frontier = nxt
        if dst not in prev:
            return None
        out, n = [], dst
        while n is not None:
            out.append(n)
            n = prev[n]
        return out[::-1]


@functools.lru_cache(maxsize=8)
def graph_for(blocked):
    return MazeGraph(blocked)


def to_index(tile):
    return tile[1] * COLS + tile[0]


def to_tile(index):
    return index % COLS, index // COLS

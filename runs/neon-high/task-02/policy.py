import heapq
from typing import Dict, List, Optional, Set, Tuple

DIRS: Tuple[Tuple[str, int, int], ...] = (
    ("N", 0, -1),
    ("E", 1, 0),
    ("S", 0, 1),
    ("W", -1, 0),
)
DIR_VEC: Dict[str, Tuple[int, int]] = {d: (dx, dy) for d, dx, dy in DIRS}


class Policy:
    def __init__(self) -> None:
        self.width: int = 0
        self.height: int = 0
        self.max_steps: int = 100
        self.exit_pos: Optional[Tuple[int, int]] = None
        self.confirmed_walls: Set[Tuple[int, int]] = set()
        self.assumed_border_walls: Set[Tuple[int, int]] = set()
        self.confirmed_open: Set[Tuple[int, int]] = set()
        self.hazards: Set[Tuple[int, int]] = set()
        self.prev_pos: Optional[Tuple[int, int]] = None
        self.prev_move: Optional[str] = None
        self.visited: Set[Tuple[int, int]] = set()

    def reset(self, task_meta: dict) -> None:
        grid_size = task_meta.get("grid_size", [0, 0])
        self.width = int(grid_size[0])
        self.height = int(grid_size[1])
        self.max_steps = int(task_meta.get("max_steps", 100))
        self.exit_pos = None
        self.confirmed_walls = set()
        self.assumed_border_walls = set()
        self.confirmed_open = set()
        self.hazards = set()
        self.prev_pos = None
        self.prev_move = None
        self.visited = set()
        self._init_border_walls()

    def _init_border_walls(self) -> None:
        if self.width <= 0 or self.height <= 0:
            return
        for x in range(self.width):
            self.assumed_border_walls.add((x, 0))
            self.assumed_border_walls.add((x, self.height - 1))
        for y in range(self.height):
            self.assumed_border_walls.add((0, y))
            self.assumed_border_walls.add((self.width - 1, y))

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def _is_outer_coord(self, x: int, y: int) -> bool:
        return x == 0 or x == self.width - 1 or y == 0 or y == self.height - 1

    def _update_state(self, obs: dict) -> Tuple[Tuple[int, int], Set[Tuple[int, int]]]:
        if self.width == 0 or self.height == 0:
            grid_size = obs.get("grid_size", [0, 0])
            self.width = int(grid_size[0])
            self.height = int(grid_size[1])
            self._init_border_walls()

        if "max_steps" in obs and obs["max_steps"] is not None:
            self.max_steps = int(obs["max_steps"])

        pos_raw = obs["pos"]
        pos = (int(pos_raw[0]), int(pos_raw[1]))
        self.visited.add(pos)
        self.confirmed_open.add(pos)
        self.assumed_border_walls.discard(pos)
        self.confirmed_walls.discard(pos)

        if obs.get("exit_pos") is not None:
            ep = obs["exit_pos"]
            self.exit_pos = (int(ep[0]), int(ep[1]))
            self.confirmed_open.add(self.exit_pos)
            self.assumed_border_walls.discard(self.exit_pos)
            self.confirmed_walls.discard(self.exit_pos)

        grid_obs = obs.get("grid_obs") or {}
        if grid_obs.get("exit") is not None:
            ep = grid_obs["exit"]
            self.exit_pos = (int(ep[0]), int(ep[1]))
            self.confirmed_open.add(self.exit_pos)
            self.assumed_border_walls.discard(self.exit_pos)
            self.confirmed_walls.discard(self.exit_pos)

        if obs.get("bumped") and self.prev_pos is not None and self.prev_move in DIR_VEC:
            dx, dy = DIR_VEC[self.prev_move]
            bx, by = self.prev_pos[0] + dx, self.prev_pos[1] + dy
            if self._in_bounds(bx, by) and (bx, by) != self.exit_pos:
                self.confirmed_walls.add((bx, by))
                self.confirmed_open.discard((bx, by))

        obs_walls: Set[Tuple[int, int]] = set()
        for w in grid_obs.get("walls") or []:
            wt = (int(w[0]), int(w[1]))
            if wt != pos and wt != self.exit_pos:
                obs_walls.add(wt)
        self.confirmed_walls.update(obs_walls)
        self.confirmed_open.difference_update(obs_walls)

        # Adjacent distance-1 tiles and clear cardinal-ray tiles up to radius
        # before the first reported wall are confirmed open.
        radius = int(grid_obs.get("radius", 6))
        for _, dx, dy in DIRS:
            for step in range(1, radius + 1):
                nx, ny = pos[0] + dx * step, pos[1] + dy * step
                if not self._in_bounds(nx, ny):
                    break
                if (nx, ny) in obs_walls or (nx, ny) in self.confirmed_walls:
                    break
                self.confirmed_open.add((nx, ny))
                self.assumed_border_walls.discard((nx, ny))

        for h in grid_obs.get("hazards") or []:
            ht = (int(h[0]), int(h[1]))
            if ht != self.exit_pos:
                self.hazards.add(ht)

        visible_entities: Set[Tuple[int, int]] = set()
        for e in grid_obs.get("entities") or []:
            visible_entities.add((int(e[0]), int(e[1])))

        return pos, visible_entities

    def _ray_wall_dist(
        self,
        pos: Tuple[int, int],
        dx: int,
        dy: int,
        all_walls: Set[Tuple[int, int]],
    ) -> int:
        x, y = pos
        dist = 0
        while True:
            x += dx
            y += dy
            dist += 1
            if not self._in_bounds(x, y) or (x, y) in all_walls:
                return dist

    def _best_face_and_cost(
        self,
        p1: Tuple[int, int],
        p2: Tuple[int, int],
        all_walls: Set[Tuple[int, int]],
        visible_entities: Set[Tuple[int, int]],
        is_exit: bool,
    ) -> Tuple[float, str]:
        best_cost = 1e18
        best_face = "N"

        entity_penalty = 0.0
        if not is_exit:
            if p2 in visible_entities:
                entity_penalty = 1000.0
            else:
                for ex, ey in visible_entities:
                    if abs(p2[0] - ex) + abs(p2[1] - ey) <= 1:
                        entity_penalty = 50.0
                        break

        for d, dx, dy in DIRS:
            t1 = (p1[0] + dx, p1[1] + dy)
            t2 = (p2[0] + dx, p2[1] + dy)
            w1 = t1 in all_walls or not self._in_bounds(t1[0], t1[1])
            w2 = t2 in all_walls or not self._in_bounds(t2[0], t2[1])
            outer1 = w1 and (
                not self._in_bounds(t1[0], t1[1]) or self._is_outer_coord(t1[0], t1[1])
            )
            outer2 = w2 and (
                not self._in_bounds(t2[0], t2[1]) or self._is_outer_coord(t2[0], t2[1])
            )
            t2_is_open = (
                not w2
                and (t2 == p1 or t2 == self.exit_pos or t2 in self.confirmed_open)
            )
            t2_is_unknown = not w2 and not t2_is_open

            if is_exit:
                if w2 and w1:
                    c = 1.0 if (outer1 and outer2) else 1.01
                elif w2:
                    c = 1.02 if outer2 else 1.03
                elif w1:
                    c = 1.04
                else:
                    c = 1.05
            else:
                if w2 and w1:
                    if outer2 and outer1:
                        c = 1.0
                    elif outer2:
                        c = 1.05
                    else:
                        c = 1.12
                elif w2:
                    c = 1.6 if outer2 else 1.7
                elif t2_is_unknown and w1:
                    c = 3.0
                elif t2_is_unknown:
                    c = 150.0 + 0.1 * self._ray_wall_dist(p2, dx, dy, all_walls)
                elif w1:
                    c = 200.0 + 0.1 * self._ray_wall_dist(p2, dx, dy, all_walls)
                else:
                    c = 210.0 + 0.1 * self._ray_wall_dist(p2, dx, dy, all_walls)

            c += entity_penalty
            if c < best_cost:
                best_cost = c
                best_face = d

        return best_cost, best_face

    def _plan_dijkstra(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        all_walls: Set[Tuple[int, int]],
        visible_entities: Set[Tuple[int, int]],
    ) -> Optional[List[Tuple[str, str]]]:
        pq: List[Tuple[float, int, Tuple[int, int]]] = [(0.0, 0, start)]
        best: Dict[Tuple[int, int], Tuple[float, int]] = {start: (0.0, 0)}
        parent: Dict[Tuple[int, int], Tuple[Tuple[int, int], str, str]] = {}

        while pq:
            cost, steps, u = heapq.heappop(pq)
            prev_best = best.get(u)
            if prev_best is not None and (cost, steps) > prev_best:
                continue
            if u == goal:
                actions: List[Tuple[str, str]] = []
                cur = goal
                while cur != start:
                    p_node, mv, fc = parent[cur]
                    actions.append((mv, fc))
                    cur = p_node
                actions.reverse()
                return actions

            ux, uy = u
            for mv, dx, dy in DIRS:
                nx, ny = ux + dx, uy + dy
                if not self._in_bounds(nx, ny):
                    continue
                v = (nx, ny)
                if v in all_walls or v in self.hazards:
                    continue
                is_exit = v == goal
                edge_cost, fc = self._best_face_and_cost(
                    u, v, all_walls, visible_entities, is_exit
                )
                ncost = cost + edge_cost
                nsteps = steps + 1
                old = best.get(v)
                if old is None or (ncost, nsteps) < old:
                    best[v] = (ncost, nsteps)
                    parent[v] = (u, mv, fc)
                    heapq.heappush(pq, (ncost, nsteps, v))

        return None

    def _plan_constrained(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        max_len: int,
        all_walls: Set[Tuple[int, int]],
        visible_entities: Set[Tuple[int, int]],
    ) -> Optional[List[Tuple[str, str]]]:
        if max_len <= 0:
            return None

        # State: (cost, steps, pos)
        pq: List[Tuple[float, int, Tuple[int, int]]] = [(0.0, 0, start)]
        # Map pos -> list of non-dominated (steps, cost) pairs? Simpler: best[(pos, steps)] = cost
        best: Dict[Tuple[Tuple[int, int], int], float] = {(start, 0): 0.0}
        min_cost_at: Dict[Tuple[int, int], Tuple[int, float]] = {}
        parent: Dict[Tuple[Tuple[int, int], int], Tuple[Tuple[int, int], int, str, str]] = {}

        while pq:
            cost, steps, u = heapq.heappop(pq)
            if cost > best.get((u, steps), 1e18):
                continue
            if u == goal:
                actions: List[Tuple[str, str]] = []
                cur_u, cur_s = goal, steps
                while cur_s > 0:
                    pu, ps, mv, fc = parent[(cur_u, cur_s)]
                    actions.append((mv, fc))
                    cur_u, cur_s = pu, ps
                actions.reverse()
                return actions

            # Heuristic lower bound on remaining steps to goal
            if steps >= max_len:
                continue

            ux, uy = u
            nsteps = steps + 1
            for mv, dx, dy in DIRS:
                nx, ny = ux + dx, uy + dy
                if not self._in_bounds(nx, ny):
                    continue
                v = (nx, ny)
                if v in all_walls or v in self.hazards:
                    continue
                if nsteps + abs(nx - goal[0]) + abs(ny - goal[1]) > max_len:
                    continue
                is_exit = v == goal
                edge_cost, fc = self._best_face_and_cost(
                    u, v, all_walls, visible_entities, is_exit
                )
                ncost = cost + edge_cost
                # Prune if we already reached v with <= nsteps and <= ncost
                mc = min_cost_at.get(v)
                if mc is not None and mc[0] <= nsteps and mc[1] <= ncost:
                    continue
                if ncost < best.get((v, nsteps), 1e18):
                    best[(v, nsteps)] = ncost
                    if mc is None or ncost < mc[1]:
                        min_cost_at[v] = (nsteps, ncost)
                    parent[(v, nsteps)] = (u, steps, mv, fc)
                    heapq.heappush(pq, (ncost, nsteps, v))

        return None

    def _plan_explore(
        self,
        start: Tuple[int, int],
        all_walls: Set[Tuple[int, int]],
        visible_entities: Set[Tuple[int, int]],
    ) -> Optional[Tuple[str, str]]:
        pq: List[Tuple[float, int, Tuple[int, int]]] = [(0.0, 0, start)]
        best: Dict[Tuple[int, int], Tuple[float, int]] = {start: (0.0, 0)}
        parent: Dict[Tuple[int, int], Tuple[Tuple[int, int], str, str]] = {}

        while pq:
            cost, steps, u = heapq.heappop(pq)
            prev_best = best.get(u)
            if prev_best is not None and (cost, steps) > prev_best:
                continue
            if u != start and u not in self.visited:
                cur = u
                first_action: Optional[Tuple[str, str]] = None
                while cur != start:
                    p_node, mv, fc = parent[cur]
                    first_action = (mv, fc)
                    cur = p_node
                return first_action

            ux, uy = u
            for mv, dx, dy in DIRS:
                nx, ny = ux + dx, uy + dy
                if not self._in_bounds(nx, ny):
                    continue
                v = (nx, ny)
                if v in all_walls or v in self.hazards:
                    continue
                edge_cost, fc = self._best_face_and_cost(
                    u, v, all_walls, visible_entities, False
                )
                ncost = cost + edge_cost
                nsteps = steps + 1
                old = best.get(v)
                if old is None or (ncost, nsteps) < old:
                    best[v] = (ncost, nsteps)
                    parent[v] = (u, mv, fc)
                    heapq.heappush(pq, (ncost, nsteps, v))

        return None

    def _safe_wait_face(
        self,
        pos: Tuple[int, int],
        all_walls: Set[Tuple[int, int]],
        fallback_face: str,
    ) -> str:
        best_score = 1e18
        best_face = fallback_face
        for d, dx, dy in DIRS:
            t = (pos[0] + dx, pos[1] + dy)
            if t in all_walls:
                score = 0.0 if self._is_outer_coord(t[0], t[1]) else 1.0
            else:
                score = 100.0 + self._ray_wall_dist(pos, dx, dy, all_walls)
            if score < best_score:
                best_score = score
                best_face = d
        return best_face

    def act(self, obs: dict) -> dict:
        pos, visible_entities = self._update_state(obs)
        tick = int(obs.get("tick", 0))
        remaining = max(1, self.max_steps - tick)
        cur_face = str(obs.get("face", "N"))

        all_walls = self.confirmed_walls | self.assumed_border_walls

        move = "WAIT"
        face = self._safe_wait_face(pos, all_walls, cur_face)

        if self.exit_pos is not None and pos != self.exit_pos:
            plan = self._plan_dijkstra(pos, self.exit_pos, all_walls, visible_entities)
            if plan is None:
                # Retry without assumed border walls in case an opening exists on the border.
                plan = self._plan_dijkstra(
                    pos, self.exit_pos, self.confirmed_walls, visible_entities
                )
            if plan is not None and len(plan) > remaining:
                cplan = self._plan_constrained(
                    pos, self.exit_pos, remaining, all_walls, visible_entities
                )
                if cplan is None:
                    cplan = self._plan_constrained(
                        pos,
                        self.exit_pos,
                        remaining,
                        self.confirmed_walls,
                        visible_entities,
                    )
                if cplan is not None:
                    plan = cplan

            if plan:
                move, face = plan[0]
        elif self.exit_pos is None:
            step_choice = self._plan_explore(pos, all_walls, visible_entities)
            if step_choice is not None:
                move, face = step_choice

        self.prev_pos = pos
        self.prev_move = move
        return {"move": move, "face": face}

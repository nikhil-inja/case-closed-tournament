import time
from collections import deque, OrderedDict
from typing import Tuple, List, Dict, Optional

import numpy as np

from case_closed_game import Direction

Pos = Tuple[int, int]

WIDTH = 20
HEIGHT = 18


class TronEngine:
    def __init__(self):
        self.directions = [Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT]
        # small TT to avoid memory blowups
        self.tt: "OrderedDict[int, Tuple[float, int]]" = OrderedDict()
        self.max_tt = 50000
        self.use_tt = True

        # killer moves per turn
        self.killer_moves: Dict[int, List[Direction]] = {}

        # longer, safer opening book (25 moves)
        self.opening_book = self._build_opening_book()

    # ------------------------------------------------
    # OPENING BOOK
    # ------------------------------------------------
    def _build_opening_book(self) -> Dict[Tuple[Pos, Pos], List[Direction]]:
        book: Dict[Tuple[Pos, Pos], List[Direction]] = {}

        # P1 (1,2) vs P2 (17,15)
        seq_p1 = [
            Direction.RIGHT, Direction.RIGHT, Direction.DOWN,
            Direction.RIGHT, Direction.RIGHT, Direction.DOWN,
            Direction.RIGHT, Direction.DOWN, Direction.RIGHT,
            Direction.DOWN, Direction.RIGHT, Direction.RIGHT,
            Direction.DOWN, Direction.RIGHT, Direction.DOWN,
            Direction.RIGHT, Direction.RIGHT, Direction.DOWN,
            Direction.RIGHT, Direction.DOWN, Direction.RIGHT,
            Direction.DOWN, Direction.LEFT, Direction.DOWN,
            Direction.LEFT,
        ]
        # variants of P2 spawn
        book[((1, 2), (17, 15))] = seq_p1
        book[((1, 2), (18, 15))] = seq_p1
        book[((1, 2), (16, 15))] = seq_p1

        # P2 mirror
        seq_p2 = [
            Direction.LEFT, Direction.LEFT, Direction.UP,
            Direction.LEFT, Direction.LEFT, Direction.UP,
            Direction.LEFT, Direction.UP, Direction.LEFT,
            Direction.UP, Direction.LEFT, Direction.LEFT,
            Direction.UP, Direction.LEFT, Direction.UP,
            Direction.LEFT, Direction.LEFT, Direction.UP,
            Direction.LEFT, Direction.UP, Direction.LEFT,
            Direction.UP, Direction.RIGHT, Direction.UP,
            Direction.RIGHT,
        ]
        book[((17, 15), (1, 2))] = seq_p2
        book[((18, 15), (1, 2))] = seq_p2
        book[((16, 15), (1, 2))] = seq_p2

        return book

    # ------------------------------------------------
    # PUBLIC ENTRY
    # ------------------------------------------------
    def decide_move(
        self,
        board: np.ndarray,
        my_pos: Pos,
        opp_pos: Pos,
        my_trail: List[Pos],
        opp_trail: List[Pos],
        current_direction: Direction,
        my_boosts: int,
        opp_boosts: int,
        turn_count: int,
        my_length: int,
        opp_length: int,
        time_limit: float = 3.2,
    ) -> Tuple[Direction, bool]:
        start = time.time()

        # adaptive time usage (we already used 80% in agent, so this is % of that)
        if turn_count < 30:
            time_util = 0.75
        elif turn_count < 100:
            time_util = 0.78
        else:
            time_util = 0.80

        deadline = start + time_limit * time_util

        H, W = board.shape

        # 1) opening book (only if we know both spawns)
        if turn_count <= 25 and my_trail and opp_trail:
            key = (tuple(my_trail[0]), tuple(opp_trail[0]))
            seq = self.opening_book.get(key)
            if seq and (turn_count - 1) < len(seq):
                mv = seq[turn_count - 1]
                # NEW: don't try to 180° in the opening, the judge will reject it
                if not self._is_opposite(current_direction, mv):
                    use_boost_opening = (turn_count in (8, 18)) and my_boosts > 0
                    return mv, use_boost_opening
                # else: fall through to normal search

        # 2) legal moves
        moves = self._get_valid_moves(board, my_pos, current_direction)
        if not moves:
            return current_direction, False
        if len(moves) == 1:
            # if only one way out, maybe boost to escape
            use_boost = self._should_boost_aggressive(
                board, my_pos, opp_pos, my_boosts, opp_boosts, turn_count
            )
            return moves[0], use_boost

        # 3) SURVIVAL MODE (fixed)
        if turn_count > 20 and len(moves) > 1:
            max_reachable_space = 0
            for mv in moves:
                nx, ny = self._apply_direction(my_pos, mv, H, W)
                if board[ny, nx] == 0:
                    space = self._flood_fill(board, (nx, ny), limit=40)
                    max_reachable_space = max(max_reachable_space, space)

            if max_reachable_space < 20:
                best_survival_move = None
                best_survival_space = -1
                for mv in moves:
                    nx, ny = self._apply_direction(my_pos, mv, H, W)
                    test_board = self._apply_sim_move(board, my_pos, (nx, ny))
                    space_after = self._flood_fill(test_board, (nx, ny), limit=60)
                    if space_after > best_survival_space:
                        best_survival_space = space_after
                        best_survival_move = mv
                if best_survival_move:
                    use_boost = my_boosts > 0 and max_reachable_space < 12
                    return best_survival_move, use_boost

        # 4) separated?
        separated = not self._same_region(board, my_pos, opp_pos, H, W)

        if separated:
            max_depth_cap = 13
        else:
            max_depth_cap = 11

        best_move = moves[0]
        best_score = -1e9

        ordered_moves = self._order_moves_killer(board, my_pos, opp_pos, moves, turn_count)

        for depth in range(3, max_depth_cap + 1):
            now = time.time()
            if now > deadline:
                break
            # don't start a new depth if we're too close to deadline
            if (deadline - now) < (time_limit * 0.15):
                break

            depth_best_move = None
            depth_best_score = -1e9

            for mv in ordered_moves:
                if time.time() > deadline:
                    break

                nx, ny = self._apply_direction(my_pos, mv, H, W)
                child_board = self._apply_sim_move(board, my_pos, (nx, ny))

                if separated:
                    val = self._single_player_solve(child_board, (nx, ny), depth - 1, deadline)
                else:
                    val = self._alpha_beta(
                        child_board,
                        (nx, ny),
                        opp_pos,
                        depth - 1,
                        -1e9,
                        1e9,
                        False,
                        deadline,
                        turn_count,
                    )

                if val > depth_best_score:
                    depth_best_score = val
                    depth_best_move = mv

            if depth_best_move is not None:
                best_move = depth_best_move
                best_score = depth_best_score

            # update killer for this turn
            km = self.killer_moves.setdefault(turn_count, [])
            if best_move in km:
                km.remove(best_move)
            km.insert(0, best_move)
            if len(km) > 2:
                km.pop()

            # found a clearly winning line
            if best_score > 5000:
                break

        use_boost = self._should_boost_aggressive(
            board, my_pos, opp_pos, my_boosts, opp_boosts, turn_count
        )

        return best_move, use_boost

    # ------------------------------------------------
    # SIMULATION (fixed: only mark TO tile)
    # ------------------------------------------------
    def _apply_sim_move(self, board: np.ndarray, from_pos: Pos, to_pos: Pos) -> np.ndarray:
        cb = board.copy()
        cb[to_pos[1], to_pos[0]] = 1
        return cb

    # ------------------------------------------------
    # ALPHA-BETA
    # ------------------------------------------------
    def _alpha_beta(
        self,
        board: np.ndarray,
        my_pos: Pos,
        opp_pos: Pos,
        depth: int,
        alpha: float,
        beta: float,
        maximizing: bool,
        deadline: float,
        turn_count: int,
    ) -> float:
        if time.time() > deadline:
            return 0.0

        H, W = board.shape

        my_moves = self._get_valid_moves_raw(board, my_pos, H, W)
        opp_moves = self._get_valid_moves_raw(board, opp_pos, H, W)

        if not my_moves and not opp_moves:
            return 0.0
        if not my_moves:
            return -100000.0
        if not opp_moves:
            return 100000.0

        tt_key = None
        if self.use_tt:
            tt_key = self._tt_key(board, my_pos, opp_pos, depth, maximizing)
            if tt_key in self.tt:
                cached_score, cached_depth = self.tt[tt_key]
                if cached_depth >= depth:
                    self.tt.move_to_end(tt_key)
                    return cached_score

        if depth == 0:
            val = self._evaluate_position(board, my_pos, opp_pos, turn_count)
            if self.use_tt and tt_key is not None:
                self._tt_store(tt_key, val, depth)
            return val

        if maximizing:
            value = -1e9
            ordered = self._order_moves_killer(board, my_pos, opp_pos, my_moves, turn_count)
            for mv in ordered:
                if time.time() > deadline:
                    break
                nx, ny = self._apply_direction(my_pos, mv, H, W)
                cb = self._apply_sim_move(board, my_pos, (nx, ny))
                val = self._alpha_beta(
                    cb, (nx, ny), opp_pos, depth - 1, alpha, beta, False, deadline, turn_count
                )
                value = max(value, val)
                alpha = max(alpha, val)
                if beta <= alpha:
                    break
        else:
            value = 1e9
            ordered = self._order_moves_killer(board, opp_pos, my_pos, opp_moves, turn_count)
            for mv in ordered:
                if time.time() > deadline:
                    break
                nx, ny = self._apply_direction(opp_pos, mv, H, W)
                cb = self._apply_sim_move(board, opp_pos, (nx, ny))
                val = self._alpha_beta(
                    cb, my_pos, (nx, ny), depth - 1, alpha, beta, True, deadline, turn_count
                )
                value = min(value, val)
                beta = min(beta, val)
                if beta <= alpha:
                    break

        if self.use_tt and tt_key is not None:
            self._tt_store(tt_key, value, depth)

        return value

    # ------------------------------------------------
    # SINGLE PLAYER (when separated)
    # ------------------------------------------------
    def _single_player_solve(
        self,
        board: np.ndarray,
        pos: Pos,
        depth: int,
        deadline: float,
    ) -> float:
        if time.time() > deadline or depth == 0:
            return float(self._flood_fill(board, pos, full=True))

        H, W = board.shape
        moves = self._get_valid_moves_raw(board, pos, H, W)
        if not moves:
            return float(self._flood_fill(board, pos, full=True))

        best = -1e9
        for mv in moves:
            if time.time() > deadline:
                break
            nx, ny = self._apply_direction(pos, mv, H, W)
            cb = self._apply_sim_move(board, pos, (nx, ny))
            val = self._single_player_solve(cb, (nx, ny), depth - 1, deadline)
            best = max(best, val)
        return best

    # ------------------------------------------------
    # EVALUATION (aggressive, phase-based)
    # ------------------------------------------------
    def _evaluate_position(
        self,
        board: np.ndarray,
        my_pos: Pos,
        opp_pos: Pos,
        turn_count: int,
    ) -> float:
        H, W = board.shape
        separated = not self._same_region(board, my_pos, opp_pos, H, W)
        if separated:
            my_ch = self._flood_fill(board, my_pos, full=True)
            opp_ch = self._flood_fill(board, opp_pos, full=True)
            diff = my_ch - opp_ch
            if diff > 0:
                return 50000.0 + diff * 1000.0
            elif diff < 0:
                return -50000.0 + diff * 1000.0
            else:
                return 0.0

        # phase tuning
        if turn_count < 25:
            vor_w, mob_w, space_w = 35.0, 5.0, 15.0
        elif turn_count < 80:
            vor_w, mob_w, space_w = 30.0, 15.0, 8.0
        elif turn_count < 150:
            vor_w, mob_w, space_w = 20.0, 25.0, 10.0
        else:
            vor_w, mob_w, space_w = 15.0, 30.0, 20.0

        score = 0.0

        vor = self._voronoi_advantage(board, my_pos, opp_pos)
        score += vor * vor_w

        my_mob = len(self._get_valid_moves_raw(board, my_pos, H, W))
        opp_mob = len(self._get_valid_moves_raw(board, opp_pos, H, W))

        if my_mob <= 1:
            score -= 5000.0
        if opp_mob <= 1:
            score += 5000.0

        score += (my_mob - opp_mob) * mob_w

        if turn_count > 120:
            my_space = self._flood_fill(board, my_pos, full=True)
            opp_space = self._flood_fill(board, opp_pos, full=True)
        else:
            my_space = self._flood_fill(board, my_pos, limit=70)
            opp_space = self._flood_fill(board, opp_pos, limit=70)
        score += (my_space - opp_space) * space_w

        score += self._articulation_pressure(board, my_pos, opp_pos)

        # early center control
        if turn_count < 30:
            cx, cy = W // 2, H // 2
            score += (
                self._torus_dist(opp_pos, (cx, cy), W, H)
                - self._torus_dist(my_pos, (cx, cy), W, H)
            ) * 5.0

            # edge penalty
            edge_penalty = 0.0
            if my_pos[0] < 3 or my_pos[0] > 16:
                edge_penalty += 50.0
            if my_pos[1] < 3 or my_pos[1] > 14:
                edge_penalty += 50.0
            score -= edge_penalty

        return score

    # ------------------------------------------------
    # BOOST
    # ------------------------------------------------
    def _should_boost_aggressive(
        self,
        board: np.ndarray,
        my_pos: Pos,
        opp_pos: Pos,
        my_boosts: int,
        opp_boosts: int,
        turn_count: int,
    ) -> bool:
        if my_boosts <= 0:
            return False

        H, W = board.shape
        my_mob = len(self._get_valid_moves_raw(board, my_pos, H, W))

        # escape
        if my_mob <= 2 and turn_count > 5:
            opp_mob = len(self._get_valid_moves_raw(board, opp_pos, H, W))
            if opp_mob >= 2:
                return True

        # ONE early land grab
        if turn_count == 8 and my_boosts >= 3:
            return True

        # optional second early boost if ahead
        if turn_count == 18 and my_boosts >= 2:
            my_space = self._flood_fill(board, my_pos, limit=90)
            opp_space = self._flood_fill(board, opp_pos, limit=90)
            if my_space > opp_space * 1.05:
                return True

        # mid-game territory fights
        my_space = self._flood_fill(board, my_pos, limit=90)
        opp_space = self._flood_fill(board, opp_pos, limit=90)

        if 25 < turn_count <= 50 and my_boosts >= 2:
            if my_space > opp_space * 1.15:
                return True

        if 50 < turn_count < 100:
            dist = self._torus_dist(my_pos, opp_pos, W, H)
            if dist < 6 and my_boosts >= 2:
                return True
            if my_space > 1.3 * opp_space and my_boosts > 0:
                return True
            if opp_space > 1.4 * my_space and my_boosts > 1:
                return True

        if my_boosts > opp_boosts + 1 and turn_count > 80:
            return True

        if turn_count > 130 and my_boosts > 0:
            if my_space < opp_space * 1.1:
                return True

        if turn_count > 160 and my_boosts > 0:
            return True

        return False

    # ------------------------------------------------
    # MOVE ORDERING
    # ------------------------------------------------
    def _order_moves_killer(
        self,
        board: np.ndarray,
        my_pos: Pos,
        opp_pos: Pos,
        moves: List[Direction],
        turn_count: Optional[int],
    ) -> List[Direction]:
        H, W = board.shape
        killers = self.killer_moves.get(turn_count, []) if turn_count is not None else []
        scored = []
        for mv in moves:
            nx, ny = self._apply_direction(my_pos, mv, H, W)
            cb = self._apply_sim_move(board, my_pos, (nx, ny))
            mob = len(self._get_valid_moves_raw(cb, (nx, ny), H, W))
            dist = self._torus_dist((nx, ny), opp_pos, W, H)
            score = mob * 10 + dist * 0.5
            if mv in killers:
                score += 1000.0
            scored.append((score, mv))
        scored.sort(reverse=True)
        return [m for _, m in scored]

    # ------------------------------------------------
    # MOVE UTIL
    # ------------------------------------------------
    def _get_valid_moves(self, board: np.ndarray, pos: Pos, current_dir: Direction) -> List[Direction]:
        H, W = board.shape
        opposite = {
            Direction.UP: Direction.DOWN,
            Direction.DOWN: Direction.UP,
            Direction.LEFT: Direction.RIGHT,
            Direction.RIGHT: Direction.LEFT,
        }
        res = []
        for d in self.directions:
            if d == opposite.get(current_dir):
                continue
            nx, ny = self._apply_direction(pos, d, H, W)
            if board[ny, nx] == 0:
                res.append(d)
        return res

    def _get_valid_moves_raw(self, board: np.ndarray, pos: Pos, H: int, W: int) -> List[Direction]:
        res = []
        for d in self.directions:
            nx, ny = self._apply_direction(pos, d, H, W)
            if board[ny, nx] == 0:
                res.append(d)
        return res

    def _apply_direction(self, pos: Pos, direction: Direction, H: int, W: int) -> Pos:
        dx, dy = direction.value
        return ((pos[0] + dx) % W, (pos[1] + dy) % H)

    def _is_opposite(self, d1: Direction, d2: Direction) -> bool:
        opposite = {
            Direction.UP: Direction.DOWN,
            Direction.DOWN: Direction.UP,
            Direction.LEFT: Direction.RIGHT,
            Direction.RIGHT: Direction.LEFT,
        }
        return opposite.get(d1) == d2

    # ------------------------------------------------
    # FLOOD / CONNECTIVITY
    # ------------------------------------------------
    def _flood_fill(self, board: np.ndarray, start: Pos, limit: Optional[int] = None, full: bool = False) -> int:
        H, W = board.shape
        if board[start[1], start[0]] != 0:
            return 0
        q = deque([start])
        seen = {start}
        count = 0
        while q:
            x, y = q.popleft()
            count += 1
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                nx, ny = (x + dx) % W, (y + dy) % H
                if (nx, ny) not in seen and board[ny, nx] == 0:
                    seen.add((nx, ny))
                    q.append((nx, ny))
            if not full and limit is not None and count >= limit:
                break
        return count

    def _same_region(self, board: np.ndarray, a: Pos, b: Pos, H: int, W: int) -> bool:
        if board[a[1], a[0]] != 0:
            return False
        q = deque([a])
        seen = {a}
        while q:
            x, y = q.popleft()
            if (x, y) == b:
                return True
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                nx, ny = (x + dx) % W, (y + dy) % H
                if (nx, ny) not in seen and board[ny, nx] == 0:
                    seen.add((nx, ny))
                    q.append((nx, ny))
            if len(seen) > 120:
                break
        return b in seen

    # ------------------------------------------------
    # VORONOI / FRONTIER
    # ------------------------------------------------
    def _voronoi_advantage(self, board: np.ndarray, my_pos: Pos, opp_pos: Pos) -> int:
        H, W = board.shape
        my_dist = {my_pos: 0}
        opp_dist = {opp_pos: 0}
        mq = deque([my_pos])
        oq = deque([opp_pos])
        MAX_D = 20
        while mq:
            x, y = mq.popleft()
            d = my_dist[(x, y)]
            if d >= MAX_D:
                continue
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                nx, ny = (x + dx) % W, (y + dy) % H
                if board[ny, nx] == 0 and (nx, ny) not in my_dist:
                    my_dist[(nx, ny)] = d + 1
                    mq.append((nx, ny))
        while oq:
            x, y = oq.popleft()
            d = opp_dist[(x, y)]
            if d >= MAX_D:
                continue
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                nx, ny = (x + dx) % W, (y + dy) % H
                if board[ny, nx] == 0 and (nx, ny) not in opp_dist:
                    opp_dist[(nx, ny)] = d + 1
                    oq.append((nx, ny))

        my_t = 0
        opp_t = 0
        for cell, d in my_dist.items():
            od = opp_dist.get(cell)
            if od is None or d < od:
                my_t += 1
            elif od < d:
                opp_t += 1
        return my_t - opp_t

    def _articulation_pressure(self, board: np.ndarray, my_pos: Pos, opp_pos: Pos) -> float:
        H, W = board.shape
        if not self._same_region(board, my_pos, opp_pos, H, W):
            return 0.0
        my_front = self._frontier(board, my_pos, steps=3)
        opp_front = self._frontier(board, opp_pos, steps=3)
        boundary = my_front & opp_front
        if not boundary:
            return 0.0
        best = 0.0
        for bx, by in list(boundary)[:6]:
            my_d = self._torus_dist(my_pos, (bx, by), W, H)
            opp_d = self._torus_dist(opp_pos, (bx, by), W, H)
            best = max(best, (opp_d - my_d) * 8.0)
        return best

    def _frontier(self, board: np.ndarray, start: Pos, steps: int = 3) -> set:
        H, W = board.shape
        cur = {start}
        visited = {start}
        for _ in range(steps):
            nxt = set()
            for x, y in cur:
                for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    nx, ny = (x + dx) % W, (y + dy) % H
                    if board[ny, nx] == 0 and (nx, ny) not in visited:
                        visited.add((nx, ny))
                        nxt.add((nx, ny))
            cur = nxt
            if not cur:
                break
        return visited

    # ------------------------------------------------
    # TT
    # ------------------------------------------------
    def _tt_key(self, board: np.ndarray, my_pos: Pos, opp_pos: Pos, depth: int, maximizing: bool) -> int:
        # simple hash; collisions are acceptable for this scale
        return hash((board.tobytes(), my_pos, opp_pos, depth, maximizing))

    def _tt_store(self, key: int, score: float, depth: int) -> None:
        self.tt[key] = (score, depth)
        self.tt.move_to_end(key)
        if len(self.tt) > self.max_tt:
            self.tt.popitem(last=False)

    # ------------------------------------------------
    # MISC
    # ------------------------------------------------
    def _torus_dist(self, a: Pos, b: Pos, W: int, H: int) -> int:
        dx = min(abs(a[0] - b[0]), W - abs(a[0] - b[0]))
        dy = min(abs(a[1] - b[1]), H - abs(a[1] - b[1]))
        return dx + dy
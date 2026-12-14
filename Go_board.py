"""
参考 KataGo 面积规则：全同禁着、禁止自杀、双 PASS 后按面积结算。
仅移除对方 pass-alive territory 内的整块棋；其余棋子按盘面保留计分。
"""
from dataclasses import dataclass
from functools import lru_cache

EMPTY, BLACK, WHITE = 0, 1, 2
PASS = None
BOARD_SIZE = 9
KOMI = 6.5
RULES_ID = 'katago-area-psk-no-suicide-pass-alive-removal-v1'
RULES = {
    'id': RULES_ID, 'scoring': 'AREA', 'ko': 'POSITIONAL',
    'multiStoneSuicideLegal': False, 'tax': 'NONE', 'button': False,
    'removePassAliveDead': True, 'endAfterTwoPasses': True,
}


@lru_cache(maxsize=16)
def _neighbors(size):
    return tuple(tuple(nr * size + nc for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
        if 0 <= nr < size and 0 <= nc < size)
            for r in range(size) for c in range(size))


def _flood_group(grid, start, neighbors):
    if grid[start] == EMPTY:
        return set(), set()
    color, stones, liberties, stack = grid[start], {start}, set(), [start]
    while stack:
        for point in neighbors[stack.pop()]:
            if grid[point] == EMPTY:
                liberties.add(point)
            elif grid[point] == color and point not in stones:
                stones.add(point)
                stack.append(point)
    return stones, liberties


@lru_cache(maxsize=256)
def _group_info(size, grid):
    """棋块/气只依赖盘面；不可变结果可在多个棋盘副本间安全复用。"""
    neighbors, records = _neighbors(size), []
    at = [None] * len(grid)
    for point, color in enumerate(grid):
        if color and at[point] is None:
            stones, liberties = _flood_group(grid, point, neighbors)
            stones, liberties = frozenset(stones), frozenset(liberties)
            group = stones, liberties
            for stone in stones:
                at[stone] = group
            records.append((color, stones, liberties))
    return tuple(at), tuple(records)


@lru_cache(maxsize=1024)
def _move_outcome(size, grid, point, player):
    """缓存无历史的提子结果；全同禁着必须由调用方每次独立检查。"""
    neighbors = _neighbors(size)
    removed, checked = set(), set()
    has_air = any(grid[neighbor] == EMPTY for neighbor in neighbors[point])
    for neighbor in neighbors[point]:
        if grid[neighbor] == 3 - player and neighbor not in checked:
            stones, liberties = _flood_group(grid, neighbor, neighbors)
            checked.update(stones)
            if len(liberties) == 1 and point in liberties:
                removed.update(stones)
    if not removed and not has_air:
        for neighbor in neighbors[point]:
            if grid[neighbor] == player:
                if len(_flood_group(grid, neighbor, neighbors)[1]) > 1:
                    has_air = True
                    break
    if not removed and not has_air:
        return None
    trial = list(grid)
    trial[point] = player
    for stone in removed:
        trial[stone] = EMPTY
    return tuple(trial), len(removed)


class UnsettledPositionError(ValueError):
    """旧接口兼容；Benson 未证明的棋块不再阻止面积计分。"""


@dataclass(frozen=True)
class Settlement:
    """unresolved 仅表示未获 Benson 证明，不代表无法按规则计分。"""
    alive: frozenset
    dead: frozenset
    unresolved: tuple
    safe_owner: tuple


class GoBoard:
    def __init__(self, size=BOARD_SIZE, komi=KOMI):
        self.size, self.komi = size, komi
        self.grid = [EMPTY] * (size * size)
        self.current_player, self.passes = BLACK, 0
        self.previous_position, self.last_move = None, PASS
        self.move_count = 0
        self.captures = {BLACK: 0, WHITE: 0}
        self.position_history = frozenset({tuple(self.grid)})
        self.neighbors = _neighbors(size)

    def clone(self):
        other = GoBoard.__new__(GoBoard)
        other.__dict__ = self.__dict__.copy()
        other.grid, other.captures = self.grid.copy(), self.captures.copy()
        return other

    def _point(self, move):
        if not isinstance(move, tuple) or len(move) != 2:
            return -1
        r, c = move
        return r * self.size + c if (isinstance(r, int) and isinstance(c, int)
                                    and 0 <= r < self.size and 0 <= c < self.size) else -1

    def _group(self, grid, start):
        return _flood_group(grid, start, self.neighbors)

    def groups(self, grid=None):
        grid = self.grid if grid is None else grid
        yield from _group_info(self.size, tuple(grid))[1]

    def _position_after(self, point, player, check_history=True):
        if not 0 <= point < len(self.grid) or self.grid[point] != EMPTY:
            return None
        if player not in (BLACK, WHITE):
            return None
        outcome = _move_outcome(self.size, tuple(self.grid), point, player)
        if outcome is None:
            return None
        trial, removed = outcome
        if check_history and (trial in self.position_history or trial == self.previous_position):
            return None
        return list(trial), removed

    def is_valid_move(self, move, player=None):
        if self.is_game_over():
            return False
        if move is PASS:
            return True
        player = self.current_player if player is None else player
        return player in (BLACK, WHITE) and self._position_after(self._point(move), player) is not None

    def play(self, move):
        if self.is_game_over():
            raise ValueError('对局已结束；有争议请先选择续弈')
        outcome = None
        if move is not PASS:
            outcome = self._position_after(self._point(move), self.current_player)
            if outcome is None:
                raise ValueError('非法落子：占位、自杀或重复局面')
        self._apply_verified_move(move, outcome)

    def _apply_verified_move(self, move, outcome):
        """内部接口：只供已在相同盘面/历史验证的落子使用。"""
        before = tuple(self.grid)
        if move is PASS:
            self.passes += 1
        else:
            self.grid, removed = outcome
            self.captures[self.current_player] += removed
            self.passes = 0
        self.position_history = self.position_history | {before, tuple(self.grid)}
        self.previous_position, self.last_move = before, move
        self.current_player = 3 - self.current_player
        self.move_count += 1
        self.__dict__.pop('_settlement_cache', None)
        self.__dict__.pop('_legal_cache', None)
        self.__dict__.pop('_network_encoding', None)

    def resume(self):
        """界面争议续弈：从未移除死子的原盘面继续，保留轮次及全同禁着历史。实战应避免争议面积。
        """
        if not self.is_game_over():
            raise ValueError('仅能在双方连续 PASS 后选择争议续弈')
        self.passes = 0
        self.cleanup_mode = True
        self.__dict__.pop('last_score_breakdown', None)

    def is_game_over(self):
        return self.passes >= 2

    def is_true_eye(self, point, color):
        if self.grid[point] or any(self.grid[n] != color for n in self.neighbors[point]):
            return False
        row, col = divmod(point, self.size)
        diagonals = [r * self.size + c for r, c in
                    ((row - 1, col - 1), (row - 1, col + 1),
                    (row + 1, col - 1), (row + 1, col + 1))
                    if 0 <= r < self.size and 0 <= c < self.size]
        friendly = sum(self.grid[p] == color for p in diagonals)
        return friendly >= 3 if len(diagonals) == 4 else friendly == len(diagonals)

    def _legal_data(self, include_stats=False):
        if self.is_game_over():
            return (), ()
        grid = tuple(self.grid)
        key = (grid, self.current_player, self.passes, self.position_history, self.previous_position)
        cached = self.__dict__.get('_legal_cache')
        if not include_stats and cached is not None and cached[0] == key:
            return cached[1], ()

        moves, stats = [], []
        for point, value in enumerate(grid):
            if value or self.current_player not in (BLACK, WHITE):
                continue
            outcome = _move_outcome(self.size, grid, point, self.current_player)
            if outcome is None:
                continue
            trial, captured = outcome
            if trial in self.position_history or trial == self.previous_position:
                continue
            moves.append(divmod(point, self.size))
            if include_stats:
                stones, liberties = _flood_group(trial, point, self.neighbors)
                stats.append((point, captured, len(liberties), len(stones)))
        moves.append(PASS)
        # 节点保留着法列表。战术统计只在本次编码中使用。
        self._legal_cache = key, tuple(moves)
        return self._legal_cache[1], tuple(stats)

    def legal_moves(self):
        return list(self._legal_data()[0])

    def legal_move_stats(self):
        """一次试落生成合法着法和编码所需的提子数、剩余气数与棋块大小。"""
        moves, stats = self._legal_data(include_stats=True)
        return list(moves), stats

    def _benson(self, color):
        """返回无条件活棋和安全区域"""
        groups = [stones for c, stones, _ in self.groups() if c == color]
        group_at = {point: i for i, stones in enumerate(groups) for point in stones}
        regions, seen = [], set()
        for start, value in enumerate(self.grid):
            if value == color or start in seen:
                continue
            region, border, stack = {start}, set(), [start]
            seen.add(start)
            while stack:
                for point in self.neighbors[stack.pop()]:
                    if self.grid[point] == color:
                        border.add(group_at[point])
                    elif point not in seen:
                        seen.add(point)
                        region.add(point)
                        stack.append(point)
            empties = [p for p in region if self.grid[p] == EMPTY]
            # 合法棋块至少有气；无空点的非法摆子局面不用于证明。
            vital = {g for g in border if empties and all(
                any(n in groups[g] for n in self.neighbors[p]) for p in empties)}
            regions.append((region, border, vital))
        active = set(range(len(groups)))
        while True:
            safe_regions = [(points, border, vital) for points, border, vital in regions
                            if border and border <= active]
            retained = {g for g in active if sum(g in vital for _, _, vital in safe_regions) >= 2}
            if retained == active:
                break
            active = retained
        alive = set().union(*(groups[g] for g in active)) if active else set()
        safe = set(alive)
        for points, border, _ in safe_regions:
            # KataGo 的保守 pass-alive territory 条件：最多一个点不邻接本色。
            internal = sum(not any(self.grid[n] == color for n in self.neighbors[p])
                        for p in points)
            if internal <= 1:
                safe.update(points)
            # 不使用 safeBigTerritories 扩张：被活棋包围的大空区仍可能被侵入。
        return alive, safe

    def settlement(self):
        """只输出证明结果；不把一气、少气、被包围或超预算当作死棋。"""
        key = tuple(self.grid)
        cached = self.__dict__.get('_settlement_cache')
        if cached is not None and cached[0] == key:
            return cached[1]
        if any(not liberties for _, _, liberties in self.groups()):
            raise ValueError('盘面含无气棋块，不是合法落子后的局面，拒绝计分')
        black_alive, black_safe = self._benson(BLACK)
        white_alive, white_safe = self._benson(WHITE)
        if black_safe & white_safe:
            raise AssertionError('Benson 安全区域发生冲突，拒绝计分')
        alive, dead, unresolved = black_alive | white_alive, set(), []
        for color, stones, _ in self.groups():
            opposing_safe = white_safe if color == BLACK else black_safe
            if stones <= opposing_safe:
                dead.update(stones)
            elif not stones <= alive:
                unresolved.append(frozenset(stones))
        owners = tuple(BLACK if p in black_safe else WHITE if p in white_safe else EMPTY
                    for p in range(len(self.grid)))
        result = Settlement(frozenset(alive), frozenset(dead), tuple(unresolved), owners)
        self._settlement_cache = (key, result)
        self.dead_stone_unresolved, self.dead_stone_proof_nodes = len(unresolved), 0
        return result

    def find_dead_stones(self):
        if not self.is_game_over():
            raise ValueError('双方连续 PASS 后才进行终局查子')
        dead = self.settlement().dead
        return {color: {divmod(p, self.size) for p in dead if self.grid[p] == color}
                for color in (BLACK, WHITE)}

    def dead_stone_counts(self):
        return {color: len(points) for color, points in self.find_dead_stones().items()}

    def area_ownership(self, grid=None):
        """逐点泛洪搜索：己方子和仅接触己方的空域归己方，共气/单官归中立。"""
        grid = self.grid if grid is None else grid
        owners, seen = list(grid), set()
        for start, value in enumerate(grid):
            if value or start in seen:
                continue
            region, border, stack = {start}, set(), [start]
            seen.add(start)
            while stack:
                for point in self.neighbors[stack.pop()]:
                    if grid[point]:
                        border.add(grid[point])
                    elif point not in seen:
                        seen.add(point)
                        region.add(point)
                        stack.append(point)
            owner = next(iter(border)) if len(border) == 1 else EMPTY
            for point in region:
                owners[point] = owner
        return owners

    def _scoring_grid(self, settle_dead):
        """唯一计分盘面：自动移除的证明来自原盘面，既不猜死活，也不改原局。"""
        grid = self.grid.copy()
        result = self.settlement()  # 同时拒绝含无气棋块的非法摆子局面。
        if settle_dead:
            if not self.is_game_over():
                raise ValueError('双方连续 PASS 后才能自动移除安全区域内的死子')
            for point in result.dead:
                grid[point] = EMPTY
        return grid, result

    def score_details(self, settle_dead=None, strict=True):
        """按选定规则精确算面积，settle_dead=False 供中盘盘面预览；终局搜索和训练使用默认值。
        """
        if settle_dead is None:
            settle_dead = self.is_game_over()
        grid, result = self._scoring_grid(settle_dead)
        owners = self.area_ownership(grid)
        stones = {c: grid.count(c) for c in (BLACK, WHITE)}
        territory = {c: sum(grid[p] == EMPTY and owner == c for p, owner in enumerate(owners))
                    for c in (BLACK, WHITE)}
        black, white = stones[BLACK] + territory[BLACK], stones[WHITE] + territory[WHITE] + self.komi
        self.last_score_breakdown = {'stones': stones, 'territory': territory,
                                    'shared': {p for p, owner in enumerate(owners) if not owner},
                                    'unresolved': len(result.unresolved),
                                    'removed': result.dead if settle_dead else frozenset(),
                                    'rules_id': RULES_ID}
        return stones, territory, {p: owners[p] for p in range(len(grid)) if not grid[p]}, black, white

    def score_game(self, settle_dead=None, strict=True):
        _, _, _, black, white = self.score_details(settle_dead, strict)
        return black, white, BLACK if black > white else WHITE if white > black else EMPTY

    def final_ownership(self):
        if not self.is_game_over():
            raise ValueError('终局逐点归属要求双方连续 PASS')
        grid, _ = self._scoring_grid(settle_dead=True)
        return self.area_ownership(grid)

    def cleanup_moves(self):
        """续弈保留争议区和敌方眼内的合法着法，只避免填已证明安全的己方区域。"""
        safe = self.settlement().safe_owner
        legal = self.legal_moves()
        return [m for m in legal if m is PASS or safe[self._point(m)] != self.current_player]


def ladder_captured(board, anchor, defender_first=False, node_limit=128):
    return _cached_ladder(board.size, tuple(board.grid), board.position_history,
                        board.previous_position, board.current_player, anchor, defender_first, node_limit)


@lru_cache(maxsize=64)
def _cached_ladder(size, grid, history, previous, player, anchor, defender_first, node_limit):
    board = GoBoard(size)
    board.grid = list(grid)
    board.position_history, board.previous_position = history, previous
    board.current_player = player
    return _read_ladder(board, anchor, defender_first, node_limit)


def _read_ladder(board, anchor, defender_first=False, node_limit=128):
    """连续打吃的征子阅读；劫或阅读不足返回 None，不作为终局查子的证据。"""
    color = board.grid[anchor]
    if not color:
        return True
    state = board.clone()
    state.passes = 0
    state.current_player = color if defender_first else 3 - color
    nodes = 0

    def read(position, depth):
        nonlocal nodes
        nodes += 1
        if nodes > node_limit or depth >= 2 * board.size * board.size:
            return None
        if position.grid[anchor] != color:
            return True
        stones, liberties = position._group(position.grid, anchor)
        defending = position.current_player == color
        if len(liberties) >= (2 if defending else 3):
            return False
        candidates = set(liberties)
        if defending:
            checked = set()
            for stone in stones:
                for neighbor in position.neighbors[stone]:
                    if position.grid[neighbor] == 3 - color and neighbor not in checked:
                        group, air = position._group(position.grid, neighbor)
                        checked.update(group)
                        if len(air) == 1:
                            candidates.update(air)
        unknown, legal_count = False, 0
        for point in sorted(candidates):
            outcome = position._position_after(point, position.current_player)
            if outcome is None:
                continue
            next_grid, removed = outcome
            group, air = position._group(next_grid, point)
            if removed == 1 and len(group) == 1 and len(air) == 1:
                unknown = True  # 征子依赖劫，不能当作已读清。
                continue
            legal_count += 1
            child = position.clone()
            # outcome已经在父局面上完成自杀/禁着校验，副本无需再算一次。
            child._apply_verified_move(divmod(point, board.size), outcome)
            result = read(child, depth + 1)
            if result is (False if defending else True):
                return result
            unknown |= result is None
        if unknown:
            return None
        return True if defending else (False if legal_count else None)

    return read(state, 0)

"""局部攻防阅读。结果用于搜索选点，保留劫争和未读清的区别。"""
from dataclasses import dataclass

from Go_board import EMPTY, PASS, ladder_captured


HOLD, KO, CAPTURE = range(3)
MAX_REGION = 8
LOCAL_DEPTH = 24
LOCAL_NODES_PER_MOVE = 1400


def ladder_directions(board, allowed):
    """分别试下两气棋的每个打吃方向，再从守方开始读征子。"""
    allowed = set(allowed)
    groups = list(board.groups())
    friendly = [(stones, liberties) for color, stones, liberties in groups if color == board.current_player]
    attacks, alternatives = set(), {}
    for color, stones, liberties in groups:
        if color == board.current_player or len(liberties) != 2:
            continue
        anchor = min(stones)
        proven, other = set(), set()
        for point in sorted(liberties):
            move = divmod(point, board.size)
            if move not in allowed:
                continue
            child = board.clone()
            child.play(move)
            if ladder_captured(child, anchor, defender_first=True) is True:
                proven.add(move)
            elif child.captures[board.current_player] == board.captures[board.current_player]:
                # 保留兼有提子、解打吃或连接作用的着法。
                saves = any(air == {point} for _, air in friendly)
                joins = sum(any(q in chain for q in board.neighbors[point]) for chain, _ in friendly)
                if not saves and joins < 2:
                    other.add(move)
        attacks.update(proven)
        for move in other:
            alternatives.setdefault(move, set()).update(proven)
    replacements = {move: next(iter(proven)) for move, proven in alternatives.items()
                    if len(proven) == 1 and move not in attacks}
    return attacks, replacements


@dataclass(frozen=True)
class ClosedFight:
    color: int
    target: frozenset
    region: frozenset
    wall: frozenset


@dataclass(frozen=True)
class CornerFight:
    color: int
    anchor: int
    region: frozenset
    gates: frozenset
    linked: frozenset = frozenset()
    outside_gates: frozenset = frozenset()

    def moves(self, board, priors, width):
        """更新关联棋块及其眼位，允许提子后的局部反击继续入树。"""
        if self.linked:
            stones, liberties, bridges = self.position(board)
            if stones and not stones <= self.region:
                return ()
            if not stones and (board.last_move is PASS or board._point(board.last_move) not in self.region):
                return ()
        else:
            if board.grid[self.anchor] != self.color:
                if direct_capture_reply(board) is PASS:
                    return ()
                stones, liberties = set(), set()
            else:
                stones, liberties = board._group(board.grid, self.anchor)
            if not stones <= self.region or not liberties <= self.region:
                return ()
            bridges = frozenset()
        region = self.region | liberties if self.linked and board.current_player == self.color else self.region
        moves = [move for move in priors if move is not PASS and board._point(move) in region]
        urgent = liberties if len(liberties) == 1 else ()
        if self.linked and stones:
            # 保留实际气与出入口旁的整形点。每层重新计算连接关系。
            points = {move: board._point(move) for move in moves}
            priorities = {move: corner_point_priority(board, point, liberties, bridges)
                          for move, point in points.items()}
            moves.sort(key=lambda move: (points[move] in urgent, priorities[move], priors[move]), reverse=True)
            shortlist = moves[:width]
            quiet = [move for move in moves if priorities[move] >= 6 and points[move] not in liberties]
            if quiet and len(shortlist) > 1 and not any(move in shortlist for move in quiet):
                shortlist[-1] = quiet[0]
            return shortlist
        moves.sort(key=lambda move: (board._point(move) in urgent, priors[move]), reverse=True)
        return moves[:width]

    def position(self, board):
        stones, liberties, bridges = set(), set(), set()
        for color, chain, air in board.groups():
            if color != self.color or not chain & self.linked:
                continue
            stones.update(chain)
            bridges.update(liberties & air)
            liberties.update(air)
        return stones, liberties, bridges


def direct_capture_reply(board):
    """提掉上一手形成的一气棋块，并检查劫、全同禁着和自杀。"""
    if board.last_move is PASS:
        return PASS
    point = board._point(board.last_move)
    if board.grid[point] != 3 - board.current_player:
        return PASS
    _, liberties = board._group(board.grid, point)
    if len(liberties) != 1:
        return PASS
    liberty = next(iter(liberties))
    return divmod(liberty, board.size) if board._position_after(liberty, board.current_player) else PASS


def corner_point_priority(board, point, liberties, bridges):
    """按连接、出口与相邻眼位排序，包含不直接紧气的点眼候选。"""
    neighbors = board.neighbors[point]
    adjacent_air = sum(q in liberties for q in neighbors)
    on_edge = len(neighbors) < 4
    if point in bridges:
        return 7
    if on_edge and adjacent_air >= 2:
        return 6 + int(any(q in bridges for q in neighbors))
    if point in liberties:
        supported = any(board.grid[q] == board.current_player for q in neighbors)
        return 4 + 3 * supported
    return 3 if adjacent_air >= 2 else 0


def linked_corner_fights(board, allowed):
    """把可合法连接的边角弱棋（含被打吃的棋块）纳入同一个局部搜索。"""
    size = board.size
    settled = board.settlement()
    groups = [(color, stones, air) for color, stones, air in board.groups()
              if 1 <= len(air) <= 5 and len(stones) <= 8
              and not stones <= settled.alive and not stones <= settled.dead]
    legal = {board._point(move) for move in allowed if move is not PASS}
    ranked = {}
    for r0, c0 in ((0, 0), (0, size - 1), (size - 1, 0), (size - 1, size - 1)):
        for color in (board.current_player, 3 - board.current_player):
            remaining = [(stones, air) for owner, stones, air in groups if owner == color
                         and all(max(abs(p // size - r0), abs(p % size - c0)) <= 4 for p in stones)]
            while remaining:
                chain, air = remaining.pop(0)
                stones, liberties, bridges = set(chain), set(air), set()
                merged = True
                while merged:
                    merged = False
                    for index, (chain, air) in enumerate(remaining):
                        links = {p for p in liberties & air if board._position_after(p, color)}
                        if links:
                            stones.update(chain)
                            liberties.update(air)
                            bridges.update(links)
                            remaining.pop(index)
                            merged = True
                            break
                if not bridges or not 3 <= len(stones) <= 9:
                    continue
                wall = {q for p in stones for q in board.neighbors[p] if board.grid[q] == 3 - color}
                if len(wall) < 3:
                    continue
                row_extent = max(abs(p // size - r0) for p in stones)
                col_extent = max(abs(p % size - c0) for p in stones)
                region = frozenset(r * size + c for r in range(size) for c in range(size)
                                   if abs(r - r0) <= max(3, row_extent + 1)
                                   and abs(c - c0) <= max(3, col_extent + 1))
                points = sorted(legal & region, key=lambda p: (
                    -corner_point_priority(board, p, liberties, bridges), p))
                gates = frozenset(p for p in points[:6] if corner_point_priority(board, p, liberties, bridges) >= 4)
                rank = len(wall), len(bridges), len(stones)
                if gates and (color not in ranked or rank > ranked[color][0]):
                    ranked[color] = (rank, CornerFight(color, min(stones), region, gates, frozenset(stones)))
    return [fight for _, fight in ranked.values()]


def open_corner_fight(board, allowed):
    """找靠近角部、被贴身封锁且仍有一路出口的弱棋。"""
    size = board.size
    settled = board.settlement()
    allowed = {board._point(move) for move in allowed if move is not PASS}
    fights = []
    for color, stones, liberties in board.groups():
        if len(stones) < 3 or not 2 <= len(liberties) <= 5 or stones <= settled.alive or stones <= settled.dead:
            continue
        wall = {q for p in stones for q in board.neighbors[p] if board.grid[q] == 3 - color}
        if len(wall) < 3:
            continue
        for corner_row, corner_col in ((0, 0), (0, size - 1), (size - 1, 0), (size - 1, size - 1)):
            row_extent = max(abs(p // size - corner_row) for p in stones)
            col_extent = max(abs(p % size - corner_col) for p in stones)
            if max(row_extent, col_extent) > 3:
                continue
            region = frozenset(r * size + c for r in range(size) for c in range(size)
                               if abs(r - corner_row) <= max(3, row_extent + 1)
                               and abs(c - corner_col) <= max(3, col_extent + 1))
            gates = set()
            for point in liberties & allowed & region:
                row, col = divmod(point, size)
                if row != corner_row and col != corner_col:
                    continue
                # 边上能封住出路的扳点，通常有一枚斜邻的外侧棋子接应。
                if not any(abs(q // size - row) == abs(q % size - col) == 1 for q in wall):
                    continue
                if any(board.grid[q] == EMPTY and q not in liberties for q in board.neighbors[point]):
                    gates.add(point)
            if gates:
                # 比较沿边向外扩张的出口时，给远离角尖的封口扳留出深读预算。
                outside = frozenset(p for p in gates if
                                    abs(p // size - corner_row) + abs(p % size - corner_col) >= 2)
                fight = CornerFight(color, min(stones), region, frozenset(gates), outside_gates=outside)
                fights.append((len(wall), len(stones), -len(liberties), fight))
    return max(fights, key=lambda item: item[:3])[-1] if fights else None


def _closed_fight(board, color, stones, liberties, groups, alive):
    """找与目标棋块相邻的小块封闭空点，把独立外气一并纳入。"""
    region = set(liberties)
    wall = {neighbor for stone in stones for neighbor in board.neighbors[stone]
            if board.grid[neighbor] == 3 - color}
    pending = list(liberties)
    while pending:
        for point in board.neighbors[pending.pop()]:
            if point in region or point in stones:
                continue
            if board.grid[point] == EMPTY:
                region.add(point)
                pending.append(point)
                if len(region) > MAX_REGION:
                    return None
            elif board.grid[point] == color:
                return None
            else:
                wall.add(point)
    edge = board.size - 1
    if len(region) < 3 or not any(0 in divmod(p, board.size) or edge in divmod(p, board.size) for p in region):
        return None
    for chain_color, chain, air in groups:
        if chain_color == color or not chain & wall:
            continue
        # 允许眼内已有的侵入子继续参与阅读，其被提后的位置也属于局部。
        if air <= region and all(q in chain or q in stones or q in region
                                 for p in chain for q in board.neighbors[p]):
            region.update(chain)
            wall.difference_update(chain)
            if len(region) > MAX_REGION:
                return None
        elif not chain <= alive and len(air - region) <= 1:
            return None
    return ClosedFight(color, stones, frozenset(region), frozenset(wall))


def closed_fights(board):
    groups = list(board.groups())
    settled = board.settlement()
    fights = []
    for color, stones, liberties in groups:
        if len(stones) < 2 or len(liberties) > MAX_REGION or stones <= settled.alive or stones <= settled.dead:
            continue
        fight = _closed_fight(board, color, stones, liberties, groups, settled.alive)
        if fight is not None:
            fights.append(fight)
    return sorted(fights, key=lambda fight: (-len(fight.target), min(fight.target)))[:2]


class _LocalReader:
    def __init__(self, board, fight, goal, cancel, node_limit, depth_limit):
        self.fight, self.goal, self.cancel = fight, goal, cancel
        self.remaining, self.depth_limit = node_limit, depth_limit
        points = sorted(fight.region, key=lambda p: (
            -sum(q in fight.region for q in board.neighbors[p]),
            -sum(q in fight.target for q in board.neighbors[p]), p))
        self.points = (*points, PASS)

    def move_result(self, position, point, depth):
        """返回 (可下或需考察劫, 攻击方能否达到当前目标)。"""
        if point is PASS:
            child = position.clone()
            child.play(PASS)
        else:
            outcome = position._position_after(point, position.current_player)
            if outcome is None:
                repeated = position._position_after(point, position.current_player, check_history=False)
                if repeated is None:
                    return False, None
                result = self.goal == KO if tuple(repeated[0]) == position.previous_position else None
                return True, result
            child = position.clone()
            child._apply_verified_move(divmod(point, position.size), outcome)
            if outcome[1] == 1 and all(child.grid[p] != self.fight.color for p in self.fight.target):
                stones, liberties = child._group(child.grid, point)
                if len(stones) == len(liberties) == 1:
                    return True, self.goal == KO
        return True, self.read(child, depth + 1)

    def read(self, position, depth):
        fight = self.fight
        surviving = {p for p in fight.target if position.grid[p] == fight.color}
        if not surviving:
            return True
        if any(position.grid[p] != 3 - fight.color for p in fight.wall):
            return None
        settled = position.settlement()
        if surviving <= settled.alive:
            return False
        if position.is_game_over():
            return surviving <= settled.dead
        if self.remaining <= 0 or depth >= self.depth_limit or (self.cancel is not None and self.cancel.is_set()):
            return None
        self.remaining -= 1

        attacking = position.current_player != fight.color
        unknown = False
        for point in self.points:
            if point is not PASS and position.grid[point] != EMPTY:
                continue
            considered, result = self.move_result(position, point, depth)
            if not considered:
                continue
            if result is attacking:
                return attacking
            unknown |= result is None
        return None if unknown else not attacking


def read_closed_fight(board, fight, allowed, cancel=None, *, node_limit=LOCAL_NODES_PER_MOVE,
                      depth_limit=LOCAL_DEPTH):
    """每个候选独立限额，返回捕获结果的上下界。"""
    results = {}
    for move in allowed:
        if move is PASS or board._point(move) not in fight.region:
            continue
        if cancel is not None and cancel.is_set():
            break
        point = board._point(move)
        clean = _LocalReader(board, fight, CAPTURE, cancel, node_limit, depth_limit)
        considered, capture = clean.move_result(board, point, 0)
        if not considered:
            continue
        if capture is True:
            results[move] = (CAPTURE, CAPTURE)
            continue
        struggle = _LocalReader(board, fight, KO, cancel, node_limit, depth_limit)
        _, ko = struggle.move_result(board, point, 0)
        lower = KO if ko is True else HOLD
        upper = HOLD if ko is False else KO if capture is False else CAPTURE
        results[move] = lower, upper
    return results


def root_tactical_hints(board, allowed, cancel):
    """确定结果优先。唯一值得尝试的未决劫点只获较小的优先级。"""
    attacks, directions = ladder_directions(board, allowed)
    bonus = dict.fromkeys(attacks, 0.14)
    confirmed, provisional = set(attacks), set()
    for fight in closed_fights(board):
        results = read_closed_fight(board, fight, allowed, cancel)
        if not results:
            continue
        verified = True
        if board.current_player == fight.color:
            if not any(lower > HOLD for lower, _ in results.values()):
                continue
            moves = [move for move, (_, upper) in results.items() if upper == HOLD]
            weight = 0.14
        else:
            best = max(lower for lower, _ in results.values())
            if best > HOLD:
                moves = [move for move, (lower, _) in results.items() if lower == best]
                weight = 0.16 if best == CAPTURE else 0.11
            else:
                moves = [move for move, (_, upper) in results.items() if upper > HOLD]
                if len(moves) != 1 or results[moves[0]][1] != KO:
                    continue
                weight = 0.08
                verified = False
        (confirmed if verified else provisional).update(moves)
        for move in moves:
            bonus[move] = max(bonus.get(move, 0), weight)
    return (bonus, {move: alternative for move, alternative in directions.items() if move not in bonus},
            frozenset(provisional - confirmed))

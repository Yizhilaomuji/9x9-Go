"""网络引导的 PUCT；没有随机 rollout。"""
import math
import multiprocessing
import os
import random
import threading
from dataclasses import replace
from multiprocessing.connection import wait
from types import SimpleNamespace

from Go_board import GoBoard, BLACK, WHITE, PASS
from Go_tactics import direct_capture_reply, linked_corner_fights, open_corner_fight, root_tactical_hints

SIMULATIONS = 4000
EXPLORATION = 0.9
SCORE_UTILITY_SCALE = 10.0
SCORE_UTILITY_WEIGHT = 0.10
MIN_PASS_MOVE = 50
AVAILABLE_CPUS = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
PARALLEL_WORKERS = min(8, AVAILABLE_CPUS)
LOCAL_PROBE_INTERVAL = 5
LOCAL_PROBE_DEPTH = 16
LOCAL_PROBE_PLAY_WEIGHT = 0.5


def simulations_for_move(move_count, base_simulations=SIMULATIONS):
    factor = 1.5 if move_count < 10 else 2.0 if move_count < 50 else 1.0
    return max(1, round(base_simulations * factor))


def pass_policy(board, moves):
    if board.move_count < MIN_PASS_MOVE and not getattr(board, 'cleanup_mode', False) and any(m is not PASS for m in moves):
        return [m for m in moves if m is not PASS]
    return moves


def root_moves(board, allowed=None):
    """根节点和新展开的树内节点共用相同的搜索着法。"""
    if allowed is None and getattr(board, 'cleanup_mode', False):
        allowed = board.cleanup_moves()
    moves = board.legal_moves()
    if allowed is not None:
        moves = [move for move in moves if move in allowed]
    ordinary = [move for move in moves if move is not PASS]
    safe = board.settlement().safe_owner
    non_eyes = [move for move in ordinary if not (
        safe[board._point(move)] == board.current_player and
        board.is_true_eye(board._point(move), board.current_player))]
    if non_eyes:
        moves = [move for move in moves if move is PASS or move in non_eyes]
    elif ordinary and PASS in moves and board.move_count >= MIN_PASS_MOVE:
        return [PASS]
    return pass_policy(board, moves) or [PASS]


def root_tactics(board, allowed, budget, cancel):
    bonus, directions, provisional = {}, {}, frozenset()
    if budget >= 64 and len(allowed) > 1:
        bonus, directions, provisional = root_tactical_hints(board, allowed, cancel)
    fights = ()
    if budget >= 128 and not bonus:
        single = open_corner_fight(board, allowed)
        linked = linked_corner_fights(board, allowed)
        by_color = {fight.color: fight for fight in linked}
        if single is not None:
            group = by_color.get(single.color)
            if group is None:
                by_color[single.color] = single
            elif single.anchor in group.linked:
                by_color[single.color] = replace(group, region=group.region | single.region,
                                                 gates=group.gates | single.gates,
                                                 outside_gates=single.outside_gates)
        fights = tuple(by_color.values())
    return bonus, directions, fights, provisional


class MCTSNode:
    def __init__(self, board, parent=None, move=PASS):
        self.board, self.parent, self.move = board, parent, move
        self.children, self.priors = {}, None
        self.root_evaluated = False
        self.visits, self.value_sum, self.score_sum = 0, 0.0, 0.0
        self.probe_visits = 0
        self.provisional_tactics = frozenset()
        self.capture_reply = PASS
        self.local_candidates = {}
        self.network_value, self.network_score = 0.0, 0.0

    @property
    def play_visits(self):
        return self.visits - (1 - LOCAL_PROBE_PLAY_WEIGHT) * self.probe_visits

    def set_priors(self, probabilities, value=0.0, score=0.0):
        self.network_value, self.network_score = value, score
        moves = root_moves(self.board)
        priors = {move: max(0.0, float(probabilities[self.board.size ** 2 if move is PASS
                                                else self.board._point(move)])) for move in moves}
        total = sum(priors.values())
        self.priors = ({move: probability / total for move, probability in priors.items()}
                    if total else {move: 1 / len(moves) for move in moves})
        self.capture_reply = direct_capture_reply(self.board)


class MCTS:
    def __init__(self, simulations=SIMULATIONS, exploration=EXPLORATION, evaluator=None, *, device='auto',
                 heuristics=True):
        if simulations < 1:
            raise ValueError('simulations 必须至少为 1')
        self.simulations, self.exploration, self.evaluator = simulations, exploration, evaluator
        self.device = device
        # heuristics=False：纯 PUCT，不加征子/角部战斗加分、不强制先读提子与打吃点、不做根节点预筛。
        # 训练自弈用纯 PUCT，访问分布才是网络+搜索本身的结论；人机对弈仍可开启。
        self.heuristics = heuristics

    def _evaluate(self, board, *, at_root=False):
        if board.is_game_over():
            black, white, winner = board.score_game()
            value = 0.0 if not winner else (1.0 if winner == board.current_player else -1.0)
            return None, value, (black - white) * (1 if board.current_player == BLACK else -1)
        if self.evaluator is None:
            from Go_training import load_evaluator
            self.evaluator = load_evaluator(device=self.device)
        if at_root:
            return getattr(self.evaluator, 'predict_root', self.evaluator.predict)(board)
        return self.evaluator.predict(board)

    @staticmethod
    def _same_position(left, right):
        return (left.size == right.size and left.komi == right.komi
                and left.grid == right.grid and left.current_player == right.current_player
                and left.passes == right.passes and left.position_history == right.position_history
                and left.move_count == right.move_count
                and getattr(left, 'cleanup_mode', False) == getattr(right, 'cleanup_mode', False))

    @classmethod
    def advance_root(cls, root, move, board):
        child = None if root is None else root.children.get(move)
        if child is not None and cls._same_position(child.board, board):
            child.parent = None
            return child
        return None

    @staticmethod
    def first_replies(root, allowed, budget):
        """预算内让每个根候选至少见到一个回应。可复用已展开的后续。"""
        if budget < 3 * len(allowed) or len(allowed) < 2:
            return []
        depth = 3 if budget >= 4 * len(allowed) else 2
        schedule = []
        for move in allowed:
            child = root.children.get(move)
            if child is None:
                schedule.extend([move] * depth)
            elif not child.children and not child.board.is_game_over():
                schedule.extend([move] * (depth - 1))
        return schedule

    def get_best_move(self, board, cancel=None, progress=None, simulations=None,
                    root=None, return_root=False, allowed_root_moves=None, root_noise=0.0, tactics=None,
                    screen_root=True):
        budget = self.simulations if simulations is None else simulations
        if budget < 1:
            raise ValueError('搜索预算必须为正数')
        if not 0 <= root_noise <= 1:
            raise ValueError('根节点噪声比例必须在0到1之间')
        if board.is_game_over():
            return (PASS, None) if return_root else PASS
        if root is None or not self._same_position(root.board, board):
            root = MCTSNode(board.clone())
        if not root.root_evaluated:
            probabilities, value, score = self._evaluate(root.board, at_root=True)
            root.set_priors(probabilities, value, score)
            root.root_evaluated = True
        if allowed_root_moves is None and getattr(board, 'cleanup_mode', False):
            allowed_root_moves = board.cleanup_moves()
        allowed = root_moves(board, allowed_root_moves)
        active_priors = {move: root.priors.get(move, 0.0) for move in allowed}
        total = sum(active_priors.values())
        active_priors = ({move: p / total for move, p in active_priors.items()} if total else
                        {move: 1 / len(allowed) for move in allowed})
        if tactics is None:
            tactics = (root_tactics(board, allowed, budget, cancel) if self.heuristics
                       else ({}, {}, (), frozenset()))
        tactical_bonus, ladder_directions, fights, root.provisional_tactics = tactics
        local_plans = [(fight, [move for move in allowed if move is not PASS and board._point(move) in fight.gates])
                       for fight in fights]
        local_plans = [(fight, moves) for fight, moves in local_plans if moves]
        screen = self.first_replies(root, allowed, budget) if screen_root and self.heuristics else []
        for move, better in ladder_directions.items():
            redirected = 0.85 * active_priors[move]
            active_priors[move] -= redirected
            active_priors[better] += redirected
        if tactical_bonus:
            tactical_mass = sum(tactical_bonus.values())
            active_priors = {move: 0.75 * p + 0.25 * tactical_bonus.get(move, 0) / tactical_mass
                             for move, p in active_priors.items()}
        if root_noise:
            noise = [random.gammavariate(0.3, 1.0) for _ in allowed]
            total_noise = sum(noise)
            for move, sample in zip(allowed, noise):
                active_priors[move] = (1 - root_noise) * active_priors[move] + root_noise * sample / total_noise
        critical = set()
        for _, _, liberties in (board.groups() if self.heuristics else ()):
            if len(liberties) == 1:
                move = divmod(next(iter(liberties)), board.size)
                if move in active_priors:
                    critical.add(move)
        for simulation in range(budget):
            if cancel is not None and cancel.is_set():
                return (PASS, None) if return_root else PASS
            node = root
            screening = simulation < len(screen)
            local_index, remainder = divmod(simulation - len(screen), LOCAL_PROBE_INTERVAL)
            focused = bool(local_plans) and not screening and remainder == 0
            probe = screening or focused
            if focused:
                turn, index = divmod(local_index, len(local_plans))
                fight, probe_moves = local_plans[index]
                if turn < 2 * len(probe_moves):
                    probe_moves = [probe_moves[turn % len(probe_moves)]]
                elif fight.outside_gates and turn % 4 != 0:
                    outlets = [move for move in probe_moves if board._point(move) in fight.outside_gates]
                    probe_moves = outlets or probe_moves
            while not node.board.is_game_over():
                at_root = node is root
                priors = active_priors if at_root else node.priors
                moves = allowed if at_root else priors
                local_prior_total = None
                if focused and node.board.move_count - board.move_count < LOCAL_PROBE_DEPTH:
                    # 先把少量候选读深，访问累积后再扩大局部的应手范围。
                    width = 2 + math.isqrt(node.probe_visits // 16)
                    if at_root:
                        local_moves = probe_moves
                    else:
                        key = fight, width
                        if key not in node.local_candidates:
                            node.local_candidates[key] = fight.moves(node.board, priors, width)
                        local_moves = node.local_candidates[key]
                    if local_moves:
                        moves = local_moves
                        local_prior_total = sum(priors[move] for move in moves)
                    else:
                        focused = False
                sqrt_visits = math.sqrt(max(1, node.visits))
                baseline = node.value_sum / node.visits if node.visits else node.network_value
                # 未访问着法共享父节点估计和目差修正。
                unvisited_value = baseline - 0.15 + SCORE_UTILITY_WEIGHT * math.tanh(
                    node.network_score / SCORE_UTILITY_SCALE)

                def urgency(move):
                    child = node.children.get(move)
                    visits = 0 if child is None else child.visits
                    value = unvisited_value
                    if visits:
                        value = -child.value_sum / visits
                        score = -child.score_sum / visits
                        value += SCORE_UTILITY_WEIGHT * math.tanh(score / SCORE_UTILITY_SCALE)
                    if at_root:
                        value += tactical_bonus.get(move, 0.0)
                        if move in ladder_directions:
                            value -= 0.12
                    prior = priors[move]
                    if local_prior_total is not None:
                        prior = prior / local_prior_total if local_prior_total else 1 / len(moves)
                        if fight.linked:
                            prior = 0.45 * prior + 0.55 / len(moves)
                    return value + self.exploration * prior * sqrt_visits / (1 + visits)

                capture = node.capture_reply if self.heuristics else PASS
                captured_branch = node.children.get(capture)
                capture_visits = captured_branch.visits if captured_branch is not None else 0
                capture_quota = 4 if focused else 2
                if at_root and screening:
                    move = screen[simulation]
                elif (capture is not PASS and capture in priors and capture_visits < capture_quota
                      and (not at_root or capture in allowed)):
                    # 先读真实提子，下一轮也可以继续读反提或第二次弃子。
                    move = capture
                else:
                    tactical = [m for m in moves if m in critical and m not in node.children] if at_root else []
                    move = max(tactical, key=active_priors.get) if tactical else max(moves, key=urgency)
                if move not in node.children:
                    position = node.board.clone()
                    position.play(move)
                    child = MCTSNode(position, node, move)
                    node.children[move] = child
                    node = child
                    break
                node = node.children[move]
            probabilities, value, score = self._evaluate(node.board)
            if probabilities is not None and not node.board.is_game_over() and node.priors is None:
                node.set_priors(probabilities, value, score)
            while node is not None:
                node.visits += 1
                node.probe_visits += int(probe)
                node.value_sum += value
                node.score_sum += score
                value, score, node = -value, -score, node.parent
            if progress is not None:
                progress[0] = simulation + 1
        searched = [child for move, child in root.children.items() if move in allowed]
        move = max(searched, key=lambda child: child.play_visits).move if searched else allowed[0]
        return (move, root) if return_root else move


class _WorkerProgress:
    def __init__(self, counters, index):
        self.counters, self.index = counters, index

    def __setitem__(self, key, value):
        self.counters[self.index] = value


def _worker(connection, cancel, counters, index, exploration, diversify, device):
    random.seed(os.urandom(16))
    ai, root, game = MCTS(exploration=exploration, device=device), None, None
    try:
        while True:
            command = connection.recv()
            if command[0] == 'stop':
                return
            _, board, path, budget, current_game, tactics = command
            try:
                if game != current_game:
                    root, ai.evaluator, game = None, None, current_game
                else:
                    for move, position in path:
                        root = MCTS.advance_root(root, move, position)
                _, root = ai.get_best_move(board, cancel=cancel,
                                        progress=_WorkerProgress(counters, index),
                                        simulations=budget, root=root, return_root=True,
                                        root_noise=0.03 if diversify else 0.0, tactics=tactics,
                                        screen_root=index == 0)
                if cancel.is_set():
                    root = None
                    connection.send(('cancelled', []))
                else:
                    connection.send(('done', [(c.move, c.play_visits, -c.value_sum, -c.score_sum)
                                            for c in root.children.values()]))
            except Exception as error:
                root = None
                connection.send(('error', repr(error)))
    except (EOFError, BrokenPipeError):
        return
    finally:
        connection.close()


class ParallelMCTS:
    """界面对局并行搜索；训练端直接使用 MCTS 和固定每回合预算。"""
    def __init__(self, exploration=EXPLORATION, workers=PARALLEL_WORKERS, *, device='cpu'):
        if workers < 1:
            raise ValueError('搜索进程数必须为正数')
        self.device = device
        context = multiprocessing.get_context('spawn')
        self.cancel_event = context.Event()
        self.counters = context.Array('i', workers, lock=False)
        self.connections, self.processes = [], []
        self.lock, self.closed = threading.Lock(), False
        try:
            for index in range(workers):
                parent, child = context.Pipe()
                process = context.Process(target=_worker, args=(child, self.cancel_event,
                                        self.counters, index, exploration, workers > 1, device), daemon=True)
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
        except Exception:
            self.close()
            raise

    @staticmethod
    def merged_stats(stats_by_worker):
        combined = {}
        for stats in stats_by_worker:
            for move, visits, wins, score in stats:
                item = combined.setdefault(move, [0, 0.0, 0.0])
                item[0] += visits
                item[1] += wins
                item[2] += score
        return [SimpleNamespace(move=m, visits=v[0], wins=v[1], score_sum=v[2])
                for m, v in combined.items()]

    def search(self, board, move_path, budget, game_number, stop, progress):
        if budget < len(self.connections):
            raise ValueError('搜索预算不能少于进程数')
        with self.lock:
            self.cancel_event.clear()
            count = len(self.connections)
            allowed = root_moves(board)
            tactics = root_tactics(board, allowed, budget, stop)
            if stop.is_set():
                return PASS
            for index, connection in enumerate(self.connections):
                self.counters[index] = 0
                connection.send(('search', board, move_path,
                                 budget // count + (index < budget % count), game_number, tactics))
            pending, results = set(self.connections), []
            while pending:
                if stop.is_set():
                    self.cancel_event.set()
                for connection in wait(pending, timeout=0.1):
                    status, payload = connection.recv()
                    pending.remove(connection)
                    if status == 'error':
                        self.cancel_event.set()
                        raise RuntimeError(payload)
                    results.append(payload)
                progress[0] = sum(self.counters)
                if pending and any(not process.is_alive() for process in self.processes):
                    raise RuntimeError('MCTS 搜索进程意外退出')
            if stop.is_set():
                return PASS
            stats = [item for item in self.merged_stats(results) if item.move in allowed]
            return max(stats, key=lambda item: item.visits).move if stats else allowed[0]

    def cancel(self):
        self.cancel_event.set()

    def close(self):
        self.cancel()
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for connection in self.connections:
                try:
                    connection.send(('stop',))
                except (BrokenPipeError, EOFError, OSError):
                    pass
                connection.close()
            for process in self.processes:
                process.join(timeout=1)
                if process.is_alive():
                    process.terminate()
                    process.join()

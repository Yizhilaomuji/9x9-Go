import argparse
import copy
import io
import json
import uuid
from pathlib import Path
import math
import multiprocessing
import os
import random
import shutil
import signal
import tempfile
import threading
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from itertools import accumulate
from time import monotonic, time

import torch
from torch import nn
import torch.nn.functional as F

from Go_board import GoBoard, BLACK, WHITE, PASS, RULES, ladder_captured
from Go_inference import BatchedInference, network_outputs
from Go_search import AVAILABLE_CPUS, LOCAL_PROBE_PLAY_WEIGHT, MCTS, root_moves

SIZE, ACTIONS, BASE_PLANES, FEATURE_PLANES = 9, 82, 6, 16
FORMAT_VERSION, REPLAY_SCHEMA = 9, 'policy-value-score-ownership-weighted-v2'
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'go_model.pt')
DEFAULT_SELF_PLAY_WORKERS = min(16, AVAILABLE_CPUS)
DEFAULT_GATE_GAMES = 26
DEFAULT_GATE_WINS_PER_COLOR = 7
FIRST_PROGRESS_SECONDS = 15
PROGRESS_SECONDS = 60


def transform_board_tensor(tensor, rotation, flip):
    rotated = torch.rot90(tensor, rotation, (-2, -1))
    return rotated.flip(-1) if flip else rotated


BOARD_SYMMETRIES = tuple((rotation, flip) for rotation in range(4) for flip in (False, True))
SYMMETRY_POINTS = torch.stack([
    transform_board_tensor(torch.arange(SIZE * SIZE).reshape(SIZE, SIZE), rotation, flip).flatten()
    for rotation, flip in BOARD_SYMMETRIES
])
SYMMETRY_ACTIONS = torch.cat((SYMMETRY_POINTS, torch.full((len(BOARD_SYMMETRIES), 1), SIZE * SIZE)), dim=1)
ORIGINAL_ACTIONS = SYMMETRY_ACTIONS.argsort(dim=1)


def action_index(move):
    return SIZE * SIZE if move is PASS else move[0] * SIZE + move[1]


def tactical_planes(board, move_stats):
    """前七层兼容旧输入，另加自打吃规模、对方可征吃及己方被征危险。"""
    planes = [[0.0] * 81 for _ in range(10)]
    for color, stones, liberties in board.groups():
        own = color == board.current_player
        for stone in stones:
            planes[0 if own else 1][stone] = min(len(liberties), 8) / 8
            planes[2 if own else 3][stone] = float(len(liberties) == 1)
        if len(liberties) <= 2:
            # 对手先走的征子威胁；None（超预算/劫）不当作确定征吃。
            if ladder_captured(board, min(stones), node_limit=64) is True:
                for stone in stones:
                    planes[9 if own else 8][stone] = 1.0
    for point, removed, liberties, stones in move_stats:
        planes[4][point] = min(removed, 8) / 8
        planes[5][point] = min(liberties, 8) / 8
        planes[6][point] = float(liberties == 1)
        planes[7][point] = min(stones, 8) / 8 if liberties == 1 else 0.0
    return torch.tensor(planes, dtype=torch.float32).reshape(10, SIZE, SIZE)


def encode(board):
    if board.size != SIZE:
        raise ValueError('当前网络仅支持9路棋盘')
    key = (tuple(board.grid), board.current_player, board.passes, board.komi,
        board.position_history, board.previous_position)
    cached = board.__dict__.get('_network_encoding')
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    current = board.current_player
    legal, move_stats = board.legal_move_stats()
    indices = {point for point, _, _, _ in move_stats}
    basic = torch.tensor([
        [float(x == current) for x in board.grid],
        [float(x == 3 - current) for x in board.grid],
        [float(i in indices) for i in range(81)],
        [float(current == BLACK)] * 81, [float(board.passes > 0)] * 81,
        [board.komi / 10] * 81,
    ], dtype=torch.float32).reshape(BASE_PLANES, SIZE, SIZE)
    state = torch.cat((basic, tactical_planes(board, move_stats)))
    board._network_encoding = (key, state, legal)
    return state, legal


WIDTH = 48


def search_device():
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return 'xpu'
    return 'cpu'


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(WIDTH, WIDTH, 3, padding=1)
        self.second = nn.Conv2d(WIDTH, WIDTH, 3, padding=1)
        nn.init.zeros_(self.second.weight)
        nn.init.zeros_(self.second.bias)

    def forward(self, states):
        return F.relu(states + self.second(F.relu(self.first(states))))


class PolicyValueScoreNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Conv2d(FEATURE_PLANES, WIDTH, 3, padding=1), nn.ReLU(),
                                nn.Conv2d(WIDTH, WIDTH, 3, padding=1), nn.ReLU(),
                                nn.Conv2d(WIDTH, WIDTH, 3, padding=1), nn.ReLU())
        self.residual = nn.Sequential(*(ResidualBlock() for _ in range(3)))
        self.policy = nn.Linear(WIDTH * SIZE * SIZE, ACTIONS)
        self.value = nn.Linear(WIDTH * SIZE * SIZE, 1)
        self.score = nn.Linear(WIDTH * SIZE * SIZE, 1)
        # 共享逐点线性头；总卷积数恰为3+3*2=9。
        self.ownership = nn.Linear(WIDTH, 1)
        nn.init.zeros_(self.ownership.weight)
        nn.init.zeros_(self.ownership.bias)

    def forward(self, states):
        spatial = self.residual(self.trunk(states))
        features = spatial.flatten(1)
        return (self.policy(features), torch.tanh(self.value(features)).squeeze(-1),
                self.score(features).squeeze(-1),
                self.ownership(spatial.permute(0, 2, 3, 1)).squeeze(-1))


def new_network():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return PolicyValueScoreNet()


class Evaluator:
    def __init__(self, network, device='auto', *, inference=None):
        self.device = search_device() if device == 'auto' else device
        if inference is None:
            self.network = (network if self.device == 'cpu' else copy.deepcopy(network).to(self.device)).eval()
        else:
            self.network = None
        self.inference = inference

    def _outputs(self, states):
        if self.inference is not None:
            return self.inference(states)
        return network_outputs(self.network, self.device, states)

    def predict(self, board):
        state, legal = encode(board)
        outputs = self._outputs(state.unsqueeze(0))[0]
        logits = outputs[:ACTIONS]
        mask = torch.full_like(logits, float('-inf'))
        indices = [action_index(move) for move in legal]
        mask[indices] = logits[indices]
        probabilities = mask.softmax(0)
        return probabilities.tolist(), outputs[ACTIONS].item(), outputs[ACTIONS + 1].item()

    def predict_root(self, board):
        """批量推理八种朝向，把合法着法概率映射回原坐标再取平均。"""
        state, _ = encode(board)
        states = torch.stack([transform_board_tensor(state, rotation, flip)
                              for rotation, flip in BOARD_SYMMETRIES])
        outputs = self._outputs(states)
        logits = outputs[:, :ACTIONS]
        legal = torch.zeros(ACTIONS, dtype=torch.bool)
        legal[[action_index(move) for move in root_moves(board)]] = True
        probabilities = logits.masked_fill(~legal[SYMMETRY_ACTIONS], float('-inf')).softmax(dim=1)
        averaged = probabilities.gather(1, ORIGINAL_ACTIONS).mean(dim=0)
        return averaged.tolist(), outputs[0, ACTIONS].item(), outputs[0, ACTIONS + 1].item()

    def predict_ownership(self, board):
        state, _ = encode(board)
        with torch.no_grad():
            return self.network(state.unsqueeze(0).to(self.device))[3][0].sigmoid().cpu()


def load_checkpoint(path):
    if not os.path.isfile(path):
        return None
    if not os.path.getsize(path):
        raise ValueError(f'存档为空：{path}；请指定有效模型或另一个新路径')
    return torch.load(path, map_location='cpu', weights_only=True)


def load_model_weights(network, checkpoint):
    weights, initial = checkpoint['model'].copy(), network.state_dict()
    old = weights['trunk.0.weight']
    channels = old.shape[1]
    if channels not in (BASE_PLANES, 13, FEATURE_PLANES):
        raise ValueError(f'不支持的输入平面数：{channels}')
    upgraded = channels != FEATURE_PLANES or 'ownership.weight' not in weights
    if channels != FEATURE_PLANES:
        expanded = old.new_zeros(old.shape[0], FEATURE_PLANES, 3, 3)
        expanded[:, :channels] = old
        weights['trunk.0.weight'] = expanded
    for name, tensor in initial.items():
        if name not in weights and name.startswith(('residual.', 'ownership.')):
            weights[name] = tensor
            upgraded = True
    if old.shape[0] == 32:
        # 新通道保留随机输入；旧输出对新通道的权重从零开始。
        for name, source in weights.items():
            target = initial[name].clone()
            if target.shape == source.shape:
                continue
            prefix = tuple(slice(0, n) for n in source.shape)
            if source.ndim >= 2:
                target[:source.shape[0]].zero_()
            target[prefix] = source
            weights[name] = target
        upgraded = True
    network.load_state_dict(weights)
    return upgraded


def load_evaluator(path=MODEL_PATH, device='auto'):
    torch.set_num_threads(1)
    network = new_network()
    checkpoint = load_checkpoint(path)
    if checkpoint is not None:
        load_model_weights(network, checkpoint)
    return Evaluator(network, device)


def atomic_save(path, payload):
    path = os.path.abspath(path)
    fd, temporary = tempfile.mkstemp(prefix='.go-checkpoint-', suffix='.tmp', dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def backup_file(path, suffix, once=False):
    path = os.fspath(path)
    if not os.path.isfile(path):
        return None
    target = path + suffix
    if once and os.path.isfile(target):
        return target
    number = 1
    while os.path.lexists(target):
        target = f'{path}{suffix}-{number}'
        number += 1
    with open(path, 'rb') as source, open(target, 'xb') as destination:
        shutil.copyfileobj(source, destination)
        destination.flush()
        os.fsync(destination.fileno())
    return target


def publish_champion(path, network, generation):
    atomic_save(path, {'format_version': FORMAT_VERSION, 'rules': dict(RULES),
                    'feature_planes': FEATURE_PLANES, 'generation': generation,
                    'model': network.state_dict(), 'replay_buffer': []})


def old_champion_path(model_path):
    return os.path.join(os.path.dirname(os.path.abspath(model_path)), 'Go_old_best_model.pt')


def archive_previous_champion(model_path):
    """每次晋级前原样保存被替换的冠军；始终只保留最近一任。"""
    model_path = os.path.abspath(model_path)
    target = old_champion_path(model_path)
    if os.path.normcase(model_path) == os.path.normcase(target):
        raise ValueError('当前冠军不能与Go_old_best_model.pt使用同一个文件')
    if not os.path.isfile(model_path):
        return None
    fd, temporary = tempfile.mkstemp(prefix='.go-old-champion-', suffix='.tmp',
                                    dir=os.path.dirname(target))
    try:
        with os.fdopen(fd, 'wb') as destination, open(model_path, 'rb') as source:
            shutil.copyfileobj(source, destination)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return target


def publish_promoted_champion(path, network, generation):
    archive_previous_champion(path)
    publish_champion(path, network, generation)


@dataclass
class TrainingState:
    candidate: nn.Module
    champion: nn.Module
    optimizer: torch.optim.Optimizer
    buffer: deque
    progress: dict


def compatible_training_checkpoint(checkpoint):
    return (checkpoint is not None and checkpoint.get('rules') == RULES and
            (checkpoint.get('format_version'), checkpoint.get('replay_schema')) in (
                (FORMAT_VERSION, REPLAY_SCHEMA), (8, 'policy-value-score-ownership-v1')))


def policy_sample_weight(item):
    return float(item[7]) if len(item) > 7 else 1.0  


def load_training_state(args):
    torch.set_num_threads(1)
    candidate, champion = new_network(), new_network()
    deployed, checkpoint = load_checkpoint(args.model), load_checkpoint(args.state)
    progress = dict(completed_iterations=0, total_updates=0, total_games=0,
                    generation=0, promoted=0, rejected=0, buffer_resets=0)
    buffer = deque(maxlen=args.buffer_size)
    optimizer = torch.optim.Adam(candidate.parameters(), lr=args.learning_rate)
    compatible = compatible_training_checkpoint(checkpoint)
    if compatible:
        widened = load_model_weights(candidate, {'model': checkpoint['candidate_model']})
        load_model_weights(champion, {'model': checkpoint['champion_model']})
        if not widened:
            optimizer.load_state_dict(checkpoint['optimizer'])
        for group in optimizer.param_groups:
            group['lr'] = args.learning_rate
        buffer.extend(tuple(item[:7]) + (policy_sample_weight(item),)
                    for item in checkpoint['replay_buffer'][-args.buffer_size:])
        progress.update(checkpoint['progress'])
        rng = checkpoint.get('rng_state')
        if rng is not None:
            random.setstate(rng['python'])
            torch.set_rng_state(rng['torch'])
        published_generation = -1 if deployed is None else deployed.get('generation', 0)
        if published_generation < progress['generation']:
            # 先保存晋级决定再发布；中断后仅补发已经通过测试的冠军。
            publish_promoted_champion(args.model, champion, progress['generation'])
        elif published_generation > progress['generation']:
            raise ValueError('对局模型代数高于训练状态，请指定配套文件')
        elif deployed is not None:
            check = new_network()
            load_model_weights(check, deployed)
            if any(not torch.equal(value, check.state_dict()[name])
                for name, value in champion.state_dict().items()):
                raise ValueError('训练状态中的冠军与对局模型不同，请指定配套文件')
    else:
        if checkpoint is not None:
            raise ValueError('训练状态版本或规则不兼容；先运行 clear-buffer 备份并重建')
        if deployed is not None:
            load_model_weights(champion, deployed)
            progress['generation'] = deployed.get('generation', 0)
        candidate.load_state_dict(champion.state_dict())
        random.seed(args.seed)
        torch.manual_seed(args.seed)
    return TrainingState(candidate, champion, optimizer, buffer, progress)


def save_training_state(args, state):
    atomic_save(args.state, {
        'format_version': FORMAT_VERSION, 'rules': dict(RULES),
        'feature_planes': FEATURE_PLANES, 'replay_schema': REPLAY_SCHEMA,
        'candidate_model': state.candidate.state_dict(), 'champion_model': state.champion.state_dict(),
        'optimizer': state.optimizer.state_dict(), 'replay_buffer': list(state.buffer),
        'progress': dict(state.progress),
        'rng_state': {'python': random.getstate(), 'torch': torch.get_rng_state()},
    })


def training_log_path(args):
    return Path(args.state).with_suffix('.progress.log')


def append_training_log(args, message):
    timestamp = datetime.now().astimezone().isoformat(timespec='seconds')
    with training_log_path(args).open('a', encoding='utf-8') as log:
        log.write(f"[{timestamp}] {message}\n")


def log_training_snapshot(args, progress, sample_count, *, event):
    valid = progress.get('valid_games', 0)
    reported = progress.get('reported_games', valid)
    append_training_log(args, f"{event}，当前冠军第 {progress['generation']} 代，"
                         f"累计 {reported} 局（有效 {valid} 局），当前样本 {sample_count} 条")


def store_game_samples(args, state, examples, *, phase, before_save=None):
    state.progress['reported_games'] = state.progress.get(
        'reported_games', state.progress.get('valid_games', 0)) + 1
    state.buffer.extend(examples)
    if examples:
        state.progress['valid_games'] = state.progress.get('valid_games', 0) + 1
        if before_save is not None:
            before_save()
    # 经验池存档有几百 MB，每盘都整份重写会拖住主进程；默认至少隔 save_seconds 秒才写一次。
    # 每轮结束、Ctrl+C 停止时照常保存。save_seconds=0 恢复每盘保存。
    interval = getattr(args, 'save_seconds', 0)
    now = monotonic()
    if not interval or now - getattr(args, '_last_state_save', float('-inf')) >= interval:
        save_training_state(args, state)
        args._last_state_save = now
    added = min(len(examples), state.buffer.maxlen)
    append_training_log(args, f"第 {state.progress['reported_games']} 局完成（{phase}），"
                         f"新增样本 {added} 条，当前样本 {len(state.buffer)} 条，"
                         f"当前冠军第 {state.progress['generation']} 代"
                         f"（累计有效 {state.progress.get('valid_games', 0)} 局）")
    print(f"第 {state.progress['reported_games']} 盘，新增 {added} 条样本，"
          f"总样本数 {len(state.buffer)} 条。", flush=True)


def clear_training_pool(args):
    """显式清池：备份模型与状态，保留冠军及兼容的候选权重。"""
    existing = load_checkpoint(args.state)
    compatible = compatible_training_checkpoint(existing)
    backups = [backup_file(args.model, '.before-pool-reset'), backup_file(args.state, '.before-pool-reset')]
    if existing is not None and not compatible:
        fresh_args = copy.copy(args)
        fresh_args.state = args.state + '.fresh'
        if os.path.exists(fresh_args.state):
            raise ValueError('临时状态路径已存在，请检查：' + fresh_args.state)
        state = load_training_state(fresh_args)
    else:
        state = load_training_state(args)
    removed = len(state.buffer) if compatible else len((load_checkpoint(args.model) or {}).get('replay_buffer', []))
    state.buffer.clear()
    state.optimizer = torch.optim.Adam(state.candidate.parameters(), lr=args.learning_rate)
    state.progress['buffer_resets'] += 1
    save_training_state(args, state)
    publish_champion(args.model, state.champion, state.progress['generation'])
    print('经验池已清空', flush=True)
    for path in backups:
        if path:
            print('备份：' + path, flush=True)
    return state


def self_play_policy(root, legal, best_move, allow_pass=True, *, include_probes=True):
    counts = torch.zeros(ACTIONS)
    board = getattr(root, 'board', None)
    candidates = root_moves(board, board.cleanup_moves() if getattr(board, 'cleanup_mode', False)
                            else None) if board is not None else legal
    candidates = [move for move in candidates if allow_pass or move is not PASS]
    allowed = set(candidates)
    probe_weight = LOCAL_PROBE_PLAY_WEIGHT if include_probes else 0
    for move, child in root.children.items():
        if move in allowed:
            counts[action_index(move)] = child.visits - (1 - probe_weight) * getattr(child, 'probe_visits', 0)
    if not counts.sum():
        for move in candidates:
            counts[action_index(move)] = 1
    if not counts.sum():
        raise ValueError('没有可用于自弈的合法着法')
    return counts / counts.sum()


def search_sample_quality(root, pi):
    support = pi > 0
    count = int(support.sum())
    if not count or root.priors is None:
        return 1.0
    active = pi[support]
    confidence = 1.0 if count == 1 else 1.0 + float((active * active.log()).sum()) / math.log(count)
    prior = torch.zeros_like(pi)
    for move, probability in root.priors.items():
        prior[action_index(move)] = probability
    prior[~support] = 0
    if not prior.sum():
        return 1.0
    prior /= prior.sum()
    disagreement = 0.5 * (pi - prior).abs().sum().item()
    return 1 + 4 * max(0.0, min(1.0, confidence)) * disagreement


def search_training_target(root, legal, best_move, *, teach_policy, play_policy=None):
    target = play_policy
    if target is None or getattr(root, 'probe_visits', 0):
        target = self_play_policy(root, legal, best_move, include_probes=False)
    policy_weight = float(teach_policy and not getattr(root, 'provisional_tactics', ()))
    quality = search_sample_quality(root, target) if policy_weight else 1.0
    return target, quality, policy_weight


def replay_sampling_weights(samples, ratio):
    total = sum(item[5] for item in samples)
    return list(accumulate((1 - ratio) + ratio * item[5] * len(samples) / total for item in samples))


def sample_self_play_move(pi, move_count):
    temperature = 1.0 if move_count < 12 else 0.5 if move_count < 20 else 0.25 if move_count < 30 else 0.0
    if not temperature:
        return int(pi.argmax())
    return int(torch.multinomial(pi.pow(1 / temperature), 1))


class SelfPlayCancelled(RuntimeError):
    """停止中的未完成棋局不产生训练标签。"""


def self_play(evaluator, args, cancel=None, *, on_move=None):
    board, records = GoBoard(), []
    moves = []
    ai = MCTS(evaluator=evaluator, heuristics=getattr(args, 'search_heuristics', True))
    shallow_rng = random.Random(random.getrandbits(63))
    while not board.is_game_over() and (not args.max_moves or board.move_count < args.max_moves):
        if cancel is not None and cancel.is_set():
            raise SelfPlayCancelled('自我对弈已取消')
        deep = random.random() < args.deep_probability
        simulations = args.deep_simulations if deep else args.shallow_simulations
        state, legal = encode(board)
        best, root = ai.get_best_move(board, simulations=simulations, return_root=True,
                                    root_noise=args.root_noise if deep else 0.0, cancel=cancel)
        if root is None:
            raise SelfPlayCancelled('自我对弈搜索已取消')
        pi = self_play_policy(root, legal, best)
        if deep or shallow_rng.random() < args.shallow_sample_probability:
            target, quality, policy_weight = search_training_target(
                root, legal, best, teach_policy=deep and not getattr(args, 'bootstrap', False), play_policy=pi)
            records.append((state, target, board.current_player,
                            [action_index(move) for move in legal],
                            quality, policy_weight))
        index = sample_self_play_move(pi, board.move_count)
        moves.append(index)
        board.play(PASS if index == 81 else divmod(index, SIZE))
        if on_move is not None:
            on_move(board.move_count)
    record_game(args, 'selfplay', moves, board)
    return label_game(board, records)


def label_game(board, records):
    if not board.is_game_over():
        return []
    black, white, winner = board.score_game()
    owners = board.final_ownership()
    return [(state, pi, 0.0 if not winner else 1.0 if player == winner else -1.0,
             (black - white) * (1 if player == BLACK else -1), legal, quality,
            torch.tensor([0.5 if owner == 0 else float(owner == player) for owner in owners]).reshape(SIZE, SIZE), policy_weight)
            for state, pi, player, legal, quality, policy_weight in records]


def record_game(args, phase, moves, board, candidate_color=None):
    directory = getattr(args, 'round_dir', None)
    if directory is None:
        return
    result = '?'
    if board.is_game_over():
        black, white, winner = board.score_game()
        result = ('B+' if winner == BLACK else 'W+') + str(abs(black-white)) if winner else '0'
    champion = f"champion-{args.champion_generation}"
    candidate = 'candidate-' + Path(directory).name
    black_name = candidate if candidate_color == BLACK else champion
    white_name = candidate if candidate_color == WHITE else champion
    sgf = (f'(;GM[1]FF[4]CA[UTF-8]SZ[9]KM[{board.komi}]RU[{RULES["id"]}]'
           f'PB[{black_name}]PW[{white_name}]RE[{result}]')
    for turn, index in enumerate(moves):
        row, col = divmod(index, SIZE)
        point = '' if index == 81 else chr(97 + col) + chr(97 + row)
        sgf += f';{"BW"[turn % 2]}[{point}]'
    path = Path(directory) / f'{phase}-{uuid.uuid4().hex}.sgf'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(sgf + ')', encoding='utf-8')
    temporary.replace(path)


@dataclass
class SelfPlayResult:
    number: int
    examples: list
    worker_pid: int


def _seeded_self_play(evaluator, args, seed, cancel=None, *, on_move=None):
    python_rng = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            random.seed(seed)
            torch.manual_seed(seed)
            if on_move is not None:
                return self_play(evaluator, args, cancel=cancel, on_move=on_move)
            return self_play(evaluator, args, cancel=cancel)
    finally:
        random.setstate(python_rng)


_SELF_PLAY_EVALUATOR = _SELF_PLAY_ARGS = _SELF_PLAY_CANCEL = _SELF_PLAY_MOVES = None


def watch_training_parent():
    """调试器强停主程序时，结束为它搜索的工作进程。"""
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def exit_after_parent():
        parent.join()
        os._exit(0)

    threading.Thread(target=exit_after_parent, name='go-training-parent-watch', daemon=True).start()


def _init_self_play_worker(weights, args, cancel, moves=None, inference_clients=None):
    global _SELF_PLAY_EVALUATOR, _SELF_PLAY_ARGS, _SELF_PLAY_CANCEL, _SELF_PLAY_MOVES
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # 由主进程统一处理Ctrl+C。
    watch_training_parent()
    torch.set_num_threads(1)
    if inference_clients is None:
        network = new_network()
        network.load_state_dict(torch.load(io.BytesIO(weights), map_location='cpu', weights_only=True))
        _SELF_PLAY_EVALUATOR = Evaluator(network, args.search_device)
    else:
        _SELF_PLAY_EVALUATOR = Evaluator(None, 'xpu', inference=inference_clients.claim().for_model(0))
    _SELF_PLAY_ARGS, _SELF_PLAY_CANCEL = args, cancel
    _SELF_PLAY_MOVES = moves


def self_play_game_args(args, number):
    """仅空池前几盘预热，低预算样本只教评价头。"""
    if number > getattr(args, 'bootstrap_games_this_round', 0):
        return args
    warm = copy.copy(args)
    warm.bootstrap = True
    warm.shallow_simulations = min(args.shallow_simulations, 64)
    warm.deep_simulations = min(args.deep_simulations, 160)
    return warm


def _run_self_play_game(task):
    number, seed = task

    def on_move(count):
        _SELF_PLAY_MOVES[number - 1] = count

    track = _SELF_PLAY_MOVES is not None
    if track:
        on_move(0)
    examples = _seeded_self_play(_SELF_PLAY_EVALUATOR, self_play_game_args(_SELF_PLAY_ARGS, number), seed, _SELF_PLAY_CANCEL,
                                 on_move=on_move if track else None)
    # 字节传输使主进程持有独立张量，避免子进程退出后共享张量失效。
    payload = io.BytesIO()
    torch.save(examples, payload)
    return number, os.getpid(), payload.getvalue()


def write_run_status(path, stage, **details):
    """后台运行状态单独落盘，不占用训练终端。"""
    temporary = path.with_suffix('.tmp')
    try:
        if path.exists():
            try:
                previous = json.loads(path.read_text(encoding='utf-8'))
                for name in ('total_updates', 'total_samples', 'valid_games'):
                    if name in previous:
                        details.setdefault(name, previous[name])
            except (ValueError, OSError):
                pass
        temporary.write_text(json.dumps(dict(stage=stage, pid=os.getpid(), updated_at=time(),
                                             **details)), encoding='utf-8')
        temporary.replace(path)
    except OSError:
        # 状态文件偶尔被外部读取锁住时，继续训练，下次再写。
        pass


class SelfPlayStatus:
    """主进程低频汇总真实落子数，避免每手输出。"""
    def __init__(self, moves, status_path=None):
        self.moves = moves
        self.status_path = status_path
        self.next_report = monotonic() + FIRST_PROGRESS_SECONDS

    def report(self):
        now = monotonic()
        if now < self.next_report:
            return
        snapshot = list(self.moves)
        finished = snapshot.count(-2)
        active = [count for count in snapshot if count >= 0]
        if self.status_path is not None:
            write_run_status(self.status_path, 'selfplay', completed_games=finished,
                             planned_games=len(snapshot), active_games=len(active),
                             max_completed_moves=max(active, default=0))
        elif active:
            print(f"自弈进行中，已结束 {finished}/{len(snapshot)} 盘，"
                  f"{len(active)} 盘在下，最远落完 {max(active)} 手。"
                  "正常终局后样本入池。", flush=True)
        elif finished < len(snapshot):
            print(f"自弈已结束 {finished}/{len(snapshot)} 盘，正在准备下一批对局。", flush=True)
        self.next_report = now + PROGRESS_SECONDS

    def finish(self, number):
        self.moves[number - 1] = -2
        if self.status_path is not None:
            self.next_report = 0
            self.report()
        else:
            self.next_report = monotonic() + PROGRESS_SECONDS


def _collect_self_play_results(futures, status=None):
    pending = set(futures)
    while pending:
        ready, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
        if status is not None and not ready:
            status.report()
        for future in ready:
            number, pid, payload = future.result()  # 进程异常立即上报，不无限等待丢失的棋局。
            examples = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
            if status is not None:
                status.finish(number)
            yield SelfPlayResult(number, examples, pid)


@contextmanager
def self_play_round(champion, args, *, show_progress=False, status_path=None):
    """每轮固定同一冠军，按棋局并行；只有主进程收集、更新和保存模型。"""
    workers = min(args.self_play_workers, args.games)
    tasks = [(number + 1, random.getrandbits(63)) for number in range(args.games)]
    track_progress = show_progress or status_path is not None
    if workers == 1:
        evaluator = Evaluator(champion, args.search_device)
        status = SelfPlayStatus([-1] * args.games, status_path) if track_progress else None

        def serial_games():
            for number, seed in tasks:
                def on_move(count):
                    status.moves[number - 1] = count
                    status.report()

                if status is not None:
                    on_move(0)
                examples = _seeded_self_play(evaluator, self_play_game_args(args, number), seed,
                                             on_move=on_move if status is not None else None)
                if status is not None:
                    status.finish(number)
                yield SelfPlayResult(number, examples, os.getpid())

        yield serial_games()
        return
    context = multiprocessing.get_context('spawn')
    cancel = context.Event()
    moves = context.Array('i', [-1] * args.games, lock=False) if track_progress else None
    status = SelfPlayStatus(moves, status_path) if moves is not None else None
    with parallel_search_inference((champion,), args, context, workers, cancel) as (weights, clients):
        executor = ProcessPoolExecutor(max_workers=workers, mp_context=context,
                                    initializer=_init_self_play_worker,
                                    initargs=(weights, args, cancel, moves, clients))
        try:
            futures = []
            for task in tasks:
                futures.append(executor.submit(_run_self_play_game, task))
                if status is not None:
                    status.report()
            yield _collect_self_play_results(futures, status)
        finally:
            cancel.set()
            executor.shutdown(wait=True, cancel_futures=True)


@contextmanager
def parallel_search_inference(networks, args, context, workers, cancel):
    device = search_device() if args.search_device == 'auto' else args.search_device
    if device == 'xpu':
        with BatchedInference(networks, device, context, workers, cancel,
                              batch_size=args.xpu_batch_size, wait_ms=args.xpu_batch_wait_ms) as server:
            yield None, server.clients
    else:
        payload = io.BytesIO()
        states = tuple(network.state_dict() for network in networks)
        torch.save(states[0] if len(states) == 1 else states, payload)
        yield payload.getvalue(), None


def augment_example(item, rotation=None, flip=None):
    rotation = random.randrange(4) if rotation is None else rotation
    flip = random.choice((False, True)) if flip is None else flip

    def spatial(tensor):
        return transform_board_tensor(tensor, rotation, flip)

    state, pi, value, score, legal, quality, ownership = item[:7]
    policy = torch.cat((spatial(pi[:-1].reshape(SIZE, SIZE)).flatten(), pi[-1:]))
    mask = torch.zeros(ACTIONS, dtype=torch.bool)
    mask[legal] = True
    mask = torch.cat((spatial(mask[:-1].reshape(SIZE, SIZE)).flatten(), mask[-1:]))
    return (spatial(state), policy, value, score, mask.nonzero().flatten().tolist(), quality,
            spatial(ownership), policy_sample_weight(item))


def training_sample_groups(samples, ratio):
    """深浅混合时保留至少一半批次给深搜，避免浅样本挤掉策略训练。"""
    deep = [item for item in samples if policy_sample_weight(item) > 0]
    shallow = [item for item in samples if policy_sample_weight(item) == 0]
    return [(group, replay_sampling_weights(group, ratio)) for group in (deep, shallow) if group]


def sample_training_batch(groups, batch_size):
    if len(groups) == 1:
        samples, weights = groups[0]
        return random.choices(samples, cum_weights=weights, k=batch_size)
    return (random.choices(groups[0][0], cum_weights=groups[0][1], k=(batch_size + 1) // 2) +
            random.choices(groups[1][0], cum_weights=groups[1][1], k=batch_size // 2))


def policy_training_loss(logits, batch):
    mask = torch.zeros_like(logits, dtype=torch.bool)
    for row, item in enumerate(batch):
        mask[row, item[4]] = True
    log_probs = F.log_softmax(logits.masked_fill(~mask, -1e9), dim=1)
    weights = logits.new_tensor([policy_sample_weight(item) for item in batch])
    per_sample = -(torch.stack([item[1] for item in batch]).to(logits.device) * log_probs).sum(1)
    return (per_sample * weights).sum() / weights.sum().clamp_min(1.0)


def passes_promotion(wins, games, invalid=0):
    if games <= 0 or invalid:
        return False
    if games == DEFAULT_GATE_GAMES // 2:
        return wins >= DEFAULT_GATE_WINS_PER_COLOR
    return wins * 100 > 55 * games


@dataclass
class GatePairResult:
    number: int
    wins: int
    completed: int
    invalid: bool
    worker_pid: int
    black_wins: int = 0
    samples: bytes = b''


def _play_gate_pair(evaluators, args, number, seed, cancel=None):
    """一对棋局共用开局与冻结模型；不因完成顺序选择性剔除失败对局。"""
    rng, opening = random.Random(seed), GoBoard()
    opening_moves = []
    for _ in range(4):
        ordinary = [move for move in opening.legal_moves() if move is not PASS]
        move = rng.choice(ordinary)
        opening.play(move)
        opening_moves.append(action_index(move))
    wins = completed = 0
    black_wins = 0
    game_samples = []
    collect = getattr(args, 'round_dir', None) is not None
    for candidate_color in (BLACK, WHITE):
        moves, records = opening_moves.copy(), []
        board = opening.clone()
        searches = [MCTS(simulations=args.gate_simulations, evaluator=e,
                         heuristics=getattr(args, 'search_heuristics', True)) for e in evaluators]
        while not board.is_game_over() and (not args.max_moves or board.move_count < args.max_moves):
            if cancel is not None and cancel.is_set():
                raise SelfPlayCancelled('晋级测试已取消')
            index = 0 if board.current_player == candidate_color else 1
            options = {'cancel': cancel} if cancel is not None else {}
            if collect:
                move, root = searches[index].get_best_move(board, return_root=True, **options)
                if root is None:
                    raise SelfPlayCancelled('晋级搜索已取消')
                features, legal = encode(board)
                pi, quality, policy_weight = search_training_target(root, legal, move, teach_policy=True)
                records.append((features, pi, board.current_player, [action_index(m) for m in legal],
                                quality, policy_weight))
            else:
                move = searches[index].get_best_move(board, **options)
            moves.append(action_index(move))
            if cancel is not None and cancel.is_set():
                raise SelfPlayCancelled('晋级测试已取消')
            board.play(move)
        record_game(args, 'gate', moves, board, candidate_color)
        if collect:
            game_samples.append(label_game(board, records))
        if not board.is_game_over():
            continue
        _, _, winner = board.score_game()
        wins += winner == candidate_color
        black_wins += candidate_color == BLACK and winner == BLACK
        completed += 1
    payload = io.BytesIO()
    if game_samples:
        torch.save(game_samples, payload)
    return GatePairResult(number, wins, completed, completed != 2, os.getpid(), black_wins, payload.getvalue())


_GATE_EVALUATORS = _GATE_ARGS = _GATE_CANCEL = None


def _init_gate_worker(weights, args, cancel, inference_clients=None):
    global _GATE_EVALUATORS, _GATE_ARGS, _GATE_CANCEL
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    watch_training_parent()
    torch.set_num_threads(1)
    if inference_clients is None:
        models = torch.load(io.BytesIO(weights), map_location='cpu', weights_only=True)
        networks = new_network(), new_network()
        for network, state in zip(networks, models):
            network.load_state_dict(state)
        _GATE_EVALUATORS = tuple(Evaluator(network, args.search_device) for network in networks)
    else:
        client = inference_clients.claim()
        _GATE_EVALUATORS = tuple(Evaluator(None, 'xpu', inference=client.for_model(i)) for i in range(2))
    _GATE_ARGS, _GATE_CANCEL = args, cancel


def _run_gate_pair(task):
    number, seed = task
    return _play_gate_pair(_GATE_EVALUATORS, _GATE_ARGS, number, seed, _GATE_CANCEL)


@contextmanager
def gate_pairs(candidate, champion, args):
    tasks = [(number + 1, random.getrandbits(63)) for number in range(args.gate_games // 2)]
    workers = min(args.gate_workers, len(tasks))
    if workers == 1:
        evaluators = Evaluator(candidate, args.search_device), Evaluator(champion, args.search_device)
        yield (_play_gate_pair(evaluators, args, number, seed) for number, seed in tasks)
        return
    context = multiprocessing.get_context('spawn')
    cancel = context.Event()
    with parallel_search_inference((candidate, champion), args, context, workers, cancel) as (weights, clients):
        executor = ProcessPoolExecutor(max_workers=workers, mp_context=context,
                                    initializer=_init_gate_worker,
                                    initargs=(weights, args, cancel, clients))
        try:
            futures = [executor.submit(_run_gate_pair, task) for task in tasks]

            def results():
                pending = set(futures)
                while pending:
                    ready, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                    for future in ready:
                        yield future.result()
            yield results()
        finally:
            cancel.set()
            executor.shutdown(wait=True, cancel_futures=True)


def evaluate_candidate(candidate, champion, args, replay=None, *, on_game=None):
    wins = completed = black_wins = 0
    with gate_pairs(candidate, champion, args) as results:
        for result in results:
            wins += result.wins
            completed += result.completed
            black_wins += result.black_wins
            if result.samples and (replay is not None or on_game is not None):
                games = torch.load(io.BytesIO(result.samples), map_location='cpu', weights_only=True)
                for examples in games:
                    if replay is not None:
                        replay.extend(examples)
                    if on_game is not None:
                        on_game(examples)
    rate = wins / args.gate_games
    pairs = args.gate_games // 2
    white_wins = wins - black_wins
    args.gate_stats = dict(black_wins=black_wins, white_wins=white_wins, games_per_color=pairs,
                           black_rate=black_wins / pairs, white_rate=white_wins / pairs,
                           truncated=args.gate_games - completed)
    return (completed == args.gate_games and passes_promotion(min(black_wins, white_wins), pairs)), rate


def update_candidate(args, state, steps):
    """批量学习使用可用GPU，主存档中的候选和Adam状态保持CPU兼容。"""
    if not steps:
        return dict(policy=0.0, value=0.0, score=0.0, ownership=0.0)
    device = search_device() if args.training_device == 'auto' else args.training_device
    if device == 'cpu':
        return _update_candidate(args, state, steps)
    network = copy.deepcopy(state.candidate).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=args.learning_rate)
    optimizer.load_state_dict(state.optimizer.state_dict())
    accelerated = TrainingState(network, state.champion, optimizer, state.buffer, state.progress)
    try:
        return _update_candidate(args, accelerated, steps)
    finally:
        # 中断时也保留已完成的更新；load_state_dict按CPU参数迁移Adam动量。
        state.candidate.load_state_dict(network.cpu().state_dict())
        state.optimizer.load_state_dict(optimizer.state_dict())


def _update_candidate(args, state, steps):
    """从当前经验池更新候选，返回各项损失之和。"""
    network = state.candidate.train()
    device = next(network.parameters()).device
    samples = list(state.buffer)
    groups = training_sample_groups(samples, args.quality_ratio)
    loss_totals = dict(policy=0.0, value=0.0, score=0.0, ownership=0.0)
    for _ in range(steps):
        batch = sample_training_batch(groups, min(len(samples), args.batch_size))
        batch = [augment_example(item) for item in batch]
        states = torch.stack([item[0] for item in batch]).to(device)
        logits, values, scores, ownership = network(states)
        policy_loss = policy_training_loss(logits, batch)
        value_loss = F.mse_loss(values, torch.tensor([item[2] for item in batch], device=device))
        score_loss = F.mse_loss(scores, torch.tensor([item[3] for item in batch], device=device))
        ownership_loss = F.binary_cross_entropy_with_logits(ownership, torch.stack([item[6] for item in batch]).to(device))
        l2 = sum(parameter.square().sum() for parameter in network.parameters())
        loss = policy_loss + value_loss + args.score_weight * score_loss + args.ownership_weight * ownership_loss + args.l2 * l2
        state.optimizer.zero_grad()
        loss.backward()
        for name, term in zip(loss_totals, (policy_loss, value_loss, score_loss, ownership_loss)):
            loss_totals[name] += term.detach().item()
        nn.utils.clip_grad_norm_(network.parameters(), 5.0)
        state.optimizer.step()
        state.progress['total_updates'] += 1
    return loss_totals


def train(args):
    state = load_training_state(args)
    archive = Path(args.state).with_suffix('.history')
    device = search_device() if args.search_device == 'auto' else args.search_device
    log_training_snapshot(args, state.progress, len(state.buffer),
                          event='续训起点' if state.buffer or state.progress.get('reported_games') else '训练起点')

    def add_samples(examples):
        nonlocal fresh_samples
        fresh_samples += len(examples)
        store_game_samples(args, state, examples, phase='晋级赛')

    print(f"训练已启动，经验池 {len(state.buffer)} 条，累计参数更新 "
          f"{state.progress['total_updates']} 次。首盘终局后开始本轮参数更新。"
          "在训练终端按 Ctrl+C 可保存并停止。", flush=True)
    rounds, empty_games = 0, 0
    status_path = None
    fresh_samples = 0  # 上次参数更新以来新入池的样本数（含晋级赛样本），用来按复用倍数定更新次数

    def planned_steps(early):
        if args.steps:
            return args.steps
        return max(early, math.ceil(args.sample_reuse * fresh_samples / args.batch_size))
    try:
        while args.iterations is None or rounds < args.iterations:
            iteration = state.progress['completed_iterations'] + 1
            args.champion_generation = state.progress['generation']
            args.bootstrap_games_this_round = min(args.bootstrap_games, args.games) if not state.buffer else 0
            early_updates = 0
            loss_totals = dict(policy=0.0, value=0.0, score=0.0, ownership=0.0)

            def learn_first_game():
                nonlocal early_updates, loss_totals
                if early_updates == 0:
                    early_updates = min(3, args.steps or 3)
                    loss_totals = update_candidate(args, state, early_updates)

            def add_selfplay_samples(examples):
                nonlocal fresh_samples
                fresh_samples += len(examples)
                store_game_samples(args, state, examples, phase='自弈', before_save=learn_first_game)

            directory = archive / f'round-{iteration:06d}-{uuid.uuid4().hex[:12]}'
            directory.mkdir(parents=True)
            args.round_dir = str(directory)
            status_path = directory / 'status.json'
            config = {name: getattr(args, name) for name in (
                'deep_simulations', 'shallow_simulations', 'deep_probability', 'max_moves',
                'shallow_sample_probability', 'games', 'gate_games', 'gate_simulations',
                'learning_rate', 'steps', 'sample_reuse', 'batch_size', 'root_noise',
                'search_heuristics', 'bootstrap_games_this_round')}
            config.update(bootstrap_shallow_simulations=64, bootstrap_deep_simulations=160)
            config.update(rules=RULES, width=WIDTH, search_device=device,
                          training_device=search_device() if args.training_device == 'auto' else args.training_device,
                          xpu_batch_size=args.xpu_batch_size, xpu_batch_wait_ms=args.xpu_batch_wait_ms,
                          self_play_workers=min(args.self_play_workers, args.games),
                          gate_workers=min(args.gate_workers, args.gate_games // 2),
                          champion_generation=args.champion_generation)
            (directory / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
            atomic_save(directory / 'champion.pt', {'model': state.champion.state_dict(),
                        'generation': args.champion_generation, 'rules': dict(RULES)})
            write_run_status(status_path, 'selfplay', completed_games=0, planned_games=args.games,
                             active_games=0, max_completed_moves=0)
            with self_play_round(state.champion, args, status_path=status_path) as games:
                for result in games:
                    examples = result.examples
                    state.progress['total_games'] += 1
                    add_selfplay_samples(examples)
                    write_run_status(status_path, 'selfplay', total_updates=state.progress['total_updates'],
                                     total_samples=len(state.buffer), valid_games=state.progress.get('valid_games', 0))
                    empty_games = 0 if examples else empty_games + 1
                    if empty_games >= 10:
                        raise RuntimeError('连续10盘无有效终局样本，请重新检查')
            if state.buffer:
                steps = planned_steps(early_updates)
                write_run_status(status_path, 'learning', planned_updates=steps)
                remaining = update_candidate(args, state, steps - early_updates)
                fresh_samples = 0
                for name in loss_totals:
                    loss_totals[name] += remaining[name]
                save_training_state(args, state)
                atomic_save(directory / 'candidate.pt', {'model': state.candidate.state_dict(),
                            'rules': dict(RULES), 'iteration': iteration})
                if args.gate_games:
                    write_run_status(status_path, 'gate', planned_games=args.gate_games)
                    accepted, rate = evaluate_candidate(state.candidate, state.champion, args, on_game=add_samples)
                else:
                    # 不设晋级赛：每轮直接用最新候选自弈（AlphaZero 做法），省下的算力全部给自弈。
                    accepted, rate = True, None
                    args.gate_stats = {}
                metrics = dict(iteration=iteration, parent_generation=args.champion_generation,
                               promoted=accepted, overall_rate=rate, updates=state.progress['total_updates'],
                               mean_training_losses={k: v / max(1, steps) for k, v in loss_totals.items()},
                               **getattr(args, 'gate_stats', {}))
                (directory / 'evaluation.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
                state.progress['last_gate_win_rate'] = rate
                state.progress['last_gate_by_color'] = dict(getattr(args, 'gate_stats', {}))
                if accepted:
                    state.champion.load_state_dict(state.candidate.state_dict())
                    state.progress['generation'] += 1
                    state.progress['promoted'] += 1
                else:
                    state.progress['rejected'] += 1
                state.progress['completed_iterations'] += 1
                save_training_state(args, state)
                if accepted:
                    publish_promoted_champion(args.model, state.champion, state.progress['generation'])
                verdict = ('已晋级' if accepted else '未晋级') if args.gate_games else '已采用（未设晋级赛）'
                append_training_log(args, f"晋级赛结束，{verdict}，当前冠军第 {state.progress['generation']} 代，"
                                     f"当前样本 {len(state.buffer)} 条")
                print(f"晋级赛结束，冠军第 {state.progress['generation']} 代，"
                      f"{verdict}。", flush=True)
            else:
                state.progress['completed_iterations'] += 1
                save_training_state(args, state)
            write_run_status(status_path, 'completed', champion_generation=state.progress['generation'])
            rounds += 1
    except KeyboardInterrupt:
        save_training_state(args, state)
        log_training_snapshot(args, state.progress, len(state.buffer), event='已停止并保存')
        if status_path is not None:
            write_run_status(status_path, 'stopped', total_samples=len(state.buffer),
                             total_updates=state.progress['total_updates'],
                             valid_games=state.progress.get('valid_games', 0))
        print(f"训练已停止，已保存 {len(state.buffer)} 条样本和 "
              f"{state.progress['total_updates']} 次累计参数更新。", flush=True)
        raise
    except Exception as error:
        if status_path is not None:
            write_run_status(status_path, 'failed', error=str(error))
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='围棋AI训练')
    parser.add_argument('command', nargs='?', choices=('train', 'clear-buffer'), default='train')
    parser.add_argument('--model', default=MODEL_PATH)
    parser.add_argument('--state', help='候选/优化器/经验池存档')
    parser.add_argument('--iterations', type=int, default=None)
    parser.add_argument('--games', type=int, default=200)
    parser.add_argument('--self-play-workers', type=int, default=DEFAULT_SELF_PLAY_WORKERS,
                        help='并行自弈进程数，默认使用可用CPU数量，最多16个；1为串行')
    parser.add_argument('--deep-simulations', type=int, default=400)
    parser.add_argument('--shallow-simulations', '--simulations', dest='shallow_simulations', type=int, default=80)
    parser.add_argument('--deep-probability', type=float, default=0.25)
    parser.add_argument('--shallow-sample-probability', type=float, default=0.5,
                        help='浅搜回合入池概率，默认0.5；仅训练价值/目差/归属，不训练策略')
    parser.add_argument('--root-noise', type=float, default=0.25)
    parser.add_argument('--max-moves', type=int, default=130, help='自弈及晋级赛手数上限，0 表示一直下到双 PASS')
    parser.add_argument('--bootstrap-games', type=int, default=2,
                        help='经验池为空时前几盘以64/160次模拟预热，只训练评价头；0关闭')
    parser.add_argument('--steps', type=int, default=None,
                        help='每轮参数更新次数；不填则按 --sample-reuse 由本轮新样本数自动算')
    parser.add_argument('--sample-reuse', type=float, default=4.0,
                        help='每条新样本平均被训练的次数，默认4；每轮更新次数=复用倍数×新样本数÷批大小')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--buffer-size', type=int, default=1_000_000)
    parser.add_argument('--quality-ratio', type=float, default=0.25)
    parser.add_argument('--learning-rate', type=float, default=0.0003)
    parser.add_argument('--score-weight', type=float, default=0.001)
    parser.add_argument('--ownership-weight', type=float, default=1.0)
    parser.add_argument('--l2', type=float, default=1e-5)
    parser.add_argument('--gate-games', type=int, default=0,
                        help='晋级赛盘数，默认0=不设晋级赛、每轮直接采用候选；要设请至少200盘')
    parser.add_argument('--gate-simulations', type=int, default=1200)
    parser.add_argument('--gate-workers', type=int, default=DEFAULT_SELF_PLAY_WORKERS,
                        help='晋级测试并行进程数，每个任务包含同开局交换黑白的两盘')
    parser.add_argument('--search-heuristics', action='store_true',
                        help='自弈和晋级赛也启用征子/角部战斗等手工加分；默认关闭，用纯 PUCT 产生训练目标')
    parser.add_argument('--search-device', choices=('cpu', 'xpu', 'cuda', 'auto'), default='cpu',
                        help='自弈及晋级赛的网络推理设备，Intel XPU 上跨棋局组批')
    parser.add_argument('--xpu-batch-size', type=int, default=16, help='XPU 单次推理的最大局面数')
    parser.add_argument('--xpu-batch-wait-ms', type=float, default=2.0, help='XPU 收集同一批请求的最长等待时间（毫秒）')
    parser.add_argument('--training-device', choices=('cpu', 'xpu', 'cuda', 'auto'), default='auto',
                        help='批量参数更新的设备，默认自动使用CUDA或Intel XPU，否则CPU')
    parser.add_argument('--save-seconds', type=float, default=300,
                        help='自弈中途保存训练存档的最短间隔（秒），默认300；0=每盘都保存')
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args(argv)
    if args.xpu_batch_size < 1 or not math.isfinite(args.xpu_batch_wait_ms) or args.xpu_batch_wait_ms < 0:
        parser.error('XPU 批大小须为正整数，等待时间须为非负有限数')
    args.model = os.path.abspath(args.model)
    if args.state is None:
        name = 'go_training_state.pt' if os.path.basename(args.model) == 'go_model.pt' else os.path.splitext(os.path.basename(args.model))[0] + '.training.pt'
        args.state = os.path.join(os.path.dirname(args.model), name)
    args.state = os.path.abspath(args.state)
    if os.path.normcase(args.model) == os.path.normcase(old_champion_path(args.model)):
        parser.error('当前冠军--model不能使用旧冠军备份名Go_old_best_model.pt')
    if os.path.normcase(args.state) == os.path.normcase(old_champion_path(args.model)):
        parser.error('训练状态--state不能覆盖旧冠军备份Go_old_best_model.pt')
    if os.path.normcase(args.model) == os.path.normcase(args.state):
        parser.error('模型与训练状态必须使用不同文件')
    if os.path.normcase(args.model) == os.path.normcase(training_log_path(args)):
        parser.error('模型与逐局日志必须使用不同文件')
    if args.bootstrap_games < 0:
        parser.error('预热盘数须为非负数')
    if args.max_moves < 0:
        parser.error('手数上限须为非负数')
    if min(args.games, args.self_play_workers, args.deep_simulations, args.shallow_simulations,
        args.batch_size, args.buffer_size, args.gate_simulations, args.gate_workers) < 1:
        parser.error('次数和容量必须为正数')
    if args.steps is not None and args.steps < 1:
        parser.error('更新次数必须为正数')
    if not args.sample_reuse > 0:
        parser.error('样本复用倍数必须为正数')
    if args.gate_games < 0:
        parser.error('晋级局数不能为负数')
    if not args.save_seconds >= 0:
        parser.error('保存间隔不能为负数')
    if args.iterations is not None and args.iterations < 1:
        parser.error('轮数必须为正数')
    if args.gate_games % 2:
        parser.error('晋级局数必须是偶数（0 表示不设晋级赛），以便交换黑白配对')
    if (not 0 < args.deep_probability <= 1 or not 0 <= args.root_noise <= 1 or
            not 0 <= args.quality_ratio <= 1 or not 0 <= args.shallow_sample_probability <= 1):
        parser.error('深搜概率须在(0,1]内，噪声与优先抽样比例须在[0,1]内')
    if args.learning_rate <= 0 or min(args.score_weight, args.ownership_weight, args.l2) < 0:
        parser.error('学习率必须为正数，损失权重不得为负')
    return args


def main():
    args = parse_args()
    try:
        with training_lock(args):
            clear_training_pool(args) if args.command == 'clear-buffer' else train(args)
    except KeyboardInterrupt:
        pass


@contextmanager
def training_lock(args):
    """同一模型或存档只允许一个训练入口写入，进程退出后系统自动释放。"""
    handles = []
    try:
        for target in sorted({str(Path(args.model).resolve()), str(Path(args.state).resolve())}):
            path = Path(target + '.training.lock')
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(path, 'a+b')
            try:
                if not path.stat().st_size:
                    handle.write(b'\0')
                    handle.flush()
                handle.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                handle.close()
                raise RuntimeError(f'模型或存档正在由另一套训练使用，请勿重复启动：{target}') from error
            handles.append(handle)
        yield
    finally:
        for handle in reversed(handles):
            handle.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()

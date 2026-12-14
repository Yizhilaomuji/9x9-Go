"""人机对局棋谱和可重复练习的起始局面。"""
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from uuid import uuid4

from Go_board import BLACK, WHITE, EMPTY, PASS, BOARD_SIZE, KOMI, RULES_ID, GoBoard


HUMAN_GAMES_DIR = Path(__file__).resolve().parent / "human_games"
PRACTICE_POSITIONS_DIR = HUMAN_GAMES_DIR.parent / "practice_positions"
RESUMED = "争议续弈，从原盘面继续。"
_SGF_TOKEN = re.compile(r"\s+|[();]|[A-Za-z]+|\[(?:\\.|[^\\\]])*\]|.", re.DOTALL)


def _header(board):
    return f"(;GM[1]FF[4]CA[UTF-8]SZ[{board.size}]KM[{board.komi:g}]RU[{RULES_ID}]"


def _tree(header, nodes):
    return "\n".join([header, *nodes, ")\n"])


def _write_sgf(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}-{uuid4().hex}.tmp")
    try:
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _color(color):
    return "B" if color == BLACK else "W"


def _coord(move):
    if move is PASS:
        return ""
    row, col = move
    return chr(ord("a") + col) + chr(ord("a") + row)


def _point(text):
    if len(text) != 2 or not all("a" <= letter <= "i" for letter in text):
        raise ValueError(f"9 路棋谱坐标无效：{text}")
    col, row = (ord(letter) - ord("a") for letter in text)
    return row, col


def _setup_points(value):
    corners = value.split(":", 1)
    first_row, first_col = _point(corners[0])
    last_row, last_col = _point(corners[-1])
    if last_row < first_row or last_col < first_col:
        raise ValueError(f"棋谱摆棋区域无效：{value}")
    for row in range(first_row, last_row + 1):
        for col in range(first_col, last_col + 1):
            yield row * BOARD_SIZE + col


def _main_line(content):
    """读取第一局的主线，有分支时沿第一个变化。"""
    tokens = (match[0] for match in _SGF_TOKEN.finditer(content) if not match[0].isspace())
    if next(tokens, None) != "(":
        raise ValueError("这不是有效的 SGF 棋谱")
    nodes = []
    node = key = None
    for token in tokens:
        if token == ")" and nodes:
            return nodes
        if token == ";":
            node = {}
            nodes.append(node)
            key = None
        elif token == "(" and nodes:
            node = None
            key = None
        elif node is not None and token.isascii() and token.isalpha():
            key = token.upper()
        elif key and token.startswith("[") and token.endswith("]"):
            node.setdefault(key, []).append(re.sub(r"\\(\r\n|\n\r|\r|\n)|\\(.)", r"\2", token[1:-1]))
        else:
            raise ValueError("SGF 棋谱格式有误")
    raise ValueError("SGF 棋谱不完整")


@dataclass(frozen=True)
class PracticePosition:
    board: GoBoard
    setup: str = ""
    prefix: tuple[str, ...] = ()

    @classmethod
    def from_setup(cls, grid, next_color, komi=KOMI):
        board = GoBoard(BOARD_SIZE, komi)
        board.grid = list(grid)
        if (len(board.grid) != board.size ** 2 or any(stone not in (EMPTY, BLACK, WHITE) for stone in board.grid)
                or next_color not in (BLACK, WHITE)):
            raise ValueError("摆棋盘面或先手颜色无效")
        if any(not liberties for _, _, liberties in board.groups()):
            raise ValueError("有棋块完全没有气，请调整摆棋后再开始")
        board.current_player = next_color
        board.position_history = frozenset({tuple(board.grid)})
        setup = f"PL[{_color(next_color)}]"
        for color, prop in ((BLACK, "AB"), (WHITE, "AW")):
            points = [_coord(divmod(i, board.size)) for i, stone in enumerate(board.grid) if stone == color]
            if points:
                setup += prop + "".join(f"[{point}]" for point in points)
        return cls(board, setup)

    def save(self, directory=PRACTICE_POSITIONS_DIR):
        content = _tree(f"{_header(self.board)}{self.setup}RE[?]", self.prefix)
        digest = sha256(content.encode("utf-8")).hexdigest()[:16]
        path = Path(directory) / f"position-{self.board.move_count:03d}-{digest}.sgf"
        if not path.is_file():
            _write_sgf(path, content)
        return path


class SgfReplay:
    def __init__(self, path, komi=KOMI):
        nodes = _main_line(Path(path).read_text(encoding="utf-8-sig"))
        root = nodes[0]
        if root.get("GM", ["1"]) != ["1"] or root.get("SZ", ["19"]) not in (["9"], ["9:9"]):
            raise ValueError("请选择 9 路围棋棋谱")
        komi = float(root.get("KM", [komi])[0])
        if not isfinite(komi):
            raise ValueError("棋谱贴目无效")
        grid = [EMPTY] * (BOARD_SIZE * BOARD_SIZE)
        for prop, color in (("AB", BLACK), ("AW", WHITE)):
            for value in root.get(prop, ()):
                for point in _setup_points(value):
                    if grid[point] not in (EMPTY, color):
                        raise ValueError("同一位置摆放了黑白两颗棋子")
                    grid[point] = color
        first = root.get("PL", ["W" if int(root.get("HA", ["0"])[0]) >= 2 else "B"])[0]
        if first not in ("B", "W"):
            raise ValueError("棋谱的行棋方无效")
        if any(grid) or first == "W":
            self.initial = PracticePosition.from_setup(grid, BLACK if first == "B" else WHITE, komi)
        else:
            self.initial = PracticePosition(GoBoard(BOARD_SIZE, komi))
        self.moves = []
        for index, node in enumerate(nodes):
            if index and node.keys() & {"AB", "AW", "AE", "PL"}:
                raise ValueError("请选择只有开头摆棋的棋谱")
            colors = node.keys() & {"B", "W"}
            if not colors:
                continue
            if len(colors) != 1:
                raise ValueError("棋谱中有一手包含多次落子")
            color = colors.pop()
            if len(node[color]) != 1:
                raise ValueError("棋谱中有一手包含多次落子")
            move = node[color][0]
            self.moves.append((color, move, RESUMED in node.get("C", ())))

    def position_at(self, number):
        if not 0 <= number <= len(self.moves):
            raise ValueError("手数超出棋谱范围")
        board = self.initial.board.clone()
        prefix = []
        for color, point, resumed in self.moves[:number]:
            if board.is_game_over():
                board.resume()
                prefix[-1] += f"C[{RESUMED}]"
            try:
                if color != _color(board.current_player):
                    raise ValueError("黑白落子顺序不一致")
                move = PASS if point in ("", "tt") else _point(point)
                board.play(move)
            except ValueError as error:
                raise ValueError(f"第 {board.move_count + 1} 手无法复现：{error}") from error
            prefix.append(f";{color}[{_coord(move)}]")
            if resumed and board.is_game_over():
                board.resume()
                prefix[-1] += f"C[{RESUMED}]"
        return PracticePosition(board, self.initial.setup, tuple(prefix))


class HumanGameRecord:
    def __init__(self, board, human_color, directory=HUMAN_GAMES_DIR, *, position=None):
        self.board = board
        started = datetime.now()
        self.path = Path(directory) / f"human-{started:%Y%m%d-%H%M%S}-{uuid4().hex}.sgf"
        black, white = ("玩家", "AI") if human_color == BLACK else ("AI", "玩家")
        self._header = (
            f"{_header(board)}DT[{started:%Y-%m-%d}]PB[{black}]PW[{white}]"
        )
        self._result = "?"
        self._nodes = []
        if position is not None:
            self._header += position.setup
            self._nodes.extend(position.prefix)
            if board.is_game_over():
                board.resume()
                self._nodes[-1] += f"C[{RESUMED}]"
            self._nodes.append(f";C[从第 {board.move_count} 手后的固定局面开始本次练习。]")

    def play(self, move):
        color = _color(self.board.current_player)
        self.board.play(move)
        self._nodes.append(f";{color}[{_coord(move)}]")
        if self.board.is_game_over():
            black, white, winner = self.board.score_game()
            self._result = "0"
            if winner:
                self._result = f"{_color(winner)}+{abs(black - white):g}"
        self._save()

    def resume(self):
        self.board.resume()
        self._result = "?"
        self._nodes[-1] += f"C[{RESUMED}]"
        self._save()

    def _save(self):
        try:
            _write_sgf(self.path, _tree(f"{self._header}RE[{self._result}]", self._nodes))
        except OSError as error:
            logging.getLogger(__name__).warning("无法保存人机棋谱 %s：%s", self.path, error)

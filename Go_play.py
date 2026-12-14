"""9路围棋桌面界面；规则与查子在go_board，网络搜索在go_search。"""
import argparse
import multiprocessing
import random
import threading
from pathlib import Path

from Go_board import GoBoard, BLACK, WHITE, EMPTY, PASS, BOARD_SIZE, KOMI
from Go_search import ParallelMCTS, SIMULATIONS, EXPLORATION, PARALLEL_WORKERS, simulations_for_move, pass_policy
from Go_sgf import HumanGameRecord, PracticePosition, SgfReplay, PRACTICE_POSITIONS_DIR

GUESS_STONE_MAX = 50
FPS = 30


def practice_dialog(kind, **options):
    try:
        from tkinter import Tk, TclError, filedialog, simpledialog
    except ImportError as error:
        raise ValueError("当前 Python 环境缺少 Tk，无法打开选择窗口") from error
    try:
        root = Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            dialog = filedialog.askopenfilename if kind == "file" else simpledialog.askinteger
            return dialog(parent=root, **options)
        finally:
            root.destroy()
    except TclError as error:
        raise ValueError("无法打开选择窗口") from error


def run_gui(simulations=SIMULATIONS, komi=KOMI, exploration=EXPLORATION, *, workers=PARALLEL_WORKERS, search_device="cpu"):
    try:
        import pygame
    except ImportError as error:
        raise SystemExit("请先安装 pygame：python -m pip install pygame") from error

    pygame.init()
    width, height = 650, 790
    origin_x, origin_y, cell = 77, 104, 62
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("9 路围棋 · MCTS")
    clock = pygame.time.Clock()
    wood, ink, ivory = (210, 166, 99), (35, 32, 29), (248, 245, 235)
    accent, pale = (50, 95, 82), (235, 226, 204)

    font_file = None
    for candidate in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
                    "/System/Library/Fonts/PingFang.ttc",
                    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"):
        try:
            with open(candidate, "rb"):
                font_file = candidate
                break
        except OSError:
            pass
    font = pygame.font.Font(font_file, 20)
    small = pygame.font.Font(font_file, 16)
    title = pygame.font.Font(font_file, 30)

    board = GoBoard(BOARD_SIZE, komi)
    game_record = None
    parallel_ai = ParallelMCTS(exploration, min(workers, simulations), device=search_device)
    player_color = BLACK
    phase = "menu"
    guess_message = ""
    notice = ""
    practice = None
    replay = preview = None
    setup_tool = BLACK
    search = None
    move_path = []  # 上次搜索后双方实际落子，供各搜索进程推进各自的树
    generation = 0
    progress = [0]

    def label(value, color=ink, face=font):
        return face.render(value, True, color)

    def button(rect, caption, active=True):
        mouse = pygame.mouse.get_pos()
        fill = (68, 119, 102) if active and rect.collidepoint(mouse) else accent
        if not active:
            fill = (151, 161, 151)
        pygame.draw.rect(screen, fill, rect, border_radius=10)
        surface = label(caption, ivory)
        screen.blit(surface, surface.get_rect(center=rect.center))

    menu_black = pygame.Rect(204, 335, 242, 49)
    menu_white = pygame.Rect(204, 395, 242, 49)
    menu_guess = pygame.Rect(204, 455, 242, 49)
    menu_replay = pygame.Rect(115, 516, 207, 44)
    menu_setup = pygame.Rect(328, 516, 207, 44)
    guess_odd = pygame.Rect(149, 367, 166, 50)
    guess_even = pygame.Rect(334, 367, 166, 50)
    start_button = pygame.Rect(204, 426, 242, 49)
    pass_button = pygame.Rect(340, 738, 120, 44)
    restart_button = pygame.Rect(475, 738, 135, 44)
    retry_button = pygame.Rect(205, 738, 120, 44)
    practice_buttons = [pygame.Rect(37 + i * 96, 738, 90, 44) for i in range(6)]

    def clear_search():
        nonlocal search, move_path, generation, progress
        if search is not None:
            search[1].set()
            parallel_ai.cancel()
        generation += 1
        search = None
        move_path = []
        progress = [0]

    def show_menu():
        nonlocal board, phase, notice, game_record, practice
        clear_search()
        board = GoBoard(BOARD_SIZE, komi)
        game_record = practice = None
        phase = "menu"
        notice = ""

    def reset(color, position=None):
        nonlocal board, player_color, phase, notice, game_record, practice
        clear_search()
        practice = position
        if position is None:
            board = GoBoard(BOARD_SIZE, komi)
            game_record = HumanGameRecord(board, color)
            notice = "你执黑，先行" if color == BLACK else "你执白，AI 先行"
        else:
            board = position.board.clone()
            game_record = HumanGameRecord(board, color, position=position)
            notice = f"从固定局面开始 · 第 {board.move_count + 1} 手"
        player_color = color
        phase = "game"

    def start_practice(position, human_color):
        position.save()
        reset(human_color, position)

    def show_position(number):
        nonlocal board, preview, notice
        preview = replay.position_at(number)
        board = preview.board
        notice = ""

    def open_replay():
        nonlocal replay, phase, notice
        try:
            path = practice_dialog("file", title="打开实战棋谱或固定局面",
                                   initialdir=str(PRACTICE_POSITIONS_DIR.parent),
                                   filetypes=[("围棋棋谱", "*.sgf")])
            if not path:
                return
            replay = SgfReplay(path, komi)
            fixed = Path(path).resolve().parent == PRACTICE_POSITIONS_DIR
            show_position(len(replay.moves) if fixed else 0)
            phase = "replay"
        except (ValueError, OSError) as error:
            notice = str(error)

    def board_point(pos):
        mx, my = pos
        row = round((my - origin_y) / cell)
        col = round((mx - origin_x) / cell)
        if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
            px, py = origin_x + col * cell, origin_y + row * cell
            if (mx - px) ** 2 + (my - py) ** 2 <= 28 ** 2:
                return row, col
        return None

    def draw_board():
        screen.fill((245, 241, 229))
        ended = phase == "game" and board.is_game_over()
        dead_stones = board.find_dead_stones() if ended else None
        screen.blit(label("9 路围棋", ink, title), (38, 23))
        shown_simulations = (search[3] if search is not None
                            else simulations_for_move(board.move_count, simulations))
        mode = {"setup": "摆棋练习", "replay": "棋谱局面预览"}.get(
            phase, f"MCTS · {shown_simulations} 次模拟 / 手")
        screen.blit(label(mode, accent, small), (376, 34))
        pygame.draw.rect(screen, wood, (34, 71, 582, 582), border_radius=8)
        for i in range(BOARD_SIZE):
            x = origin_x + i * cell
            y = origin_y + i * cell
            pygame.draw.line(screen, ink, (origin_x, y), (origin_x + 8 * cell, y), 2)
            pygame.draw.line(screen, ink, (x, origin_y), (x, origin_y + 8 * cell), 2)
        for r, c in ((2, 2), (2, 6), (4, 4), (6, 2), (6, 6)):
            pygame.draw.circle(screen, ink, (origin_x + c * cell, origin_y + r * cell), 5)
        for row in range(BOARD_SIZE):
            screen.blit(label(str(BOARD_SIZE - row), ink, small), (45, origin_y + row * cell - 10))
        for col, letter in enumerate("ABCDEFGHJ"):
            screen.blit(label(letter, ink, small), (origin_x + col * cell - 5, 620))
        if ended:
            _, _, owners, _, _ = board.score_details(settle_dead=True)
            for point, owner in owners.items():
                if owner:
                    r, c = divmod(point, BOARD_SIZE)
                    color = (64, 75, 68) if owner == BLACK else (250, 250, 240)
                    pygame.draw.circle(screen, color,
                                       (origin_x + c * cell, origin_y + r * cell), 7)
        for point, value in enumerate(board.grid):
            if value == EMPTY:
                continue
            r, c = divmod(point, BOARD_SIZE)
            center = (origin_x + c * cell, origin_y + r * cell)
            pygame.draw.circle(screen, (25, 25, 25) if value == BLACK else ink, center, 27)
            if value == WHITE:
                pygame.draw.circle(screen, ivory, center, 25)
            if board.last_move == (r, c):
                pygame.draw.circle(screen, (196, 63, 47), center, 5)
            if dead_stones is not None and (r, c) in dead_stones[value]:
                # 红叉标出未被提掉、但已从终局分数中扣除的死子。
                pygame.draw.line(screen, (196, 63, 47),
                                (center[0] - 9, center[1] - 9),
                                (center[0] + 9, center[1] + 9), 3)
                pygame.draw.line(screen, (196, 63, 47),
                                (center[0] - 9, center[1] + 9),
                                (center[0] + 9, center[1] - 9), 3)

    def draw_footer():
        pygame.draw.line(screen, pale, (25, 670), (625, 670), 2)
        if board.is_game_over():
            dead_counts = board.dead_stone_counts()
            stones, territory, _, black, white = board.score_details()
            winner = "黑胜" if black > white else "白胜" if white > black else "和棋"
            line1 = f"终局 · {winner}   黑 {black:g} : 白 {white:g}（含贴目 {board.komi:g}）"
            line2 = (f"自动移除 黑{dead_counts[BLACK]} 白{dead_counts[WHITE]}；"
                    "其余按盘面计分，有争议可续弈")
        elif search is not None:
            line1 = f"AI 思考中  {progress[0]}/{search[3]} 次模拟"
            line2 = (f"{len(parallel_ai.processes)} 个 {search_device.upper()} 搜索进程 · "
                    "可随时重开，当前搜索会取消")
        else:
            turn = "你落子" if board.current_player == player_color else "AI 落子"
            line1 = f"你执{'黑' if player_color == BLACK else '白'} · {turn} · 第 {board.move_count + 1} 手"
            line2 = notice or f"提子 黑{board.captures[BLACK]} 白{board.captures[WHITE]}"
        screen.blit(label(line1), (37, 680))
        screen.blit(label(line2, accent, small), (38, 710))
        ended = board.is_game_over()
        button(pass_button, "争议续弈" if ended else "Pass 停着", ended or
            (board.current_player == player_color and not board.is_game_over() and search is None))
        button(restart_button, "重开 / 选边")
        if practice is not None:
            button(retry_button, "重练本题")

    def draw_practice_footer():
        pygame.draw.line(screen, pale, (25, 670), (625, 670), 2)
        if phase == "setup":
            tool = {BLACK: "摆黑子", WHITE: "摆白子", EMPTY: "擦除棋子"}[setup_tool]
            line1 = f"当前工具 · {tool}"
            line2 = "选 AI 执黑或执白，保存此局面并让 AI 先走"
            captions = ("摆黑", "摆白", "擦除", "AI 执黑", "AI 执白", "返回")
        else:
            color = "黑" if board.current_player == BLACK else "白"
            line1 = f"第 {board.move_count} / {len(replay.moves)} 手后 · 轮到{color}"
            line2 = "选定手数后，选择由谁执当前行棋方先走"
            captions = ("上一手", "下一手", "跳手数", "我先走", "AI 先走", "返回")
        screen.blit(label(line1), (37, 680))
        screen.blit(label(notice or line2, accent, small), (38, 710))
        for rect, caption in zip(practice_buttons, captions):
            button(rect, caption)

    def draw_modal():
        veil = pygame.Surface((width, height), pygame.SRCALPHA)
        veil.fill((0, 0, 0, 105))
        screen.blit(veil, (0, 0))
        pygame.draw.rect(screen, ivory, (95, 218, 460, 392 if phase == "menu" else 316),
                         border_radius=16)
        if phase == "menu":
            caption = "选择先后手"
            sub = "执黑先行；执白由 AI 先行"
            controls = ((menu_black, "我执黑"), (menu_white, "我执白"),
                        (menu_guess, "猜先"), (menu_replay, "棋谱 / 固定局面"),
                        (menu_setup, "摆棋练习"))
        elif phase == "guess":
            caption = "猜先"
            sub = "猜 AI 握有的棋子数量是单数还是双数"
            controls = ((guess_odd, "单数"), (guess_even, "双数"))
        else:
            caption = "猜先结果"
            sub = guess_message
            controls = ((start_button, "开始对局"),)
        caption_image = label(caption, ink, title)
        sub_image = label(sub, accent, small)
        screen.blit(caption_image, caption_image.get_rect(
            center=(325, 264 if phase == "menu" else 276)))
        screen.blit(sub_image, sub_image.get_rect(
            center=(325, 306 if phase == "menu" else 319)))
        for rect, text in controls:
            button(rect, text)
        if phase == "menu" and notice:
            message = label(notice, accent, small)
            screen.blit(message, message.get_rect(center=(325, 583)))

    def practice_click(pos):
        nonlocal notice, setup_tool
        choice = next((i for i, rect in enumerate(practice_buttons) if rect.collidepoint(pos)), None)
        if choice == 5:
            show_menu()
            return
        try:
            if phase == "setup":
                if choice in (0, 1, 2):
                    setup_tool = (BLACK, WHITE, EMPTY)[choice]
                elif choice in (3, 4):
                    ai_color = BLACK if choice == 3 else WHITE
                    position = PracticePosition.from_setup(board.grid, ai_color, board.komi)
                    start_practice(position, 3 - ai_color)
                else:
                    move = board_point(pos)
                    if move is not None:
                        row, col = move
                        board.grid[row * board.size + col] = setup_tool
                        notice = ""
            elif choice == 0 and board.move_count:
                show_position(board.move_count - 1)
            elif choice == 1 and board.move_count < len(replay.moves):
                show_position(board.move_count + 1)
            elif choice == 2:
                number = practice_dialog("move", title="跳转到棋谱手数",
                                        prompt="输入要回到第几手之后（0 为起始局面）",
                                        initialvalue=board.move_count,
                                        minvalue=0, maxvalue=len(replay.moves))
                if number is not None:
                    show_position(number)
            elif choice in (3, 4):
                color = board.current_player if choice == 3 else 3 - board.current_player
                start_practice(preview, color)
        except (ValueError, OSError) as error:
            notice = str(error)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                if search is not None:
                    search[1].set()
                    parallel_ai.cancel()
                running = False
                break
            if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
                continue
            pos = event.pos
            if phase == "menu":
                if menu_black.collidepoint(pos):
                    reset(BLACK)
                elif menu_white.collidepoint(pos):
                    reset(WHITE)
                elif menu_guess.collidepoint(pos):
                    phase = "guess"
                elif menu_replay.collidepoint(pos):
                    open_replay()
                elif menu_setup.collidepoint(pos):
                    board = GoBoard(BOARD_SIZE, komi)
                    setup_tool = BLACK
                    notice = ""
                    phase = "setup"
                continue
            if phase == "guess":
                if guess_odd.collidepoint(pos) or guess_even.collidepoint(pos):
                    guessed_odd = guess_odd.collidepoint(pos)
                    count = random.randint(1, GUESS_STONE_MAX)
                    player_color = BLACK if guessed_odd == (count % 2 == 1) else WHITE
                    guess_message = (f"AI 握了 {count} 颗，你猜{'中' if player_color == BLACK else '错'}了；"
                                    f"你执{'黑' if player_color == BLACK else '白'}")
                    phase = "guess_result"
                continue
            if phase == "guess_result":
                if start_button.collidepoint(pos):
                    reset(player_color)
                continue
            if phase in ("setup", "replay"):
                practice_click(pos)
                continue
            if restart_button.collidepoint(pos):
                show_menu()
                continue
            if practice is not None and retry_button.collidepoint(pos):
                reset(player_color, practice)
                continue
            if board.is_game_over():
                if pass_button.collidepoint(pos):
                    game_record.resume()
                    move_path = []
                    generation += 1
                    notice = "从原盘面续弈；再次双方停着后重新计分"
                continue
            if board.current_player != player_color or search is not None:
                continue
            if pass_button.collidepoint(pos):
                if PASS not in pass_policy(board, board.legal_moves()):
                    notice = '前50手禁停，请落子'
                    continue
                game_record.play(PASS)
                move_path.append((PASS, board.clone()))
                notice = "你停了一手"
            else:
                move = board_point(pos)
                if move is not None:
                    if board.is_valid_move(move):
                        game_record.play(move)
                        move_path.append((move, board.clone()))
                        notice = ""
                    else:
                        notice = "此处不能落子：占位、自杀或重复局面"

        if not running:
            break
        if phase == "game" and not board.is_game_over() and board.current_player != player_color:
            if search is None:
                cancel = threading.Event()
                result = []
                search_generation = generation
                progress = [0]
                search_budget = simulations_for_move(board.move_count, simulations)
                search_path = move_path
                move_path = []

                def think(position, path, output, stop, reported,
                        game_number, budget):
                    try:
                        move = parallel_ai.search(
                            position, path, budget, game_number, stop, reported)
                        output.append((game_number, move, None))
                    except Exception as error:
                        output.append((game_number, None, error))

                worker = threading.Thread(
                    target=think,
                    args=(board.clone(), search_path, result, cancel, progress,
                        search_generation, search_budget), daemon=True)
                search = (worker, cancel, result, search_budget)
                worker.start()
            elif search[2]:
                game_number, move, error = search[2][0]
                search = None
                if game_number == generation:
                    if error is not None:
                        parallel_ai.close()
                        pygame.quit()
                        raise error
                    game_record.play(move)
                    move_path.append((move, board.clone()))
                    notice = "AI 停了一手" if move is PASS else ""
        draw_board()
        if phase == "game":
            draw_footer()
        elif phase in ("setup", "replay"):
            draw_practice_footer()
        else:
            draw_modal()
        pygame.display.flip()
        clock.tick(FPS)
    parallel_ai.close()
    pygame.quit()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="九路围棋人机对弈")
    parser.add_argument("--workers", type=int, default=PARALLEL_WORKERS, help="单手并行搜索进程数")
    parser.add_argument("--search-device", choices=("cpu", "xpu", "cuda", "auto"),
                        default="cpu", help="网络推理设备")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 须为正数")
    run_gui(workers=args.workers, search_device=args.search_device)

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from itertools import count
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import tkinter as tk
except ImportError:  # pragma: no cover
    tk = None


BOARD_WIDTH = 4
BOARD_HEIGHT = 5
EMPTY = -1
EXIT_POSITION = (1, 3)

WINDOW_BG = "#f4efe6"
BOARD_BG = "#d3b58f"
GRID_COLOR = "#8b6b4a"
EXIT_COLOR = "#ba3f1d"
TEXT_COLOR = "#2f2419"


@dataclass(frozen=True)
class Piece:
    name: str
    width: int
    height: int
    symbol: str
    color: str


@dataclass(frozen=True)
class Move:
    piece_index: int
    piece_name: str
    direction: str

    def __str__(self) -> str:
        return f"{self.piece_name} {self.direction}"


@dataclass(frozen=True)
class Thought:
    move: Move
    state: Tuple[Tuple[int, int], ...]
    score: float
    rationale: str


PIECES: Tuple[Piece, ...] = (
    Piece("张飞", 1, 2, "飞", "#496a81"),
    Piece("曹操", 2, 2, "曹", "#b1442f"),
    Piece("赵云", 1, 2, "云", "#708c4f"),
    Piece("马超", 1, 2, "马", "#8e6c8a"),
    Piece("黄忠", 1, 2, "忠", "#be8f37"),
    Piece("关羽", 2, 1, "关", "#3f6b58"),
    Piece("兵1", 1, 1, "兵", "#5f5344"),
    Piece("兵2", 1, 1, "兵", "#5f5344"),
    Piece("兵3", 1, 1, "兵", "#5f5344"),
    Piece("兵4", 1, 1, "兵", "#5f5344"),
)

INITIAL_STATE: Tuple[Tuple[int, int], ...] = (
    (0, 0),
    (1, 0),
    (3, 0),
    (0, 2),
    (3, 2),
    (1, 2),
    (1, 3),
    (2, 3),
    (0, 4),
    (3, 4),
)

DIRECTIONS: Tuple[Tuple[str, Tuple[int, int]], ...] = (
    ("上", (0, -1)),
    ("下", (0, 1)),
    ("左", (-1, 0)),
    ("右", (1, 0)),
)

NORMALIZATION_GROUPS: Tuple[Tuple[int, ...], ...] = (
    (0, 2, 3, 4),
    (6, 7, 8, 9),
)


class HuarongDaoToTSolver:
    def __init__(self, branch_limit: int = 6) -> None:
        self.branch_limit = branch_limit

    def solve(self, start_state: Tuple[Tuple[int, int], ...]) -> Dict[str, object]:
        start_state = self.normalize_state(start_state)
        frontier: List[Tuple[float, int, int, Tuple[Tuple[int, int], ...]]] = []
        best_depth: Dict[Tuple[Tuple[int, int], ...], int] = {start_state: 0}
        parent_map: Dict[Tuple[Tuple[int, int], ...], Tuple[Tuple[Tuple[int, int], ...], Move]] = {}
        counter = count()

        heappush(frontier, (self.state_heuristic(start_state), 0, next(counter), start_state))
        expanded = 0
        max_frontier = 1

        while frontier:
            _, depth, _, state = heappop(frontier)
            if depth != best_depth.get(state):
                continue

            expanded += 1
            if self.is_goal(state):
                path = self.reconstruct_path(parent_map, state)
                return {
                    "path": path,
                    "expanded": expanded,
                    "max_frontier": max_frontier,
                    "solution_depth": len(path),
                }

            thoughts = self.generate_thoughts(state, depth)
            for rank, thought in enumerate(thoughts):
                child_state = thought.state
                child_depth = depth + 1
                if child_depth >= best_depth.get(child_state, 10**9):
                    continue

                best_depth[child_state] = child_depth
                parent_map[child_state] = (state, thought.move)

                exploration_penalty = 0.0 if rank < self.branch_limit else 0.35 * (rank - self.branch_limit + 1)
                priority = child_depth + thought.score + exploration_penalty
                heappush(frontier, (priority, child_depth, next(counter), child_state))

            max_frontier = max(max_frontier, len(frontier))

        raise RuntimeError("未找到解，请调整启发式函数或搜索参数。")

    def generate_thoughts(self, state: Tuple[Tuple[int, int], ...], depth: int) -> List[Thought]:
        thoughts: List[Thought] = []
        board = self.build_board(state)

        for piece_index, (piece, (x, y)) in enumerate(zip(PIECES, state)):
            occupied = {
                (cell_x, cell_y)
                for cell_y in range(y, y + piece.height)
                for cell_x in range(x, x + piece.width)
            }

            for direction, (dx, dy) in DIRECTIONS:
                new_x = x + dx
                new_y = y + dy
                if not self.is_legal_move(piece, new_x, new_y):
                    continue
                if self.collides(board, occupied, piece, new_x, new_y):
                    continue

                new_state = list(state)
                new_state[piece_index] = (new_x, new_y)
                next_state = self.normalize_state(tuple(new_state))
                move = Move(piece_index, piece.name, direction)
                score, rationale = self.evaluate_thought(state, next_state, move, depth)
                thoughts.append(Thought(move=move, state=next_state, score=score, rationale=rationale))

        thoughts.sort(key=lambda item: item.score)
        return thoughts

    def evaluate_thought(
        self,
        current_state: Tuple[Tuple[int, int], ...],
        next_state: Tuple[Tuple[int, int], ...],
        move: Move,
        depth: int,
    ) -> Tuple[float, str]:
        current_heuristic = self.state_heuristic(current_state)
        next_heuristic = self.state_heuristic(next_state)

        piece = PIECES[move.piece_index]
        score = next_heuristic
        rationale_parts: List[str] = []

        if piece.name == "曹操":
            if move.direction == "下":
                score -= 1.5
                rationale_parts.append("曹操向出口推进")
            elif move.direction in {"左", "右"}:
                score -= 0.3
                rationale_parts.append("调整曹操位置")

        if next_heuristic < current_heuristic:
            score -= 0.6
            rationale_parts.append("局面更接近终点")
        elif next_heuristic > current_heuristic:
            score += 0.4
            rationale_parts.append("短期内离终点更远")

        if piece.name.startswith("兵"):
            score += 0.15
            rationale_parts.append("小兵移动多为让路")

        if depth > 0 and move.direction in {"左", "右"} and piece.height == 2:
            score += 0.1
            rationale_parts.append("竖将横移优先级略低")

        rationale = "，".join(rationale_parts) if rationale_parts else "保持搜索多样性"
        return score, rationale

    def state_heuristic(self, state: Tuple[Tuple[int, int], ...]) -> float:
        cao_x, cao_y = state[1]
        board = self.build_board(state)

        blocking_pieces = set()
        for y in range(cao_y + 2, BOARD_HEIGHT):
            for x in (1, 2):
                piece_index = board[y][x]
                if piece_index != EMPTY and piece_index != 1:
                    blocking_pieces.add(piece_index)

        horizontal_distance = abs(cao_x - EXIT_POSITION[0])
        vertical_distance = abs(cao_y - EXIT_POSITION[1])
        corridor_penalty = len(blocking_pieces) * 1.8
        center_penalty = 0.6 if cao_x != EXIT_POSITION[0] else 0.0
        mobility_bonus = 0.08 * self.free_space_near_exit(state)
        return horizontal_distance * 2.5 + vertical_distance * 3.2 + corridor_penalty + center_penalty - mobility_bonus

    def free_space_near_exit(self, state: Tuple[Tuple[int, int], ...]) -> int:
        board = self.build_board(state)
        free_count = 0
        for y in range(3, BOARD_HEIGHT):
            for x in (1, 2):
                if board[y][x] == EMPTY:
                    free_count += 1
        return free_count

    def reconstruct_path(
        self,
        parent_map: Dict[Tuple[Tuple[int, int], ...], Tuple[Tuple[Tuple[int, int], ...], Move]],
        state: Tuple[Tuple[int, int], ...],
    ) -> List[Tuple[Move, Tuple[Tuple[int, int], ...]]]:
        path: List[Tuple[Move, Tuple[Tuple[int, int], ...]]] = []
        current = state
        while current in parent_map:
            parent_state, move = parent_map[current]
            path.append((move, current))
            current = parent_state
        path.reverse()
        return path

    def is_goal(self, state: Tuple[Tuple[int, int], ...]) -> bool:
        return state[1] == EXIT_POSITION

    def normalize_state(self, state: Tuple[Tuple[int, int], ...]) -> Tuple[Tuple[int, int], ...]:
        normalized = list(state)
        for group in NORMALIZATION_GROUPS:
            positions = sorted(normalized[index] for index in group)
            for index, position in zip(group, positions):
                normalized[index] = position
        return tuple(normalized)

    @lru_cache(maxsize=None)
    def build_board(self, state: Tuple[Tuple[int, int], ...]) -> Tuple[Tuple[int, ...], ...]:
        board = [[EMPTY for _ in range(BOARD_WIDTH)] for _ in range(BOARD_HEIGHT)]
        for piece_index, (piece, (x, y)) in enumerate(zip(PIECES, state)):
            for cell_y in range(y, y + piece.height):
                for cell_x in range(x, x + piece.width):
                    board[cell_y][cell_x] = piece_index
        return tuple(tuple(row) for row in board)

    def is_legal_move(self, piece: Piece, new_x: int, new_y: int) -> bool:
        return 0 <= new_x and 0 <= new_y and new_x + piece.width <= BOARD_WIDTH and new_y + piece.height <= BOARD_HEIGHT

    def collides(
        self,
        board: Sequence[Sequence[int]],
        occupied: set[Tuple[int, int]],
        piece: Piece,
        new_x: int,
        new_y: int,
    ) -> bool:
        for cell_y in range(new_y, new_y + piece.height):
            for cell_x in range(new_x, new_x + piece.width):
                if (cell_x, cell_y) in occupied:
                    continue
                if board[cell_y][cell_x] != EMPTY:
                    return True
        return False

    def format_board(self, state: Tuple[Tuple[int, int], ...]) -> str:
        board = self.build_board(state)
        lines: List[str] = []
        for row in board:
            rendered = ["·" if piece_index == EMPTY else PIECES[piece_index].symbol for piece_index in row]
            lines.append(" ".join(rendered))
        return "\n".join(lines)


class HuarongDaoVisualizer:
    def __init__(
        self,
        solver: HuarongDaoToTSolver,
        result: Dict[str, object],
        cell_size: int = 96,
        step_delay_ms: int = 450,
        frame_delay_ms: int = 20,
    ) -> None:
        if tk is None:
            raise RuntimeError("当前 Python 环境不支持 tkinter，无法打开可视化窗口。")

        self.solver = solver
        self.result = result
        self.cell_size = cell_size
        self.step_delay_ms = step_delay_ms
        self.frame_delay_ms = frame_delay_ms
        self.padding = 24
        self.info_width = 260
        self.board_pixel_width = BOARD_WIDTH * cell_size
        self.board_pixel_height = BOARD_HEIGHT * cell_size
        self.animating = False
        self.playing = True
        self.autoplay_after_id: Optional[str] = None
        self.animation_after_id: Optional[str] = None
        self.current_step = 0

        path: List[Tuple[Move, Tuple[Tuple[int, int], ...]]] = result["path"]  # type: ignore[assignment]
        self.states = [INITIAL_STATE] + [state for _, state in path]
        self.moves = [None] + [move for move, _ in path]

        self.root = tk.Tk()
        self.root.title("华容道 ToT 动态演示")
        self.root.configure(bg=WINDOW_BG)
        self.root.resizable(False, False)

        window_width = self.padding * 3 + self.board_pixel_width + self.info_width
        window_height = self.padding * 2 + self.board_pixel_height + 110
        self.root.geometry(f"{window_width}x{window_height}")

        title = tk.Label(
            self.root,
            text="华容道动态求解演示",
            font=("Microsoft YaHei UI", 19, "bold"),
            bg=WINDOW_BG,
            fg=TEXT_COLOR,
        )
        title.pack(anchor="w", padx=self.padding, pady=(18, 6))

        container = tk.Frame(self.root, bg=WINDOW_BG)
        container.pack(fill="both", expand=True, padx=self.padding, pady=(0, 12))

        self.canvas = tk.Canvas(
            container,
            width=self.board_pixel_width,
            height=self.board_pixel_height + self.cell_size // 2,
            bg=WINDOW_BG,
            bd=0,
            highlightthickness=0,
        )
        self.canvas.pack(side="left")

        right_panel = tk.Frame(container, bg=WINDOW_BG, width=self.info_width)
        right_panel.pack(side="left", fill="y", padx=(20, 0))
        right_panel.pack_propagate(False)

        self.step_var = tk.StringVar()
        self.move_var = tk.StringVar()
        self.status_var = tk.StringVar()

        stats_text = (
            f"解长: {result['solution_depth']} 步\n"
            f"扩展节点: {result['expanded']}\n"
            f"最大前沿: {result['max_frontier']}"
        )
        tk.Label(
            right_panel,
            text="搜索统计",
            font=("Microsoft YaHei UI", 13, "bold"),
            bg=WINDOW_BG,
            fg=TEXT_COLOR,
        ).pack(anchor="w", pady=(4, 4))
        tk.Label(
            right_panel,
            text=stats_text,
            justify="left",
            font=("Consolas", 11),
            bg=WINDOW_BG,
            fg=TEXT_COLOR,
        ).pack(anchor="w", pady=(0, 18))

        tk.Label(
            right_panel,
            textvariable=self.step_var,
            justify="left",
            font=("Microsoft YaHei UI", 11, "bold"),
            bg=WINDOW_BG,
            fg=TEXT_COLOR,
        ).pack(anchor="w", pady=(0, 8))
        tk.Label(
            right_panel,
            textvariable=self.move_var,
            justify="left",
            wraplength=self.info_width - 12,
            font=("Microsoft YaHei UI", 11),
            bg=WINDOW_BG,
            fg=TEXT_COLOR,
        ).pack(anchor="w", pady=(0, 10))
        tk.Label(
            right_panel,
            textvariable=self.status_var,
            justify="left",
            wraplength=self.info_width - 12,
            font=("Microsoft YaHei UI", 10),
            bg=WINDOW_BG,
            fg="#5d5144",
        ).pack(anchor="w")

        controls = tk.Frame(self.root, bg=WINDOW_BG)
        controls.pack(fill="x", padx=self.padding, pady=(0, 18))

        self.play_button = tk.Button(
            controls,
            text="暂停",
            command=self.toggle_play,
            font=("Microsoft YaHei UI", 10),
            bg="#e6dccd",
            fg=TEXT_COLOR,
            relief="flat",
            padx=14,
            pady=6,
        )
        self.play_button.pack(side="left")

        for label, handler in (("上一步", self.prev_step), ("下一步", self.next_step), ("重新播放", self.restart)):
            tk.Button(
                controls,
                text=label,
                command=handler,
                font=("Microsoft YaHei UI", 10),
                bg="#e6dccd",
                fg=TEXT_COLOR,
                relief="flat",
                padx=14,
                pady=6,
            ).pack(side="left", padx=(10, 0))

        hint = tk.Label(
            controls,
            text="空格播放/暂停，左右方向键单步切换",
            font=("Microsoft YaHei UI", 10),
            bg=WINDOW_BG,
            fg="#6a5b4c",
        )
        hint.pack(side="right")

        self.root.bind("<space>", lambda _event: self.toggle_play())
        self.root.bind("<Right>", lambda _event: self.next_step())
        self.root.bind("<Left>", lambda _event: self.prev_step())

        self.draw_static_board()
        self.render_state(self.states[0])
        self.update_labels()
        self.schedule_autoplay(initial=True)

    def run(self) -> None:
        self.root.mainloop()

    def draw_static_board(self) -> None:
        pad = self.padding // 2
        left = pad
        top = pad
        right = left + self.board_pixel_width
        bottom = top + self.board_pixel_height

        self.canvas.create_rectangle(left, top, right, bottom, fill=BOARD_BG, outline=GRID_COLOR, width=4)
        self.canvas.create_rectangle(
            left + EXIT_POSITION[0] * self.cell_size,
            bottom - 6,
            left + (EXIT_POSITION[0] + 2) * self.cell_size,
            bottom + self.cell_size // 3,
            fill=EXIT_COLOR,
            outline="",
        )

        for col in range(1, BOARD_WIDTH):
            x = left + col * self.cell_size
            self.canvas.create_line(x, top, x, bottom, fill=GRID_COLOR, width=1)
        for row in range(1, BOARD_HEIGHT):
            y = top + row * self.cell_size
            self.canvas.create_line(left, y, right, y, fill=GRID_COLOR, width=1)

    def render_state(self, state: Tuple[Tuple[int, int], ...], previous_state: Optional[Tuple[Tuple[int, int], ...]] = None, progress: float = 1.0) -> None:
        self.canvas.delete("piece")
        pad = self.padding // 2

        for piece_index, piece in enumerate(PIECES):
            end_x, end_y = state[piece_index]
            if previous_state is None:
                start_x, start_y = end_x, end_y
            else:
                start_x, start_y = previous_state[piece_index]

            draw_x = start_x + (end_x - start_x) * progress
            draw_y = start_y + (end_y - start_y) * progress

            x1 = pad + draw_x * self.cell_size + 6
            y1 = pad + draw_y * self.cell_size + 6
            x2 = x1 + piece.width * self.cell_size - 12
            y2 = y1 + piece.height * self.cell_size - 12

            self.canvas.create_rectangle(
                x1,
                y1,
                x2,
                y2,
                fill=piece.color,
                outline="#f7efe1",
                width=3,
                tags="piece",
            )
            self.canvas.create_text(
                (x1 + x2) / 2,
                (y1 + y2) / 2,
                text=piece.name,
                font=("Microsoft YaHei UI", max(10, self.cell_size // 6), "bold"),
                fill="#fffdf9",
                tags="piece",
            )

    def update_labels(self) -> None:
        total_steps = len(self.states) - 1
        self.step_var.set(f"当前进度: 第 {self.current_step} / {total_steps} 步")

        if self.current_step == 0:
            self.move_var.set("初始盘面，等待开始播放。")
        else:
            self.move_var.set(f"当前动作: {self.moves[self.current_step]}")

        if self.current_step == total_steps:
            self.status_var.set("曹操已经到达出口，演示结束。")
        elif self.playing:
            self.status_var.set("自动播放中。")
        else:
            self.status_var.set("已暂停，可以手动逐步查看。")

    def schedule_autoplay(self, initial: bool = False) -> None:
        if not self.playing or self.animating or self.current_step >= len(self.states) - 1:
            return
        delay = 180 if initial else self.step_delay_ms
        self.cancel_autoplay()
        self.autoplay_after_id = self.root.after(delay, self.animate_next_step)

    def cancel_autoplay(self) -> None:
        if self.autoplay_after_id is not None:
            self.root.after_cancel(self.autoplay_after_id)
            self.autoplay_after_id = None

    def stop_animation(self, reset_to_current: bool = True) -> None:
        if self.animation_after_id is not None:
            self.root.after_cancel(self.animation_after_id)
            self.animation_after_id = None
        if self.animating:
            self.animating = False
            if reset_to_current:
                self.render_state(self.states[self.current_step])
                self.update_labels()

    def cancel_pending(self, reset_to_current: bool = True) -> None:
        self.cancel_autoplay()
        self.stop_animation(reset_to_current=reset_to_current)

    def animate_next_step(self) -> None:
        self.autoplay_after_id = None
        self.go_to_step(self.current_step + 1, animate=True)

    def go_to_step(self, target_step: int, animate: bool) -> None:
        if target_step < 0 or target_step >= len(self.states) or target_step == self.current_step:
            return

        self.cancel_pending(reset_to_current=False)
        previous_state = self.states[self.current_step]
        next_state = self.states[target_step]

        if not animate:
            self.animating = False
            self.current_step = target_step
            self.render_state(next_state)
            self.update_labels()
            return

        self.animating = True
        frame_count = max(4, self.step_delay_ms // self.frame_delay_ms)

        def tick(frame: int) -> None:
            progress = frame / frame_count
            self.render_state(next_state, previous_state=previous_state, progress=progress)
            if frame < frame_count:
                self.animation_after_id = self.root.after(self.frame_delay_ms, lambda: tick(frame + 1))
                return

            self.animation_after_id = None
            self.animating = False
            self.current_step = target_step
            self.render_state(next_state)
            self.update_labels()
            self.schedule_autoplay()

        tick(1)

    def toggle_play(self) -> None:
        self.playing = not self.playing
        self.play_button.configure(text="暂停" if self.playing else "播放")
        self.update_labels()
        if self.playing:
            self.schedule_autoplay()
        else:
            self.cancel_pending()

    def prev_step(self) -> None:
        self.playing = False
        self.play_button.configure(text="播放")
        self.cancel_pending()
        self.go_to_step(self.current_step - 1, animate=False)

    def next_step(self) -> None:
        self.playing = False
        self.play_button.configure(text="播放")
        self.cancel_pending()
        self.go_to_step(self.current_step + 1, animate=True)

    def restart(self) -> None:
        self.cancel_pending()
        self.playing = True
        self.play_button.configure(text="暂停")
        self.current_step = 0
        self.animating = False
        self.render_state(self.states[0])
        self.update_labels()
        self.schedule_autoplay(initial=True)


def print_solution(result: Dict[str, object], solver: HuarongDaoToTSolver) -> None:
    path: List[Tuple[Move, Tuple[Tuple[int, int], ...]]] = result["path"]  # type: ignore[assignment]
    print("华容道 ToT 求解结果")
    print(f"解长: {result['solution_depth']} 步")
    print(f"扩展节点数: {result['expanded']}")
    print(f"最大搜索前沿: {result['max_frontier']}")
    print()
    print("初始状态:")
    print(solver.format_board(INITIAL_STATE))
    print()

    current_state = INITIAL_STATE
    for step_index, (move, state) in enumerate(path, start=1):
        print(f"Step {step_index:02d}: {move}")
        print(solver.format_board(state))
        print()
        current_state = state

    if solver.is_goal(current_state):
        print("曹操已经移动到出口位置，求解成功。")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基于 Tree of Thoughts 的华容道动态求解器")
    parser.add_argument("--text", action="store_true", help="使用文本模式输出，不打开可视化窗口")
    parser.add_argument("--delay", type=int, default=450, help="每一步动画时长，单位毫秒")
    parser.add_argument("--cell-size", type=int, default=96, help="棋盘单元格像素大小")
    parser.add_argument("--branch-limit", type=int, default=6, help="ToT 搜索时优先保留的分支数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    solver = HuarongDaoToTSolver(branch_limit=args.branch_limit)
    result = solver.solve(INITIAL_STATE)

    if args.text or tk is None:
        if tk is None and not args.text:
            print("检测到当前环境不可用 tkinter，已切换到文本模式。")
        print_solution(result, solver)
        return

    visualizer = HuarongDaoVisualizer(
        solver=solver,
        result=result,
        cell_size=args.cell_size,
        step_delay_ms=args.delay,
    )
    visualizer.run()


if __name__ == "__main__":
    main()

import os
import random
from collections import deque

import numpy as np
import pygame

from config import Config

_cfg = Config()
CELL = _cfg.CELL
GRID = _cfg.GRID
WIDTH = _cfg.WIDTH
HEIGHT = _cfg.HEIGHT

DIR_VECTORS = [(0, -1), (1, 0), (0, 1), (-1, 0)]


class SnakeGame:
    def __init__(self, headless=False, speed=100, screen_width=None, screen_height=None):
        self.headless = headless
        self.speed = speed
        self._display_width = screen_width or WIDTH
        self._display_height = screen_height or HEIGHT

        if headless:
            self._old_sdl_driver = os.environ.get("SDL_VIDEODRIVER")
            os.environ["SDL_VIDEODRIVER"] = "dummy"
            pygame.init()
        else:
            self._old_sdl_driver = None
            pygame.init()
            self.screen = pygame.display.set_mode((self._display_width, self._display_height))
            pygame.display.set_caption("Snake")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("Arial", 18)
            self._cached_score = ""
            self._cached_score_surf = None

        self.reset()

    def reset(self):
        center = GRID // 2
        self.snake = [(center, center), (center - 1, center), (center - 2, center)]
        self.direction = 1
        self.apples_eaten = 0
        self._place_apple()
        return self.get_state()

    def _place_apple(self):
        occupied = set(self.snake)
        free = [(x, y) for x in range(GRID) for y in range(GRID) if (x, y) not in occupied]
        self.apple = random.choice(free)

    def _collides(self, x, y):
        if not (0 <= x < GRID and 0 <= y < GRID):
            return True
        return (x, y) in self.snake

    def _apply_relative(self, action_idx):
        # 0 = straight, 1 = right, 2 = left
        if action_idx == 1:
            self.direction = (self.direction + 1) % 4
        elif action_idx == 2:
            self.direction = (self.direction + 3) % 4

    def step(self, action, relative=False):
        if not self.headless:
            self.anim_t = 0.0

        if relative:
            self._apply_relative(action)
        else:
            if action % 2 != self.direction % 2 or action == self.direction:
                self.direction = action

        head = self.snake[0]
        dx, dy = DIR_VECTORS[self.direction]
        new_head = (head[0] + dx, head[1] + dy)

        if not (0 <= new_head[0] < GRID and 0 <= new_head[1] < GRID):
            return (self.get_state_mlp() if relative else self.get_state()), -10, True

        eats = (new_head == self.apple)
        body = self.snake if eats else self.snake[:-1]
        if new_head in body:
            return (self.get_state_mlp() if relative else self.get_state()), -10, True

        reward = -0.01

        old_dist = abs(head[0] - self.apple[0]) + abs(head[1] - self.apple[1])
        new_dist = abs(new_head[0] - self.apple[0]) + abs(new_head[1] - self.apple[1])

        if new_dist < old_dist:
            reward += 1.0
        elif new_dist > old_dist:
            reward -= 0.5

        self.snake.insert(0, new_head)

        if eats:
            self.apples_eaten += 1
            reward += 15
            self._place_apple()
        else:
            self.snake.pop()

        return (self.get_state_mlp() if relative else self.get_state()), reward, False

    def get_state(self):
        state = np.zeros((GRID, GRID, 3), dtype=np.float32)
        for seg in self.snake[1:]:
            state[seg[1], seg[0], 0] = 1.0
        state[self.snake[0][1], self.snake[0][0], 1] = 1.0
        state[self.apple[1], self.apple[0], 2] = 1.0
        return state

    def _free_space(self, x, y):
        occupied = set(self.snake)
        if not (0 <= x < GRID and 0 <= y < GRID) or (x, y) in occupied:
            return 0
        visited = set()
        q = deque()
        q.append((x, y))
        visited.add((x, y))
        while q:
            cx, cy = q.popleft()
            for dx, dy in DIR_VECTORS:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < GRID and 0 <= ny < GRID and (nx, ny) not in occupied and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    q.append((nx, ny))
        return len(visited)

    def get_state_mlp(self):
        head = self.snake[0]
        apple = self.apple
        dirs = [self.direction == d for d in range(4)]
        dir_l, dir_r, dir_u, dir_d = dirs[3], dirs[1], dirs[0], dirs[2]

        state = []

        for dist in range(1, 6):
            # straight
            state.append(
                (dir_r and self._collides(head[0] + dist, head[1])) or
                (dir_l and self._collides(head[0] - dist, head[1])) or
                (dir_u and self._collides(head[0], head[1] - dist)) or
                (dir_d and self._collides(head[0], head[1] + dist))
            )
            # right
            state.append(
                (dir_u and self._collides(head[0] + dist, head[1])) or
                (dir_d and self._collides(head[0] - dist, head[1])) or
                (dir_l and self._collides(head[0], head[1] - dist)) or
                (dir_r and self._collides(head[0], head[1] + dist))
            )
            # left
            state.append(
                (dir_d and self._collides(head[0] + dist, head[1])) or
                (dir_u and self._collides(head[0] - dist, head[1])) or
                (dir_r and self._collides(head[0], head[1] - dist)) or
                (dir_l and self._collides(head[0], head[1] + dist))
            )

        state += dirs  # direction: L, R, U, D

        state += [
            apple[0] < head[0],  # apple left
            apple[0] > head[0],  # apple right
            apple[1] < head[1],  # apple up
            apple[1] > head[1],  # apple down
        ]

        total = GRID * GRID
        for rel_dir in [0, 1, 2]:
            d = (self.direction + (rel_dir if rel_dir != 2 else -1)) % 4
            nx = head[0] + DIR_VECTORS[d][0]
            ny = head[1] + DIR_VECTORS[d][1]
            state.append(self._free_space(nx, ny) / total)

        return np.array(state, dtype=np.float32)

    def draw_game(self):
        if self.screen is None:
            return
        rect = pygame.Rect(0, 0, WIDTH, HEIGHT)
        self.screen.fill((10, 10, 10), rect)

        ax = self.apple[0] * CELL
        ay = self.apple[1] * CELL
        pygame.draw.rect(self.screen, (200, 30, 30), (ax, ay, CELL, CELL))

        for i, (cx, cy) in enumerate(self.snake):
            color = (50, 200, 50) if i == 0 else (30, 150, 30)
            pygame.draw.rect(self.screen, color, (cx * CELL, cy * CELL, CELL, CELL))

        text = f"A:{self.apples_eaten} L:{len(self.snake)} S:{self.speed}"
        if text != self._cached_score:
            self._cached_score = text
            self._cached_score_surf = self.font.render(text, True, (180, 180, 180))
        self.screen.blit(self._cached_score_surf, (8, 8))

    def render(self):
        self.draw_game()
        self.update_display()

    def update_display(self):
        if self.screen is None:
            return
        pygame.display.flip()
        self.clock.tick(self.speed)

    def handle_input(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    self.speed = min(10000, int(self.speed * 2) + 1)
                elif event.key == pygame.K_MINUS:
                    self.speed = max(1, int(self.speed / 1.5))
                else:
                    mapping = {
                        pygame.K_UP: 0,
                        pygame.K_RIGHT: 1,
                        pygame.K_DOWN: 2,
                        pygame.K_LEFT: 3,
                    }
                    new_dir = mapping.get(event.key)
                    if new_dir is not None:
                        if new_dir % 2 != self.direction % 2 or new_dir == self.direction:
                            self.direction = new_dir
        return True

    def close(self):
        self.screen = None
        if self._old_sdl_driver is not None:
            os.environ["SDL_VIDEODRIVER"] = self._old_sdl_driver
        elif "SDL_VIDEODRIVER" in os.environ:
            del os.environ["SDL_VIDEODRIVER"]


if __name__ == "__main__":
    game = SnakeGame(speed=10)
    running = True
    while running:
        running = game.handle_input()
        if not running:
            break
        _, _, done = game.step(game.direction)
        game.render()
        if done:
            print(f"Score: {max(0, len(game.snake) - 3)}, Apples: {game.apples_eaten}")
            pygame.time.wait(100)
            game.reset()
    game.close()

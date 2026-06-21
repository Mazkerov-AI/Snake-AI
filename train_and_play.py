import os
import sys
import random
from collections import deque

import numpy as np
import torch

import pygame

from config import Config
from snake_game import SnakeGame
from dqn_model import DQNAgent


def print_progress(episode, total, reward=None, apples=None, eps=None, steps=None):
    pct = episode / total
    bar_len = 30
    filled = int(bar_len * pct)
    bar = "=" * filled + "-" * (bar_len - filled)
    info = f"Ep {episode:4d}/{total} [{bar}] {pct:.0%}"
    if reward is not None:
        info += f" | R {reward:+7.2f}"
    if apples is not None:
        info += f" | A {apples}"
    if steps is not None:
        info += f" | S {steps}"
    if eps is not None:
        info += f" | Eps {eps:.3f}"
    print(f"\r{info}", end="", flush=True)


def test_agent(agent, num_episodes=20, headless=True):
    use_mlp = hasattr(agent, 'is_mlp') and agent.is_mlp
    game = SnakeGame(headless=headless)

    rewards = []
    apples_list = []
    lengths = []

    for ep in range(num_episodes):
        game.reset()
        state = game.get_state_mlp() if use_mlp else game.get_state()
        total_reward = 0
        done = False
        while not done:
            action = agent.select_action(state, training=False)
            next_state, reward, done = game.step(action, relative=use_mlp)
            total_reward += reward
            state = next_state
        rewards.append(total_reward)
        apples_list.append(game.apples_eaten)
        lengths.append(len(game.snake) - 3)

    game.close()

    avg_reward = np.mean(rewards)
    avg_apples = np.mean(apples_list)
    avg_length = np.mean(lengths)

    print()
    print(f"  TEST ({num_episodes} ep): R {avg_reward:.2f} | A {avg_apples:.2f} | L {avg_length:.2f}")

    return avg_reward, avg_apples, avg_length


def tile_maps(maps, rows, cols):
    n, h, w = maps.shape
    grid = np.zeros((h * rows, w * cols))
    for i in range(rows):
        for j in range(cols):
            idx = i * cols + j
            if idx < n:
                m = maps[idx]
                lo, hi = m.min(), m.max()
                if hi > lo:
                    m = (m - lo) / (hi - lo)
                grid[i * h:(i + 1) * h, j * w:(j + 1) * w] = m
    return grid


def state_to_rgb(state):
    h, w = state.shape[0], state.shape[1]
    rgb = np.zeros((h, w, 3))
    body = state[..., 0] > 0
    head = state[..., 1] > 0
    apple = state[..., 2] > 0
    rgb[body] = [0.1, 0.6, 0.1]
    rgb[head] = [0.3, 1.0, 0.3]
    rgb[apple] = [1.0, 0.1, 0.1]
    return rgb


def draw_score_graph(screen, scores, mean_scores, epsilon, episode, x, y, w, h):
    bg = pygame.Rect(x, y, w, h)
    pygame.draw.rect(screen, (15, 15, 25), bg)
    pygame.draw.rect(screen, (50, 50, 70), bg, 1)

    if len(scores) < 2:
        font = pygame.font.SysFont("Arial", 14)
        screen.blit(font.render("Apples (red) | Mean (green)", True, (140, 140, 140)), (x + 10, y + 10))
        screen.blit(font.render(f"Eps: {epsilon:.3f} | Ep: {episode}", True, (140, 140, 140)), (x + 10, y + h - 20))
        return

    max_val = max(max(scores), 1)
    min_val = min(min(scores), 0)
    val_range = max_val - min_val if max_val != min_val else 1

    margin = 35
    px = x + margin
    py = y + 10
    pw = w - margin - 10
    ph = h - 30

    for i in range(5):
        gy = py + ph * (4 - i) // 4
        pygame.draw.line(screen, (35, 35, 50), (px, gy), (px + pw, gy))
        label = f"{min_val + val_range * i / 4:.0f}"
        screen.blit(pygame.font.SysFont("Arial", 10).render(label, True, (80, 80, 80)), (px - 30, gy - 5))

    if len(scores) >= 2:
        pts = []
        for i, s in enumerate(scores):
            xx = px + (i / (len(scores) - 1)) * pw
            yy = py + ph * (1 - (s - min_val) / val_range)
            pts.append((int(xx), int(yy)))
        pygame.draw.lines(screen, (220, 60, 60), False, pts, 2)

    if len(mean_scores) >= 2:
        pts = []
        for i, s in enumerate(mean_scores):
            xx = px + (i / (len(mean_scores) - 1)) * pw
            yy = py + ph * (1 - (s - min_val) / val_range)
            pts.append((int(xx), int(yy)))
        pygame.draw.lines(screen, (60, 200, 60), False, pts, 2)

    font = pygame.font.SysFont("Arial", 14)
    screen.blit(font.render("Apples (red) | Mean (green)", True, (160, 160, 160)), (x + 10, y + 5))
    screen.blit(font.render(f"Eps: {epsilon:.3f} | Ep: {episode}", True, (160, 160, 160)), (x + 10, y + h - 22))
    screen.blit(font.render(f"Max: {max_val}", True, (120, 120, 120)), (x + 10, y + h - 40))


def _render_viz(agent, state, step, episode, total_episodes, fig, axes, config):
    with torch.no_grad():
        tensor = torch.from_numpy(state).float().permute(2, 0, 1).unsqueeze(0).to(agent.device)
        act1, act2, q_out = agent.policy_net.get_activations(tensor)

    act1 = act1[0].cpu().numpy()
    act2 = act2[0].cpu().numpy()
    q_vals = q_out[0].cpu().numpy()

    ax_in, ax_c1, ax_c2, ax_q = axes

    rgb = state_to_rgb(state)
    ax_in.clear()
    ax_in.imshow(rgb, interpolation="nearest")
    ax_in.set_title(f"Input ({config.GRID}x{config.GRID}x3)", fontsize=9)
    ax_in.axis("off")

    rows1 = int(np.ceil(np.sqrt(config.CONV1)))
    cols1 = int(np.ceil(config.CONV1 / rows1))
    grid1 = tile_maps(act1, rows1, cols1)
    ax_c1.clear()
    ax_c1.imshow(grid1, cmap="viridis", interpolation="nearest")
    ax_c1.set_title(f"Conv1 ({config.CONV1} maps)", fontsize=9)
    ax_c1.axis("off")

    rows2 = int(np.ceil(config.CONV2 / 8))
    cols2 = min(config.CONV2, 8)
    grid2 = tile_maps(act2, rows2, cols2)
    ax_c2.clear()
    ax_c2.imshow(grid2, cmap="viridis", interpolation="nearest")
    ax_c2.set_title(f"Conv2 ({config.CONV2} maps)", fontsize=9)
    ax_c2.axis("off")

    labels = ["UP", "RIGHT", "DOWN", "LEFT"]
    colors = ["#555"] * 4
    sel = int(q_vals.argmax())
    colors[sel] = "#2ecc71"
    ax_q.clear()
    ax_q.bar(labels, q_vals, color=colors, width=0.6)
    ax_q.axhline(0, color="#888", linewidth=0.5)
    ax_q.set_title(f"Q-Values  |  \u03b5={agent.epsilon:.3f}", fontsize=9)
    ax_q.tick_params(labelsize=8)

    for i, v in enumerate(q_vals):
        ax_q.text(i, v + (0.5 if v >= 0 else -1.5), f"{v:.2f}", ha="center", fontsize=8)

    pct = episode / total_episodes
    bar_w = 30
    filled = int(bar_w * pct)
    bar = "\u2588" * filled + "\u2591" * (bar_w - filled)
    fig.suptitle(
        f"Ep {episode}/{total_episodes} [{bar}] Step {step}  |  "
        f"Selected: {labels[sel]}  |  Best: {max(0, agent.total_steps)} steps",
        fontsize=10,
    )


def save_viz_frame(agent, state, step, episode, config, save_dir="viz_frames"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()
    _render_viz(agent, state, step, episode, config.NUM_EPISODES, fig, axes, config)
    fig.savefig(os.path.join(save_dir, f"ep{episode:04d}_step{step:06d}.png"), dpi=80)
    plt.close(fig)


def save_training_graph(scores, mean_scores, best_reward, best_apples, config, path="training_graph.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(scores, "r-", alpha=0.6, linewidth=0.8, label="Apples")
    ax1.plot(mean_scores, "g-", linewidth=2, label="Mean Apples")
    ax1.axhline(0, color="#444", linewidth=0.5)
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Apples")
    ax1.set_title(f"Training Progress  |  Best Apples: {best_apples}")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(mean_scores, "g-", linewidth=2)
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Mean Apples")
    ax2.set_title(f"Mean Apples: {np.mean(scores):.2f}  |  Episodes: {len(scores)}")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Graph saved: {path}")


def train_snake(headless=False, speed=10):
    config = Config()
    os.environ["MPLBACKEND"] = "Agg"

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Config: {config}")

    game_width = config.WIDTH
    graph_width = 0
    if not headless:
        graph_width = config.GRAPH_WIDTH
    screen_w = game_width + graph_width
    screen_h = config.HEIGHT

    game = SnakeGame(headless=headless, speed=speed, screen_width=screen_w, screen_height=screen_h)
    agent = DQNAgent(config, device=device)

    log_file = open("training_log.txt", "w", encoding="utf-8")
    log_file.write("Episode | Reward | Apples | Length | Steps | Epsilon | AvgR100\n")
    log_file.write("-" * 60 + "\n")

    best_reward = -float("inf")
    best_apples = 0
    recent_100 = deque(maxlen=100)

    scores = []
    mean_scores = []
    total_score = 0

    print()
    print("=" * 55)
    print(f"  Training: {config.NUM_EPISODES} episodes")
    print("=" * 55)
    print()

    use_mlp = config.NETWORK_TYPE == "mlp"

    try:
        for episode in range(1, config.NUM_EPISODES + 1):
            game.reset()
            state = game.get_state_mlp() if use_mlp else game.get_state()
            total_reward = 0
            done = False
            ep_steps = 0

            while not done:
                ep_steps += 1
                if not headless:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            game.close()
                            log_file.close()
                            raise SystemExit("Window closed")
                        if event.type == pygame.KEYDOWN:
                            if event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                                game.speed = min(1000, int(game.speed * 1.5) + 1)
                            elif event.key == pygame.K_MINUS:
                                game.speed = max(1, int(game.speed / 1.5))

                action = agent.select_action(state, training=True)
                next_state, reward, done = game.step(action, relative=use_mlp)

                agent.replay_buffer.push(state, action, reward, next_state, done)
                agent.total_steps += 1

                if (len(agent.replay_buffer) >= config.BATCH_SIZE
                        and agent.total_steps % 4 == 0):
                    batch = agent.replay_buffer.sample(config.BATCH_SIZE)
                    agent.optimize_model(batch)

                if agent.total_steps % config.TARGET_UPDATE == 0:
                    agent.update_target_network()

                agent.decay_epsilon()
                state = next_state
                total_reward += reward

                render_interval = max(16, game.speed // 5)
                if not headless and ep_steps % render_interval == 0:
                    game.draw_game()
                    draw_score_graph(game.screen, scores, mean_scores,
                                     agent.epsilon, episode,
                                     game_width, 0, graph_width, config.HEIGHT)
                    game.update_display()

            scores.append(game.apples_eaten)
            total_score += game.apples_eaten
            mean_scores.append(total_score / episode)
            recent_100.append(total_reward)
            avg_100 = np.mean(recent_100)

            if not headless:
                game.draw_game()
                draw_score_graph(game.screen, scores, mean_scores,
                                 agent.epsilon, episode,
                                 game_width, 0, graph_width, config.HEIGHT)
                game.update_display()

            print_progress(
                episode, config.NUM_EPISODES, total_reward,
                game.apples_eaten, agent.epsilon, ep_steps,
            )

            if episode % 10 == 0:
                line = (f"Ep {episode:4d} | R {total_reward:+7.2f} | A {game.apples_eaten} "
                        f"| L {len(game.snake) - 3} | S {ep_steps:3d} | "
                        f"Eps {agent.epsilon:.3f} | Avg100 {avg_100:.2f}")
                print(f"\n{line}")
                log_file.write(line + "\n")
                log_file.flush()

            if episode % config.SAVE_EVERY == 0:
                agent.save("model/model.pth")

            if episode % config.TEST_INTERVAL == 0:
                test_agent(agent, num_episodes=5, headless=True)

            if total_reward > best_reward:
                best_reward = total_reward
                best_apples = game.apples_eaten
                agent.save("model/model.pth")

            if avg_100 > config.EARLY_STOPPING_REWARD and episode >= 1000:
                print(f"\n  Early stopping: avg {avg_100:.2f} > {config.EARLY_STOPPING_REWARD}")
                log_file.write(f"  Early stopping at ep {episode}\n")
                break

    except (KeyboardInterrupt, SystemExit):
        print("\n  Interrupted. Saving model...")
        agent.save("model/model.pth")
        if len(scores) > 1:
            save_training_graph(scores, mean_scores, best_reward, best_apples, config, "training_graph.png")
        log_file.close()
        game.close()
        sys.exit(0)

    print()

    log_file.write("-" * 60 + "\n")
    log_file.write(f"Best reward: {best_reward:.2f}, Best apples: {best_apples}\n")
    log_file.close()

    if len(scores) > 1:
        save_training_graph(scores, mean_scores, best_reward, best_apples, config, "training_graph.png")

    game.close()
    print(f"\nTraining complete. Best reward: {best_reward:.2f}, Best apples: {best_apples}")
    return agent


def play_trained():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = Config()
    agent = DQNAgent(config, device=device)
    agent.load("model/model.pth")

    use_mlp = agent.is_mlp
    game = SnakeGame(headless=False, speed=10)

    for ep in range(1):
        game.reset()
        state = game.get_state_mlp() if use_mlp else game.get_state()
        total_reward = 0
        done = False

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    game.close()
                    return

            action = agent.select_action(state, training=False)
            state, reward, done = game.step(action, relative=use_mlp)
            total_reward += reward
            game.render()

        print(f"Demo {ep + 1}: R {total_reward:.2f}, A {game.apples_eaten}")

    game.close()


if __name__ == "__main__":
    trained_agent = train_snake(headless=False)

    print()
    print("=" * 55)
    print("  Final test: best model, 20 episodes")
    print("=" * 55)
    print()

    best_agent = DQNAgent(device=trained_agent.device)
    best_agent.load("model/model.pth")
    avg_reward, avg_apples, avg_length = test_agent(best_agent, num_episodes=20)

    with open("test_results.txt", "w", encoding="utf-8") as f:
        f.write("Test Results (20 episodes)\n")
        f.write("=" * 40 + "\n")
        f.write(f"Average reward: {avg_reward:.2f}\n")
        f.write(f"Average apples: {avg_apples:.2f}\n")
        f.write(f"Average length: {avg_length:.2f}\n")

        if avg_reward > 50:
            status = "SUCCESS"
        elif avg_reward > 0:
            status = "PARTIAL"
        else:
            status = "FAIL"

        f.write(f"Status: {status}\n")

    print(f"  Results saved: test_results.txt")

    if avg_reward > 50:
        print(f"\n  SUCCESS! avg_reward={avg_reward:.2f} > 50")
    else:
        print(f"\n  FAIL. avg_reward={avg_reward:.2f} < 50")

    play_trained()

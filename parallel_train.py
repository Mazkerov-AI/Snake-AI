import os
import sys
import time
import multiprocessing as mp
from collections import deque

import numpy as np
import torch


_progress = None


def init_worker(progress_dict):
    global _progress
    _progress = progress_dict


def train_agent_worker(args):
    agent_id, num_episodes, save_dir, load_path = args
    global _progress

    from config import Config
    from snake_game import SnakeGame
    from dqn_model import DQNAgent

    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_mlp = config.NETWORK_TYPE == "mlp"

    log_path = os.path.join(save_dir, f"agent_{agent_id}_log.txt")
    log = open(log_path, "w", encoding="utf-8")

    try:
        game = SnakeGame(headless=True)
        agent = DQNAgent(config, device=device)

        if load_path and os.path.exists(load_path):
            agent.load(load_path)
            log.write(f"Loaded: {load_path}\n")

        best_reward = -float("inf")
        best_apples = 0

        for episode in range(1, num_episodes + 1):
            game.reset()
            state = game.get_state_mlp() if use_mlp else game.get_state()
            total_reward = 0
            done = False

            while not done:
                action = agent.select_action(state, training=True)
                next_state, reward, done = game.step(action, relative=use_mlp)

                agent.replay_buffer.push(state, action, reward, next_state, done)
                agent.total_steps += 1

                if len(agent.replay_buffer) >= config.BATCH_SIZE:
                    batch = agent.replay_buffer.sample(config.BATCH_SIZE)
                    agent.optimize_model(batch)

                if agent.total_steps % config.TARGET_UPDATE == 0:
                    agent.update_target_network()

                agent.decay_epsilon()
                state = next_state
                total_reward += reward

            if total_reward > best_reward:
                best_reward = total_reward
                best_apples = game.apples_eaten

            if _progress is not None:
                _progress[agent_id] = {
                    "episode": episode,
                    "total": num_episodes,
                    "reward": total_reward,
                    "apples": game.apples_eaten,
                    "eps": agent.epsilon,
                }

            if episode % 10 == 0:
                log.write(f"Ep {episode:4d}/{num_episodes} | R {total_reward:+7.1f} "
                          f"| A {game.apples_eaten} | L {len(game.snake)-3} "
                          f"| Eps {agent.epsilon:.3f}\n")
                log.flush()

        save_path = os.path.join(save_dir, f"agent_{agent_id}.pth")
        agent.save(save_path)

        game.close()
        log.write(f"Done. Best reward: {best_reward:.2f}, Best apples: {best_apples}\n")
        log.close()
        return agent_id, best_reward, best_apples

    except Exception as e:
        log.write(f"ERROR: {e}\n")
        import traceback
        traceback.print_exc(file=log)
        log.close()
        return agent_id, -999, 0


def _print_progress(progress, num_agents, total_episodes):
    lines = []
    for aid in sorted(progress.keys(), key=lambda x: str(x)):
        p = progress[aid]
        if isinstance(p, dict) and p.get("episode", 0) > 0:
            pct = p["episode"] / p["total"] * 100
            lines.append(
                f"  A{aid}: Ep {p['episode']}/{p['total']} ({pct:3.0f}%) "
                f"| R {p['reward']:+7.1f} | A {p['apples']} | Eps {p['eps']:.3f}"
            )
    sys.stdout.write("\033[J" + "\n".join(lines) + "\n\n")
    sys.stdout.flush()


def _save_graph(progress, save_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    agents = sorted(progress.keys(), key=lambda x: str(x))
    apples = [progress[a].get("apples_final", 0) for a in agents]
    rewards = [progress[a].get("reward_final", 0) for a in agents]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.bar([str(a) for a in agents], apples, color="green", alpha=0.7)
    ax1.set_xlabel("Agent")
    ax1.set_ylabel("Apples")
    ax1.set_title("Best Apples per Agent")
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar([str(a) for a in agents], rewards, color="blue", alpha=0.7)
    ax2.set_xlabel("Agent")
    ax2.set_ylabel("Best Reward")
    ax2.set_title("Best Reward per Agent")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "parallel_graph.png"), dpi=120)
    plt.close(fig)
    print(f"  Graph saved: {save_dir}/parallel_graph.png")


def evaluate_agent(agent_path=None, agent=None, num_episodes=20):
    from config import Config
    from snake_game import SnakeGame
    from dqn_model import DQNAgent

    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_mlp = config.NETWORK_TYPE == "mlp"

    if agent is None:
        agent = DQNAgent(config, device=device)
        agent.load(agent_path)

    game = SnakeGame(headless=True)
    rewards = []

    for _ in range(num_episodes):
        game.reset()
        state = game.get_state_mlp() if use_mlp else game.get_state()
        total_reward = 0
        done = False
        while not done:
            action = agent.select_action(state, training=False)
            state, reward, done = game.step(action, relative=use_mlp)
            total_reward += reward
        rewards.append(total_reward)

    game.close()
    return np.mean(rewards)


def parallel_train(num_agents=4):
    mp.set_start_method("spawn", force=True)

    from config import Config

    config = Config()
    save_dir = "parallel_results"
    os.makedirs(save_dir, exist_ok=True)

    episodes_per_agent = config.NUM_EPISODES // num_agents
    total_episodes = episodes_per_agent

    print(f"\n{'='*55}")
    print(f"  Parallel training: {num_agents} agents")
    print(f"  Episodes per agent: {episodes_per_agent}")
    print(f"{'='*55}\n")

    manager = mp.Manager()
    progress = manager.dict()
    for i in range(num_agents):
        progress[i] = {"episode": 0, "total": episodes_per_agent, "reward": 0, "apples": 0, "eps": 1.0}

    args_list = [(i, episodes_per_agent, save_dir, None) for i in range(num_agents)]

    with mp.Pool(num_agents, initializer=init_worker, initargs=(progress,)) as pool:
        result_async = pool.map_async(train_agent_worker, args_list)

        while not result_async.ready():
            time.sleep(2)
            _print_progress(progress, num_agents, total_episodes)

        results = result_async.get()
        pool.close()
        pool.join()

    print()

    if not results:
        print("  No results from workers (all failed)")
        return []

    print(f"\n{'='*55}")
    print(f"  Results:")
    for agent_id, reward, apples in sorted(results, key=lambda x: -x[1]):
        marker = " *" if reward == max(r for _, r, _ in results) else ""
        print(f"    Agent {agent_id}: reward = {reward:+7.2f}, apples = {apples}{marker}")
        if agent_id in progress:
            progress[agent_id]["reward_final"] = reward
            progress[agent_id]["apples_final"] = apples
    print(f"{'='*55}\n")

    _save_graph(progress, save_dir)

    valid = [(i, r, a) for i, r, a in results if r > -999]
    if not valid:
        print("  All agents failed. Check logs.")
        return results

    best_idx, best_reward, best_apples = max(valid, key=lambda x: x[1])
    best_path = os.path.join(save_dir, f"agent_{best_idx}.pth")
    print(f"  Best agent: {best_idx} (R {best_reward:.2f})")

    avg_reward = evaluate_agent(agent_path=best_path, num_episodes=20)
    print(f"  Final test (20 ep): avg reward = {avg_reward:.2f}")

    status = "SUCCESS" if avg_reward > 50 else "FAIL"
    print(f"  Status: {status}")

    with open(os.path.join(save_dir, "results.txt"), "w") as f:
        for agent_id, reward, apples in sorted(results, key=lambda x: -x[1]):
            f.write(f"Agent {agent_id}: reward={reward:.2f}, apples={apples}\n")
        f.write(f"Best: agent_{best_idx}, test_avg={avg_reward:.2f}, status={status}\n")

    return results


def evolutionary_training(generations=5, agents_per_gen=4):
    import shutil

    mp.set_start_method("spawn", force=True)

    from config import Config

    config = Config()
    save_dir = "evolution_results"
    os.makedirs(save_dir, exist_ok=True)

    episodes_per_gen = max(config.NUM_EPISODES // generations, 100)
    num_workers = min(agents_per_gen, mp.cpu_count())

    print(f"\n{'='*55}")
    print(f"  Evolutionary training")
    print(f"  Generations: {generations}, Agents/gen: {agents_per_gen}")
    print(f"  Episodes/gen: {episodes_per_gen}")
    print(f"{'='*55}\n")

    manager = mp.Manager()

    best_overall_reward = -float("inf")
    best_overall_path = None

    for gen in range(generations):
        print(f"  Generation {gen + 1}/{generations}")

        progress = manager.dict()
        gen_total = episodes_per_gen

        args_list = []
        for i in range(agents_per_gen):
            agent_id = f"gen{gen}_a{i}"
            progress[agent_id] = {"episode": 0, "total": gen_total, "reward": 0, "apples": 0, "eps": 1.0}
            load_path = None
            if gen > 0 and i < agents_per_gen // 2:
                prev_best = os.path.join(save_dir, "best.pth")
                if os.path.exists(prev_best):
                    load_path = prev_best
            args_list.append((agent_id, episodes_per_gen, save_dir, load_path))

        with mp.Pool(num_workers, initializer=init_worker, initargs=(progress,)) as pool:
            result_async = pool.map_async(train_agent_worker, args_list)
            while not result_async.ready():
                time.sleep(2)
                _print_progress(progress, agents_per_gen, gen_total)
            results = result_async.get()
            pool.close()
            pool.join()

        agent_scores = []
        for agent_id, _, _ in results:
            if agent_id.startswith(f"gen{gen}"):
                path = os.path.join(save_dir, f"{agent_id}.pth")
                if os.path.exists(path):
                    score = evaluate_agent(agent_path=path, num_episodes=10)
                    agent_scores.append((path, score))

        agent_scores.sort(key=lambda x: x[1], reverse=True)
        print(f"\r    Best: {agent_scores[0][1]:.2f}, Worst: {agent_scores[-1][1]:.2f}")

        best_gen_path, best_gen_score = agent_scores[0]
        if best_gen_score > best_overall_reward:
            best_overall_reward = best_gen_score
            best_overall_path = os.path.join(save_dir, "best.pth")
            shutil.copy(best_gen_path, best_overall_path)
            print(f"    New overall best: {best_gen_score:.2f}")

    print(f"\n{'='*55}")
    print(f"  Evolution complete")
    print(f"  Best overall: {best_overall_reward:.2f}")

    if best_overall_path and os.path.exists(best_overall_path):
        final_score = evaluate_agent(agent_path=best_overall_path, num_episodes=20)
        print(f"  Final test (20 ep): {final_score:.2f}")
        status = "SUCCESS" if final_score > 50 else "FAIL"
        print(f"  Status: {status}")

        with open(os.path.join(save_dir, "final_results.txt"), "w") as f:
            f.write(f"Best reward: {best_overall_reward:.2f}\n")
            f.write(f"Final test (20 ep): {final_score:.2f}\n")
            f.write(f"Status: {status}\n")

    return best_overall_path, best_overall_reward


if __name__ == "__main__":
    print("Run: python run.py parallel --agents 4")
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="Snake RL Training - multi-mode launcher")
    parser.add_argument("mode", choices=["single", "fast", "parallel", "play"],
                        help="Training mode")
    parser.add_argument("--agents", type=int, default=4,
                        help="Number of agents (parallel)")
    parser.add_argument("--headless", action="store_true",
                        help="Run without game window (single/fast)")

    args = parser.parse_args()

    if args.mode == "single":
        from train_and_play import train_snake, test_agent, play_trained
        from dqn_model import DQNAgent
        import torch

        use_headless = args.headless
        trained_agent = train_snake(headless=use_headless)

        print()
        print("=" * 55)
        print("  Final test: best model, 20 episodes")
        print("=" * 55)
        print()

        config = trained_agent.config
        best_agent = DQNAgent(config, device=trained_agent.device)
        best_agent.load("model/model.pth")
        avg_reward, avg_apples, _ = test_agent(best_agent, num_episodes=20)

        print(f"  Avg reward: {avg_reward:.2f}, Avg apples: {avg_apples:.2f}")
        status = "SUCCESS" if avg_reward > 50 else "FAIL"
        print(f"  Status: {status}")

        if not use_headless and avg_reward > 0:
            play_trained()

    elif args.mode == "fast":
        from train_and_play import train_snake, test_agent
        from dqn_model import DQNAgent
        import torch

        trained_agent = train_snake(headless=True, speed=1000)

        print()
        print("=" * 55)
        print("  Final test: best model, 20 episodes")
        print("=" * 55)
        print()

        config = trained_agent.config
        best_agent = DQNAgent(config, device=trained_agent.device)
        best_agent.load("model/model.pth")
        avg_reward, avg_apples, _ = test_agent(best_agent, num_episodes=20)

        print(f"  Avg reward: {avg_reward:.2f}, Avg apples: {avg_apples:.2f}")
        status = "SUCCESS" if avg_reward > 50 else "FAIL"
        print(f"  Status: {status}")

    elif args.mode == "parallel":
        from parallel_train import parallel_train
        parallel_train(num_agents=args.agents)

    elif args.mode == "play":
        from train_and_play import play_trained
        play_trained()


if __name__ == "__main__":
    main()

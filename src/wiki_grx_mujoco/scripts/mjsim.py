import argparse
import os

import mujoco
import mujoco.viewer
import torch
import tqdm

from wiki_grx_mujoco.config.n1_config_walk_refine import N1Config
from wiki_grx_mujoco.env import N1Env


# Function to src the Mujoco simulation
def run_mujoco(
        robot_cfg,
        policy,
) -> None:
    """
    Run Mujoco simulation with the given robot configuration and policy.

    :param robot_cfg:
    :param policy:
    :return None:
    """

    # Load the Mujoco model and data
    env = N1Env(robot_cfg, robot_cfg.sim.model_path)

    # Setup the viewer
    viewer = mujoco.viewer.launch_passive(model=env.model, data=env.data)

    # Calculate the total number of control steps
    total_steps = int(
        robot_cfg.sim.sim_duration / robot_cfg.sim.dt / robot_cfg.sim.decimation
    )

    # Iterate through each control step
    for step in tqdm.tqdm(range(total_steps), desc="Simulating..."):
        env.set_command(
            robot_cfg.command.lin_vel_x,
            robot_cfg.command.lin_vel_y,
            robot_cfg.command.ang_vel_yaw,
        )

        # Retrieve the stacked observation
        obs = env.observe()

        # Run the RL policy
        output = policy.forward(torch.tensor(obs))
        action = output[0].detach().numpy()

        # Apply the action (PD control + mj_step x decimation)
        env.step(action)

        viewer.sync()

    # Close the viewer
    viewer.close()


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Deployment script.")
    parser.add_argument("--robot", type=str, required=True, help="Path to the model to load.")

    args = parser.parse_args()
    if args.robot == "N1":
        RobotConfig = N1Config
    else:
        raise ValueError(f"Unknown robot: {args.robot}")

    # Set up the robot configuration
    model_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "robots",
        args.robot,
        "mjcf",
        "scene.xml"
    )

    print(
        "model_path = ", model_path
    )

    robot_cfg = RobotConfig()
    robot_cfg.sim.model_path = model_path

    # Load the policy
    policy_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "robots",
        args.robot,
        "policy",
        robot_cfg.policy.path
    )

    print(
        "policy_path = ", policy_path
    )

    if os.path.exists(policy_path):
        pass
    else:
        raise FileNotFoundError(f"File {policy_path} not found")

    policy = torch.jit.load(policy_path)

    # Run the Mujoco simulation
    run_mujoco(robot_cfg=robot_cfg, policy=policy)


if __name__ == "__main__":
    main()

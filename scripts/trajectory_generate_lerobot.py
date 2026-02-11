"""
Generate trajectories in LeRobotDataset format (v3) with optional subtask annotations.

Like scripts/trajectory_generation.py but writes directly to LeRobot format instead of HDF5.
- Output is a LeRobot dataset (meta/, data/, observation.images.*/) loadable by
  LeRobotDataset(repo_id=..., root=...).
- With --annotate-subtasks (default), each frame gets a subtask_index from the expert
  skill sequence and meta/subtasks.parquet is written (LeRobot native subtask field).

Example:
  python scripts/trajectory_generate_lerobot.py --task-name select_poker \\
    --save-dir ./data --repo-id vlabench/select_poker --n-sample 5

Requires: pip install lerobot (v3 format only; see tutorials/lerobot).
"""
import argparse
import json
import os
import shutil
import traceback
import cv2
import numpy as np
import mediapy
from tqdm import tqdm

from VLABench.utils.utils import get_logger
from VLABench.envs import load_env
from VLABench.robots import *  # register robots (franka, etc.) before load_env
from VLABench.tasks import *  # register tasks (select_toy, select_fruit, etc.) before load_env

os.environ["MUJOCO_GL"] = "egl"

# LeRobot dataset v3 only (see tutorials/lerobot)
try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    LeRobotDataset = None


def get_args():
    parser = argparse.ArgumentParser(
        description="Generate trajectory for a task in LeRobotDataset format (with optional subtasks)"
    )
    parser.add_argument("--task-name", default="select_poker", type=str, help="Task name")
    parser.add_argument("--record-video", action="store_true", default=True, help="Record preview video")
    parser.add_argument(
        "--save-dir",
        default="/media/shiduo/LENOVO_USB_HDD/dataset/VLABench",
        type=str,
        help="Root directory for saving datasets",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        type=str,
        help="LeRobot repo_id (e.g. 'user/vlabench_select_poker'). Default: save_dir/task_name",
    )
    parser.add_argument("--n-sample", default=1, type=int, help="Number of episodes to generate")
    parser.add_argument("--start-id", default=0, type=int, help="Start index for episode numbering")
    parser.add_argument("--robot", default="franka", type=str, help="Robot name")
    parser.add_argument("--fps", default=10, type=int, help="Dataset FPS (for timestamps)")
    parser.add_argument("--debug", action="store_true", help="Debug mode (minimal obs)")
    parser.add_argument(
        "--early-stop",
        action="store_true",
        help="Stop episode when a skill fails",
    )
    parser.add_argument("--max-episode", default=100, type=int, help="Max episodes per task directory")
    parser.add_argument("--eval-unseen", action="store_true", help="Evaluate unseen object categories")
    parser.add_argument(
        "--annotate-subtasks",
        action="store_true",
        default=True,
        help="Annotate frames with subtask_index from expert skill sequence (default: True)",
    )
    parser.add_argument(
        "--no-annotate-subtasks",
        action="store_false",
        dest="annotate_subtasks",
        help="Disable subtask annotation",
    )
    parser.add_argument("--image-size", default=256, type=int, help="Height/width of saved images (default: 256)")
    parser.add_argument("--push-to-hub", action="store_true", help="Push dataset to Hugging Face Hub when done")
    parser.add_argument("--private", action="store_true", help="Create private repo when pushing to hub")
    args = parser.parse_args()
    return args


def extract_subtask_descriptions(skill_sequence):
    """
    Extract human-readable subtask info from expert skill sequence.
    Returns list of dicts with index, skill_name, description, parameters.
    """
    subtasks = []
    for i, skill_partial in enumerate(skill_sequence):
        func = skill_partial.func
        func_name = getattr(func, "__name__", str(func).split(".")[-1])
        kwargs = getattr(skill_partial, "keywords", {})

        base_desc = func_name.replace("_", " ").title()
        target_info = []
        if "target_entity_name" in kwargs:
            target_info.append(f"entity '{kwargs['target_entity_name']}'")
        if "target_container_name" in kwargs:
            target_info.append(f"container '{kwargs['target_container_name']}'")
        if kwargs.get("target_pos") is not None:
            target_info.append(f"position {kwargs['target_pos']}")

        extra_params = []
        if "lift_height" in kwargs:
            extra_params.append(f"height={kwargs['lift_height']:.2f}m")
        if "pull_distance" in kwargs:
            extra_params.append(f"distance={kwargs['pull_distance']:.2f}m")
        if "push_distance" in kwargs:
            extra_params.append(f"distance={kwargs['push_distance']:.2f}m")
        if "gripper_state" in kwargs:
            g = kwargs["gripper_state"]
            if isinstance(g, np.ndarray):
                if np.allclose(g, 0):
                    extra_params.append("gripper=closed")
                elif np.allclose(g, 0.04):
                    extra_params.append("gripper=open")

        description = base_desc
        if target_info:
            description += " " + ", ".join(target_info)
        if extra_params:
            description += " (" + ", ".join(extra_params) + ")"

        subtasks.append({
            "index": i + 1,
            "skill_name": func_name,
            "description": description,
            "parameters": kwargs,
        })
    return subtasks


def build_skill_frame_ranges(skill_sequence, observations_per_skill):
    """
    Given lengths of observations per skill, return (subtask_index_per_frame, subtasks_df_data).
    observations_per_skill: list of ints, length = len(skill_sequence).
    """
    subtask_descriptions = extract_subtask_descriptions(skill_sequence)
    skill_name_to_idx = {s["skill_name"]: i for i, s in enumerate(subtask_descriptions)}
    subtask_index_per_frame = []
    for skill_idx, length in enumerate(observations_per_skill):
        subtask_index_per_frame.extend([skill_idx] * length)

    subtasks_data = [
        {"subtask": s["skill_name"], "subtask_index": i}
        for i, s in enumerate(subtask_descriptions)
    ]
    return subtask_index_per_frame, subtasks_data, subtask_descriptions


def get_lerobot_features(annotate_subtasks, image_shape=(256, 256, 3), state_dim=7, action_dim=7, use_videos=True):
    """Build feature dict for LeRobotDataset.create. Camera keys use dtype 'video' so frames are stored under videos/ (v3)."""
    visual_dtype = "video" if use_videos else "image"
    features = {
        "observation.images.front": {
            "dtype": visual_dtype,
            "shape": image_shape,
            "names": ["height", "width", "channels"],
        },
        "observation.images.wrist": {
            "dtype": visual_dtype,
            "shape": image_shape,
            "names": ["height", "width", "channels"],
        },
        "observation.state": {
            "dtype": "float",
            "shape": (state_dim,),
            "names": ["state"],
        },
        "action": {
            "dtype": "float",
            "shape": (action_dim,),
            "names": ["action"],
        },
    }
    if annotate_subtasks:
        # LeRobot v3: scalar int64 must use shape (1,) for get_hf_features_from_features
        features["subtask_index"] = {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        }
    return features


def waypoint_to_action_7d(waypoint):
    """Convert waypoint (7 or 8 dims) to 7D action (pos 3 + euler 3 + gripper 1). LeRobot expects dtype float (float64)."""
    w = np.asarray(waypoint).flatten()
    if len(w) >= 7:
        action = np.array(w[:7], dtype=np.float64)
    else:
        action = np.zeros(7, dtype=np.float64)
        action[: len(w)] = w
    if len(w) >= 8 and action[6] > 0.03:
        action[6] = 1.0
    elif len(w) >= 8:
        action[6] = 0.0
    return action


def ensure_lerobot():
    if LeRobotDataset is None:
        raise ImportError(
            "LeRobotDataset (v3) not found. Install with: pip install lerobot\n"
            "This script supports only LeRobot dataset v3 (see tutorials/lerobot)."
        )


def get_or_create_dataset(repo_id, root, fps, annotate_subtasks, logger, image_size=256, use_videos=True, vcodec="h264"):
    ensure_lerobot()
    image_shape = (image_size, image_size, 3)
    features = get_lerobot_features(annotate_subtasks, image_shape=image_shape, use_videos=use_videos)
    dataset_root = os.path.join(root, repo_id)
    if os.path.isdir(dataset_root):
        raise RuntimeError(
            "Dataset directory already exists: %s. Remove it to create a new dataset (no resume)."
            % dataset_root
        )
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        root=dataset_root,
        robot_type="franka",
        features=features,
        use_videos=use_videos,
        image_writer_processes=0,
        image_writer_threads=4,
        vcodec=vcodec,
    )


def write_subtasks_parquet(dataset_root, subtasks_data, logger):
    """Write meta/subtasks.parquet for LeRobot native subtask field."""
    try:
        import pandas as pd
    except ImportError:
        logger.warning("pandas not available, skipping subtasks.parquet")
        return
    meta_dir = os.path.join(dataset_root, "meta")
    os.makedirs(meta_dir, exist_ok=True)
    path = os.path.join(meta_dir, "subtasks.parquet")
    df = pd.DataFrame(subtasks_data).set_index("subtask")
    df.to_parquet(path, engine="pyarrow", compression="snappy")
    logger.info("Wrote %s (%d subtasks)", path, len(df))


def generate_trajectory_lerobot(args, episode_index, logger, dataset, accumulated_subtasks):
    """
    Run one episode, append frames to the given LeRobot dataset, and optionally annotate subtasks.
    accumulated_subtasks: list to extend with new subtask rows for subtasks.parquet.
    """
    env = load_env(args.task_name, robot=args.robot, eval=args.eval_unseen, require_pcd=False)
    env.reset()
    episode_config = env.save()
    instruction = env.task.get_instruction()
    skill_seq = env.get_expert_skill_sequence()
    if skill_seq is None:
        raise NotImplementedError("No expert skill sequence for this task")

    observations, waypoints = [], []
    observations_per_skill = []

    for skill in skill_seq:
        obs, waypoint, stage_success, task_success = skill(env)
        if args.debug:
            for o in obs:
                observations.append({"rgb": o["rgb"]})
        else:
            observations.extend(obs)
            waypoints.extend(waypoint)
        observations_per_skill.append(len(obs))
        if args.early_stop and not stage_success:
            logger.warning("Skill failed, early stop")
            break
        if task_success:
            break

    task_dir = os.path.join(args.save_dir, args.task_name)
    if args.record_video:
        frames = [
            np.vstack([np.hstack(o["rgb"][:2]), np.hstack(o["rgb"][2:4])])
            for o in observations
        ]
        os.makedirs(task_dir, exist_ok=True)
        mediapy.write_video(
            os.path.join(task_dir, f"demo_{episode_index}_success_{task_success}.mp4"),
            frames,
            fps=args.fps,
        )

    if not task_success:
        logger.warning("Task failed, skip saving")
        env.close()
        return

    logger.info("Task success, saving to LeRobot dataset")

    robot_position = env.robot.robot_config["position"]
    robot_frame_waypoints = [
        np.array(w) - np.concatenate([robot_position, np.zeros(5)]) for w in waypoints
    ]
    # Align waypoints to observations (one action per observation; last action repeats)
    while len(robot_frame_waypoints) < len(observations):
        robot_frame_waypoints.append(robot_frame_waypoints[-1] if robot_frame_waypoints else np.zeros(7))
    actions = [waypoint_to_action_7d(robot_frame_waypoints[i]) for i in range(len(observations))]

    # ee_state in robot frame for observation.state
    ee_world = [o["ee_state"] for o in observations]
    ee_pos = np.array([e[:3] for e in ee_world]) - robot_position
    ee_quat = np.array([e[3:7] for e in ee_world])
    from scipy.spatial.transform import Rotation as R
    ee_euler = np.array([R.from_quat([q[1], q[2], q[3], q[0]]).as_euler("xyz") for q in ee_quat])
    gripper = np.array([e[7] for e in ee_world]).reshape(-1, 1)
    # observation.state: 7D (pos 3 + euler 3 + gripper 1), float64 for LeRobot 'float'
    state_7 = np.concatenate([ee_pos, ee_euler, gripper], axis=1).astype(np.float64)
    if state_7.shape[1] > 7:
        state_7 = state_7[:, :7]

    subtask_index_per_frame = None
    subtasks_data = None
    if args.annotate_subtasks:
        subtask_index_per_frame, subtasks_data, descs = build_skill_frame_ranges(
            skill_seq, observations_per_skill
        )
        for d in subtasks_data:
            if d not in accumulated_subtasks and not any(
                x.get("subtask") == d["subtask"] for x in accumulated_subtasks
            ):
                accumulated_subtasks.append(d)

    # Use dataset's next episode index (for resume support)
    dataset.create_episode_buffer(episode_index=None)
    for i in range(len(observations)):
        o = observations[i]
        # LeRobot frame: observation images (front=2, wrist=3), state, action, task; resize to image_size
        rgb = o["rgb"]
        n_cams = len(rgb) if hasattr(rgb, "__len__") else 0
        front = rgb[2] if n_cams > 2 else rgb[0]
        wrist = rgb[3] if n_cams > 3 else (rgb[0] if n_cams else np.zeros((args.image_size, args.image_size, 3), dtype=np.uint8))
        size = (args.image_size, args.image_size)
        front = cv2.resize(front, size, interpolation=cv2.INTER_AREA) if front.shape[:2] != size else front
        wrist = cv2.resize(wrist, size, interpolation=cv2.INTER_AREA) if wrist.shape[:2] != size else wrist

        frame = {
            "observation.images.front": front,
            "observation.images.wrist": wrist,
            "observation.state": state_7[i] if i < len(state_7) else state_7[-1],
            "action": actions[i],
            "task": instruction,
        }
        if args.annotate_subtasks and subtask_index_per_frame is not None and i < len(subtask_index_per_frame):
            # shape (1,) for LeRobot v3 scalar feature
            frame["subtask_index"] = np.array([subtask_index_per_frame[i]], dtype=np.int64)
        dataset.add_frame(frame)
    dataset.save_episode()
    env.close()


def main():
    args = get_args()
    logger = get_logger()
    ensure_lerobot()

    repo_id = args.repo_id or f"jadechoghari/{args.task_name}"
    root = args.save_dir
    dataset = get_or_create_dataset(
        repo_id, root, args.fps, args.annotate_subtasks, logger, image_size=args.image_size
    )
    accumulated_subtasks = []

    for k in tqdm(range(args.n_sample)):
        episode_index = args.start_id + k
        try:
            n_ep = dataset.meta.total_episodes if hasattr(dataset.meta, "total_episodes") else 0
            if n_ep >= args.max_episode:
                logger.info("Max episodes reached, stopping")
                break
            generate_trajectory_lerobot(args, episode_index, logger, dataset, accumulated_subtasks)
        except Exception as e:
            logger.error("%s", e)
            traceback.print_exc()
            continue

    dataset.finalize()

    # Remove leftover images/ folder when using videos (LeRobot only deletes per-episode dirs after encoding)
    dataset_root = os.path.join(root, repo_id)
    if hasattr(dataset.meta, "video_keys") and len(dataset.meta.video_keys) > 0:
        images_dir = os.path.join(dataset_root, "images")
        if os.path.isdir(images_dir):
            shutil.rmtree(images_dir, ignore_errors=True)
            logger.info("Removed temporary images/ folder (data is in videos/)")

    if args.annotate_subtasks and accumulated_subtasks:
        write_subtasks_parquet(dataset_root, accumulated_subtasks, logger)

    if args.push_to_hub:
        logger.info("Pushing dataset to Hugging Face Hub: %s", repo_id)
        try:
            dataset.push_to_hub(private=args.private)
            logger.info("Pushed to https://huggingface.co/datasets/%s", repo_id)
        except Exception as e:
            logger.error("Push to hub failed: %s", e)
            traceback.print_exc()

    logger.info("Done. Dataset at %s", os.path.join(root, repo_id.replace("/", os.sep)))


if __name__ == "__main__":
    main()

# Copyright 2026 The StageVLN Authors.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Closed-loop evaluation of StageVLN on R2R-CE and RxR-CE (Habitat 0.2.4).

At inference time StageVLN is a standard Qwen3.5 vision-language model: the geometry
teacher, alignment projectors and trajectory heads are used only during training and are
not part of the model checkpoint. The agent sees the instruction, up to eight
historical RGB frames sampled uniformly over the trajectory, and the current RGB frame,
and greedily decodes one of MOVE_FORWARD / TURN_LEFT / TURN_RIGHT / STOP per step.

Each rank appends one JSON line per finished episode to ``<output_path>/result.json``.
Finished episodes are skipped when the same command is run again, so an interrupted
evaluation can be resumed. ``print_metrics.py`` aggregates the file.
"""

import argparse
import json
import os
import random
import re
import time
from typing import List

import numpy as np
import torch
import tqdm
import transformers
from packaging.version import Version
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, Qwen3_5ForConditionalGeneration

import habitat
from habitat import Env
from habitat.config.default import get_config as get_habitat_config
from habitat.config.default_structured_configs import (
    CollisionsMeasurementConfig,
    FogOfWarConfig,
    TopDownMapMeasurementConfig,
)
from habitat.utils.visualizations.utils import images_to_video, observations_to_image

from habitat_extensions import measures, task  # noqa: F401  (registers VLN-CE measures and the RxR dataset)
from utils.dist import get_rank, get_world_size, init_distributed_mode, is_dist_avail_and_initialized
from utils.metrics import format_summary, load_episode_results, summarize

MIN_TRANSFORMERS_VERSION = Version("5.3.0")
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1605632
ACTION_NAMES = ("STOP", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT")  # Habitat action ids 0..3
MAX_NEW_TOKENS = 24

# The prompt is kept verbatim from training (including its wording).
VLN_SYSTEM_PROMPT = (
    "You are a visual language navigation model, and your should go to the locations "
    "to complete the given task. Compare the observation and instruction to infer "
    "your current progress, and then select the correct direction from the candidates "
    "to go to the target location and finish the task."
)


def build_vln_context(instruction: str) -> str:
    return (
        "These images are your historical observations and your current observation.\n"
        f" Your task is to {instruction} \n"
        " You should take one of the following actions:\n"
        " MOVE_FORWARD\n TURN_LEFT\n TURN_RIGHT\n STOP."
    )


def build_vln_messages(observations: List[Image.Image], instruction: str):
    """Chat messages: system prompt, then all frames (oldest first) followed by the text."""
    if not observations:
        raise ValueError("At least one observation image is required.")
    content = [{"type": "image", "image": image} for image in observations]
    content.append({"type": "text", "text": build_vln_context(instruction)})
    return [[
        {"role": "system", "content": VLN_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]]


def strip_thinking_content(text: str) -> str:
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def parse_vln_action(text: str) -> str:
    """Map generated text to an action name; unparseable output is treated as STOP."""
    text = strip_thinking_content(text).strip().upper()
    for action in ACTION_NAMES:
        if text == action:
            return action
    for action in ACTION_NAMES:
        if action in text:
            return action
    return "STOP"


def history_frame_indices(num_frames: int, num_history: int) -> List[int]:
    """All frames while the history is short; otherwise num_history + 1 frames spread
    uniformly from the first to the current frame (the current frame is always last)."""
    history_len = num_frames - 1
    if history_len <= num_history:
        return list(range(num_frames))
    return np.linspace(0, history_len, num_history + 1, dtype=int).tolist()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def patch_qwen3_5_flash_attention():
    """Qwen3.5 passes 3-D (multimodal RoPE) position ids. Prevent FlashAttention-2 from
    mistaking them for packed sequences, which would corrupt attention."""
    try:
        import transformers.modeling_flash_attention_utils as flash_attention_utils
    except ImportError:
        return
    if getattr(flash_attention_utils, "_stagevln_mrope_patch", False):
        return
    original_is_packed_sequence = flash_attention_utils._is_packed_sequence

    def patched_is_packed_sequence(position_ids, batch_size):
        if position_ids is not None and getattr(position_ids, "ndim", None) == 3:
            return False
        return original_is_packed_sequence(position_ids, batch_size)

    flash_attention_utils._is_packed_sequence = patched_is_packed_sequence
    flash_attention_utils._stagevln_mrope_patch = True


class StageVLNPolicy:
    """Greedy single-step action prediction with a StageVLN (Qwen3.5) checkpoint."""

    def __init__(self, model_path: str, device: str):
        if Version(transformers.__version__) < MIN_TRANSFORMERS_VERSION:
            raise RuntimeError(
                f"Qwen3.5 requires transformers>={MIN_TRANSFORMERS_VERSION}, "
                f"found {transformers.__version__}."
            )
        patch_qwen3_5_flash_attention()
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map={"": device},
            attn_implementation="flash_attention_2",
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
        self.processor = AutoProcessor.from_pretrained(
            model_path, max_pixels=MAX_PIXELS, min_pixels=MIN_PIXELS, padding_side="left"
        )
        self.device = self.model.device
        self.debug = bool(os.environ.get("VLN_EVAL_DEBUG"))

    def act(self, observations: List[Image.Image], instruction: str) -> str:
        messages = build_vln_messages(observations, instruction)
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.processor(
            text=text, images=list(observations), videos=None, padding=True, return_tensors="pt"
        )
        inputs = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                do_sample=False,
                temperature=0,
                top_p=None,
                num_beams=1,
                max_new_tokens=MAX_NEW_TOKENS,
                use_cache=True,
            )
        generated = [out[len(inp):] for inp, out in zip(inputs["input_ids"], output_ids)]
        answers = self.processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        action = parse_vln_action(answers[0])
        if self.debug:
            print(f"[EVAL_DEBUG] n_imgs={len(observations)} raw={answers!r} -> {[action]}", flush=True)
        return action


def _peak_memory_mb(device):
    if not torch.cuda.is_available():
        return 0.0, 0.0
    torch.cuda.synchronize(device)
    return (torch.cuda.max_memory_allocated(device) / 1024 ** 2,
            torch.cuda.max_memory_reserved(device) / 1024 ** 2)


class VLNEvaluator:
    def __init__(self, args: argparse.Namespace, policy: StageVLNPolicy):
        self.args = args
        self.policy = policy
        self.device = policy.device
        self.rank = get_rank()
        self.world_size = get_world_size()
        self.scene_filter = set(args.scene_ids) if args.scene_ids else None
        os.makedirs(args.output_path, exist_ok=True)
        self.result_path = os.path.join(args.output_path, "result.json")

        self.config = get_habitat_config(args.habitat_config_path)
        with habitat.config.read_write(self.config):
            self.config.habitat.dataset.split = args.eval_split
            if self.scene_filter is not None:
                self.config.habitat.dataset.content_scenes = sorted(self.scene_filter)
            if torch.cuda.is_available():
                self.config.habitat.simulator.habitat_sim_v0.gpu_device_id = args.local_rank
            extra_measurements = {"collisions": CollisionsMeasurementConfig()}
            if args.save_video:
                extra_measurements["top_down_map"] = TopDownMapMeasurementConfig(
                    map_padding=3,
                    map_resolution=1024,
                    draw_source=True,
                    draw_border=True,
                    draw_shortest_path=True,
                    draw_view_points=True,
                    draw_goal_positions=True,
                    draw_goal_aabbs=True,
                    fog_of_war=FogOfWarConfig(draw=True, visibility_dist=5.0, fov=90),
                )
            self.config.habitat.task.measurements.update(extra_measurements)

    def _finished_episodes(self):
        done = set()
        if os.path.exists(self.result_path):
            rows, _ = load_episode_results(self.result_path)
            for row in rows:
                done.add((row["scene_id"], str(row["episode_id"]), row["episode_instruction"]))
        return done

    def run(self) -> int:
        env = Env(config=self.config)
        episodes_by_scene = {}
        for episode in env.episodes:
            episodes_by_scene.setdefault(episode.scene_id, []).append(episode)
        if not episodes_by_scene:
            raise ValueError(f"No episodes found for split {self.args.eval_split!r}.")
        done = self._finished_episodes()
        video_dir = os.path.join(self.args.output_path, "videos")
        num_new = 0

        for scene in sorted(episodes_by_scene):
            scene_id = scene.split("/")[-2]
            if self.scene_filter is not None and scene_id not in self.scene_filter:
                continue
            # Each rank takes a disjoint stride of every scene's episodes.
            scene_episodes = episodes_by_scene[scene][self.rank::self.world_size]
            if self.args.max_episodes_per_scene > 0:
                scene_episodes = scene_episodes[: self.args.max_episodes_per_scene]

            for episode in tqdm.tqdm(scene_episodes, desc=f"scene {scene_id}"):
                instruction = episode.instruction.instruction_text
                if (scene_id, str(episode.episode_id), instruction) in done:
                    continue
                print(f"[eval][rank {self.rank}] scene={scene_id} episode={episode.episode_id}", flush=True)

                env.current_episode = episode
                observations = env.reset()
                save_video = self.args.save_video and random.random() < self.args.save_video_ratio
                video_frames, frames = [], []
                step_id = 0
                step_times_ms = []
                peak_alloc = peak_reserved = 0.0
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(self.device)
                episode_t0 = time.perf_counter()

                while not env.episode_over:
                    frames.append(Image.fromarray(observations["rgb"]).convert("RGB"))
                    info = env.get_metrics()
                    images = [frames[i] for i in history_frame_indices(len(frames), self.args.num_history)]

                    step_t0 = time.perf_counter()
                    action_name = self.policy.act(images, instruction)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize(self.device)
                    step_times_ms.append((time.perf_counter() - step_t0) * 1000)
                    alloc, reserved = _peak_memory_mb(self.device)
                    peak_alloc, peak_reserved = max(peak_alloc, alloc), max(peak_reserved, reserved)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    if save_video and info.get("top_down_map") is not None:
                        video_frames.append(observations_to_image({"rgb": observations["rgb"]}, info))

                    action = ACTION_NAMES.index(action_name)
                    if step_id >= self.args.max_steps:
                        action = 0  # force STOP once the step budget is used up
                    observations = env.step(action)
                    step_id += 1

                metrics = env.get_metrics()
                if save_video:
                    os.makedirs(video_dir, exist_ok=True)
                    images_to_video(video_frames, video_dir, f"{scene_id}_{episode.episode_id}", fps=6, quality=9)
                result = {
                    "scene_id": scene_id,
                    "episode_id": episode.episode_id,
                    "success": metrics["success"],
                    "spl": metrics["spl"],
                    "os": metrics["oracle_success"],
                    "ne": metrics["distance_to_goal"],
                    **({"ndtw": metrics["ndtw"]} if "ndtw" in metrics else {}),
                    "steps": step_id,
                    "episode_instruction": instruction,
                    **({"language": episode.instruction.language}
                       if getattr(episode.instruction, "language", None) else {}),
                    "peak_alloc_mb": peak_alloc,
                    "peak_reserved_mb": peak_reserved,
                    "mean_step_ms": float(np.mean(step_times_ms)) if step_times_ms else 0.0,
                    "episode_time_s": time.perf_counter() - episode_t0,
                }
                with open(self.result_path, "a") as f:
                    f.write(json.dumps(result) + "\n")
                num_new += 1

        env.close()
        return num_new


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_path", required=True, help="Local checkpoint directory or Hugging Face repo id.")
    parser.add_argument("--habitat_config_path", default="config/vln_r2r.yaml")
    parser.add_argument("--eval_split", default="val_unseen")
    parser.add_argument("--output_path", default="results/stagevln_r2r_val_unseen")
    parser.add_argument("--num_history", type=int, default=8, help="Number of historical frames (paper: 8).")
    parser.add_argument("--max_steps", type=int, default=400, help="STOP is forced after this many steps.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scene_ids", nargs="*", default=None, help="Only evaluate these scenes.")
    parser.add_argument("--max_episodes_per_scene", type=int, default=0, help="0 = all (use >0 for smoke tests).")
    parser.add_argument("--save_video", action="store_true")
    parser.add_argument("--save_video_ratio", type=float, default=0.2, help="Fraction of episodes to render.")
    # Filled in by init_distributed_mode() when launched with torchrun.
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dist_url", default="env://")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    init_distributed_mode(args)

    policy = StageVLNPolicy(args.model_path, device=f"cuda:{args.local_rank}")
    num_new = VLNEvaluator(args, policy).run()
    print(f"[eval][rank {get_rank()}] finished {num_new} new episodes", force=True)

    if is_dist_avail_and_initialized():
        torch.distributed.barrier()
    if get_rank() == 0:
        result_path = os.path.join(args.output_path, "result.json")
        rows, _ = load_episode_results(result_path)
        summary = summarize(rows)
        print(format_summary(summary, title=f"Metrics for {result_path}"))
        with open(os.path.join(args.output_path, "metrics.json"), "w") as f:
            json.dump(summary, f, indent=2)
    if is_dist_avail_and_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

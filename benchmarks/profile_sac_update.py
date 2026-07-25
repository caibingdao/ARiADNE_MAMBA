#!/usr/bin/env python3
"""Deterministic learner-only SAC benchmark with CSV and Kineto trace output."""

import argparse
import csv
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from driver import network_kwargs, sac_update
from model import PolicyNet, QNet
from parameter import (
    EMBEDDING_DIM,
    K_SIZE,
    NODE_INPUT_DIM,
    NODE_PADDING_SIZE,
)
from replay_buffer import (
    EpisodeTrajectory,
    TrajectoryReplayBuffer,
    TrajectoryStep,
)
from training_profiler import TrainingProfiler, profile_section


CSV_FIELDS = [
    "git_commit",
    "timestamp",
    "batch_size",
    "sequence_length",
    "checkpoint",
    "bf16",
    "graph_batch_size",
    "skip_padding",
    "trim_nodes",
    "reuse_q_forward",
    "union_history",
    "non_blocking",
    "workers",
    "warmup_updates",
    "measured_updates",
    "mean_update_ms",
    "p50_update_ms",
    "p95_update_ms",
    "history_graph_encode_ms",
    "mamba_ms",
    "h2d_ms",
    "policy_ms",
    "target_ms",
    "q1_ms",
    "q2_ms",
    "peak_allocated_mib",
    "peak_reserved_mib",
    "samples_per_second",
    "oom",
    "notes",
]


def parse_bool(value):
    value = value.lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean: {value}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--sequence-length", type=int, required=True)
    parser.add_argument("--checkpoint", type=parse_bool, default=True)
    parser.add_argument("--bf16", type=parse_bool, default=False)
    parser.add_argument("--graph-batch-size", type=int, default=16)
    parser.add_argument("--skip-padding", type=parse_bool, default=False)
    parser.add_argument("--trim-nodes", type=parse_bool, default=False)
    parser.add_argument("--reuse-q-forward", type=parse_bool, default=False)
    parser.add_argument("--union-history", type=parse_bool, default=False)
    parser.add_argument("--non-blocking", type=parse_bool, default=False)
    parser.add_argument("--kineto", type=parse_bool, default=True)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--warmup-updates", type=int, default=20)
    parser.add_argument("--measured-updates", type=int, default=50)
    parser.add_argument("--nodes", type=int, default=NODE_PADDING_SIZE)
    parser.add_argument("--valid-nodes", type=int, default=180)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def make_observation(step, node_count, valid_nodes):
    generator = torch.Generator().manual_seed(1000 + step)
    node_inputs = torch.randn(
        node_count,
        NODE_INPUT_DIM,
        generator=generator,
    )
    node_padding_mask = torch.ones(1, node_count, dtype=torch.bool)
    node_padding_mask[:, :valid_nodes] = False
    edge_mask = torch.ones(node_count, node_count, dtype=torch.bool)
    diagonal = torch.arange(valid_nodes)
    edge_mask[diagonal, diagonal] = 0
    current_index = torch.tensor([[step % valid_nodes]], dtype=torch.long)
    current_edge = (
        torch.arange(K_SIZE, dtype=torch.long)
        .remainder(valid_nodes)
        .reshape(K_SIZE, 1)
    )
    edge_padding_mask = torch.zeros(1, K_SIZE, dtype=torch.bool)
    return (
        node_inputs,
        node_padding_mask,
        edge_mask,
        current_index,
        current_edge,
        edge_padding_mask,
    )


def make_replay(
    sequence_length,
    node_count,
    valid_nodes,
    use_union_history_collate=False,
):
    episode_length = max(sequence_length + 4, 20)
    observations = [
        make_observation(step, node_count, valid_nodes)
        for step in range(episode_length + 1)
    ]
    episode = EpisodeTrajectory(episode_id=1)
    for step in range(episode_length):
        episode.append(
            TrajectoryStep(
                observation=observations[step],
                action=step % K_SIZE,
                reward=float(step % 7) / 10.0,
                next_observation=observations[step + 1],
                robot_pose=torch.tensor(
                    [float(step), float(-step), step / 20.0]
                ),
                delta_coverage=0.001 * step,
                delta_frontier=(step % 5) - 2,
                done=step == episode_length - 1,
                step_index=step,
            )
        )
    replay = TrajectoryReplayBuffer(
        capacity_steps=episode_length,
        use_union_history_collate=use_union_history_collate,
    )
    replay.add_episode(episode)
    return replay


def metric(summary, name, stat="mean"):
    return summary.get(name, {}).get(stat, float("nan"))


def append_csv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def build_training_state(device, sequence_length, args):
    kwargs = network_kwargs()
    kwargs["mamba_seq_len"] = sequence_length
    kwargs["history_graph_batch_size"] = args.graph_batch_size
    kwargs["skip_padded_history_graphs"] = args.skip_padding
    kwargs["trim_history_graph_nodes"] = args.trim_nodes
    kwargs["use_history_checkpoint"] = args.checkpoint
    policy = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM, **kwargs).to(device)
    q1 = QNet(NODE_INPUT_DIM, EMBEDDING_DIM, **kwargs).to(device)
    q2 = QNet(NODE_INPUT_DIM, EMBEDDING_DIM, **kwargs).to(device)
    target_q1 = QNet(NODE_INPUT_DIM, EMBEDDING_DIM, **kwargs).to(device)
    target_q2 = QNet(NODE_INPUT_DIM, EMBEDDING_DIM, **kwargs).to(device)
    target_q1.load_state_dict(q1.state_dict())
    target_q2.load_state_dict(q2.state_dict())
    target_q1.eval()
    target_q2.eval()
    log_alpha = torch.tensor([-2.0], device=device, requires_grad=True)
    return {
        "policy_net": policy,
        "q_net1": q1,
        "q_net2": q2,
        "target_q_net1": target_q1,
        "target_q_net2": target_q2,
        "policy_optimizer": optim.Adam(policy.parameters(), lr=1e-5),
        "q_net1_optimizer": optim.Adam(q1.parameters(), lr=1e-5),
        "q_net2_optimizer": optim.Adam(q2.parameters(), lr=1e-5),
        "log_alpha": log_alpha,
        "log_alpha_optimizer": optim.Adam([log_alpha], lr=1e-4),
        "entropy_target": 0.05 * (-np.log(1 / K_SIZE)),
        "use_bf16": args.bf16,
        "check_finite": True,
        "reuse_current_q_forward": args.reuse_q_forward,
    }


def run_update(replay, args, device, state, profiler):
    with profiler.profile_update():
        batch = replay.sample_aligned_transitions(
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            seed=123456,
        )
        with profile_section("batch_to_device_ms"):
            batch = batch.to(
                device,
                non_blocking=args.non_blocking,
            )
        with profile_section("total_sac_update_ms"):
            sac_update(
                **state,
                observation=list(batch.observations),
                action=batch.actions,
                reward=batch.rewards,
                done=batch.dones,
                next_observation=list(batch.next_observations),
                current_history=batch.current_history,
                next_history=batch.next_history,
            )
    del batch


def main():
    args = parse_args()
    if args.workers != 0:
        raise ValueError(
            "The learner-only baseline requires --workers 0. "
            "Use the worker-competition benchmark for active actors."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    if not 0 < args.valid_nodes <= args.nodes:
        raise ValueError("--valid-nodes must be in [1, --nodes]")

    random.seed(20260725)
    np.random.seed(20260725)
    torch.manual_seed(20260725)
    torch.cuda.manual_seed_all(20260725)
    device = torch.device("cuda")

    replay = make_replay(
        args.sequence_length,
        args.nodes,
        args.valid_nodes,
        use_union_history_collate=args.union_history,
    )
    state = build_training_state(device, args.sequence_length, args)
    profiler = TrainingProfiler(
        enabled=True,
        warmup_updates=args.warmup_updates,
        active_updates=args.measured_updates,
        log_interval=max(args.measured_updates, 1),
        device=device,
    )
    trace_path = args.output.with_suffix(".trace.json")
    oom = False
    notes = "Kineto trace enabled" if args.kineto else "CUDA Event timing"

    try:
        for _ in range(args.warmup_updates):
            run_update(replay, args, device, state, profiler)

        if args.kineto:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(
                activities=activities,
                profile_memory=True,
                record_shapes=False,
                with_stack=False,
            ) as kineto:
                for _ in range(args.measured_updates):
                    run_update(replay, args, device, state, profiler)
                    kineto.step()
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            kineto.export_chrome_trace(str(trace_path))
        else:
            for _ in range(args.measured_updates):
                run_update(replay, args, device, state, profiler)
    except torch.cuda.OutOfMemoryError as exc:
        oom = True
        notes = f"OOM: {str(exc).replace(chr(10), ' ')}"
        torch.cuda.empty_cache()

    summary = profiler.summary()
    update_mean = metric(summary, "total_sac_update_ms")
    row = {
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
        ).strip(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "checkpoint": args.checkpoint,
        "bf16": args.bf16,
        "graph_batch_size": args.graph_batch_size,
        "skip_padding": args.skip_padding,
        "trim_nodes": args.trim_nodes,
        "reuse_q_forward": args.reuse_q_forward,
        "union_history": args.union_history,
        "non_blocking": args.non_blocking,
        "workers": args.workers,
        "warmup_updates": args.warmup_updates,
        "measured_updates": profiler.measured_updates,
        "mean_update_ms": update_mean,
        "p50_update_ms": metric(summary, "total_sac_update_ms", "p50"),
        "p95_update_ms": metric(summary, "total_sac_update_ms", "p95"),
        "history_graph_encode_ms": metric(
            summary, "history_graph_encode_ms"
        ),
        "mamba_ms": metric(summary, "mamba_forward_ms"),
        "h2d_ms": metric(summary, "batch_to_device_ms"),
        "policy_ms": metric(summary, "policy_current_forward_ms")
        + metric(summary, "policy_backward_ms"),
        "target_ms": metric(summary, "target_forward_ms"),
        "q1_ms": metric(summary, "q1_forward_backward_ms"),
        "q2_ms": metric(summary, "q2_forward_backward_ms"),
        "peak_allocated_mib": metric(summary, "peak_allocated_mib"),
        "peak_reserved_mib": metric(summary, "peak_reserved_mib"),
        "samples_per_second": (
            args.batch_size * 1000.0 / update_mean
            if update_mean and not oom
            else float("nan")
        ),
        "oom": oom,
        "notes": notes,
    }
    append_csv(args.output, row)
    print(json.dumps(row, indent=2, ensure_ascii=False))
    if not oom and args.kineto:
        print(f"trace: {trace_path}")


if __name__ == "__main__":
    main()

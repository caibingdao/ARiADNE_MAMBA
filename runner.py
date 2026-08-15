import torch
import ray
from model import PolicyNet
from models.rollout_history_cache import RolloutHistoryCache
from worker import Worker
from parameter import *


def validate_runner_resource_config(
    num_meta_agents=NUM_META_AGENT,
    runner_gpu_fraction=RUNNER_GPU_FRACTION,
    rollout_gpu_capacity=RAY_ROLLOUT_GPUS,
):
    if isinstance(num_meta_agents, bool) or not isinstance(
        num_meta_agents,
        int,
    ):
        raise ValueError(
            "NUM_META_AGENT must be a positive integer, "
            f"got {num_meta_agents!r}"
        )
    if num_meta_agents <= 0:
        raise ValueError(
            f"NUM_META_AGENT must be > 0, got {num_meta_agents}"
        )
    if isinstance(runner_gpu_fraction, bool) or not isinstance(
        runner_gpu_fraction,
        (int, float),
    ):
        raise ValueError(
            "RUNNER_GPU_FRACTION must be a positive number, "
            f"got {runner_gpu_fraction!r}"
        )
    if runner_gpu_fraction <= 0:
        raise ValueError(
            "RUNNER_GPU_FRACTION must be > 0, "
            f"got {runner_gpu_fraction}"
        )
    if isinstance(rollout_gpu_capacity, bool) or not isinstance(
        rollout_gpu_capacity,
        (int, float),
    ):
        raise ValueError(
            "RAY_ROLLOUT_GPUS must be a positive number, "
            f"got {rollout_gpu_capacity!r}"
        )
    if rollout_gpu_capacity <= 0:
        raise ValueError(
            "RAY_ROLLOUT_GPUS must be > 0, "
            f"got {rollout_gpu_capacity}"
        )

    total_runner_gpu = num_meta_agents * runner_gpu_fraction
    if total_runner_gpu > rollout_gpu_capacity:
        raise ValueError(
            "Invalid Ray GPU allocation: NUM_META_AGENT "
            f"({num_meta_agents}) * RUNNER_GPU_FRACTION "
            f"({runner_gpu_fraction}) = {total_runner_gpu}, "
            f"which must be <= RAY_ROLLOUT_GPUS ({rollout_gpu_capacity})"
        )
    return total_runner_gpu


validate_runner_resource_config()


class Runner(object):
    def __init__(
        self,
        meta_agent_id,
        use_mamba=None,
        use_rollout_history_cache=None,
    ):
        self.meta_agent_id = meta_agent_id
        self.use_mamba = USE_MAMBA if use_mamba is None else use_mamba
        if use_rollout_history_cache is None:
            self.use_rollout_history_cache = (
                USE_ROLLOUT_HISTORY_CACHE and self.use_mamba
            )
        else:
            self.use_rollout_history_cache = use_rollout_history_cache
        if self.use_rollout_history_cache and not self.use_mamba:
            raise ValueError(
                "USE_ROLLOUT_HISTORY_CACHE=True requires USE_MAMBA=True"
            )
        requires_cuda = USE_GPU or self.use_mamba
        if requires_cuda and not torch.cuda.is_available():
            raise RuntimeError(
                "GPU rollout is required when USE_GPU or USE_MAMBA is enabled"
            )
        self.device = (
            torch.device('cuda') if requires_cuda else torch.device('cpu')
        )
        self.local_network = PolicyNet(
            NODE_INPUT_DIM,
            EMBEDDING_DIM,
            use_mamba=self.use_mamba,
            mamba_seq_len=MAMBA_SEQ_LEN,
            mamba_d_model=MAMBA_D_MODEL,
            mamba_d_state=MAMBA_D_STATE,
            mamba_d_conv=MAMBA_D_CONV,
            mamba_expand=MAMBA_EXPAND,
            fusion_hidden_dim=FUSION_HIDDEN_DIM,
            action_embedding_dim=ACTION_EMBEDDING_DIM,
            history_graph_batch_size=HISTORY_GRAPH_BATCH_SIZE,
            skip_padded_history_graphs=SKIP_PADDED_HISTORY_GRAPHS,
            trim_history_graph_nodes=TRIM_HISTORY_GRAPH_NODES,
            use_history_checkpoint=USE_HISTORY_CHECKPOINT,
        )
        self.local_network.to(self.device)
        self.policy_version = 0
        self.rollout_history_cache = None
        if self.use_rollout_history_cache:
            self.rollout_history_cache = RolloutHistoryCache(
                sequence_length=self.local_network.mamba_seq_len,
                graph_embedding_dim=(
                    self.local_network
                    .history_encoder
                    .graph_embedding_dim
                ),
                token_dim=self.local_network.mamba_d_model,
            )

    def get_weights(self):
        return self.local_network.state_dict()

    def get_runtime_resources(self):
        return {
            "device_type": self.device.type,
            "ray_gpu_ids": ray.get_gpu_ids(),
            "use_rollout_history_cache": self.use_rollout_history_cache,
        }

    def set_policy_net_weights(self, weights):
        self.local_network.load_state_dict(weights)
        self.policy_version += 1
        if self.rollout_history_cache is not None:
            self.rollout_history_cache.on_policy_update(
                self.policy_version
            )

    def do_job(self, episode_number):
        save_img = True if episode_number % SAVE_IMG_GAP == 0 else False
        # save_img = True
        worker = Worker(
            self.meta_agent_id,
            self.local_network,
            episode_number,
            device=self.device,
            save_image=save_img,
            rollout_history_cache=self.rollout_history_cache,
            policy_version=self.policy_version,
        )
        worker.run_episode()

        job_results = worker.episode_buffer
        perf_metrics = worker.perf_metrics
        trajectory = worker.trajectory
        return job_results, perf_metrics, trajectory

    def job(self, weights_set, episode_number):
        print("starting episode {} on metaAgent {}".format(episode_number, self.meta_agent_id))
        # set the local weights to the global weight values from the master network
        self.set_policy_net_weights(weights_set[0])

        job_results, metrics, trajectory = self.do_job(episode_number)

        info = {"id": self.meta_agent_id, "episode_number": episode_number}

        return job_results, metrics, trajectory, info


ACTIVE_RUNNER_GPU_FRACTION = (
    RUNNER_GPU_FRACTION if USE_GPU or USE_MAMBA else 0.0
)


@ray.remote(num_cpus=1, num_gpus=ACTIVE_RUNNER_GPU_FRACTION)
class RLRunner(Runner):
    def __init__(
        self,
        meta_agent_id,
        use_mamba=None,
        use_rollout_history_cache=None,
    ):
        super().__init__(
            meta_agent_id,
            use_mamba=use_mamba,
            use_rollout_history_cache=use_rollout_history_cache,
        )


if __name__ == '__main__':
    ray.init()
    runner = RLRunner.remote(0)
    job_id = runner.do_job.remote(1)
    out = ray.get(job_id)
    print(out[1])

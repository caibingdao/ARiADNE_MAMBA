import torch

from env import Env
from agent import Agent
from utils import *
from model import PolicyNet
from replay_buffer import (
    EpisodeTrajectory,
    TrajectoryStep,
    build_history_sequence,
    detach_observation,
)
from temporal_features import (
    adaptive_local_completion_reward,
    build_transition_feature,
    local_frontier_persistence,
    local_frontiers,
)

if not os.path.exists(gifs_path):
    os.makedirs(gifs_path)


class Worker:
    def __init__(
        self,
        meta_agent_id,
        policy_net,
        global_step,
        device='cpu',
        save_image=False,
        rollout_history_cache=None,
        policy_version=0,
    ):
        self.meta_agent_id = meta_agent_id
        self.global_step = global_step
        self.save_image = save_image
        self.device = device
        self.rollout_history_cache = rollout_history_cache
        self.policy_version = policy_version

        self.env = Env(global_step, plot=self.save_image)
        self.robot = Agent(policy_net, self.device, self.save_image)

        self.episode_buffer = []
        self.perf_metrics = dict()
        for i in range(15):
            self.episode_buffer.append([])

        self.use_mamba = getattr(policy_net, "use_mamba", False)
        self.trajectory = (
            EpisodeTrajectory(episode_id=global_step)
            if COLLECT_TRAJECTORY or self.use_mamba
            else None
        )
        if self.rollout_history_cache is not None and not self.use_mamba:
            raise ValueError(
                "Rollout history cache requires a Mamba policy"
            )
        self.robot_heading = 0.0
        self.previous_action_angle = None
        self.temporal_metric_values = {
            'mean_local_frontier_count': [],
            'mean_local_frontier_persistence': [],
            'mean_local_frontier_completion': [],
            'mean_local_completion_reward': [],
            'mean_delta_coverage': [],
            'mean_delta_frontier': [],
            'mean_step_distance': [],
            'mean_abs_action_turn_angle': [],
            'lambda_local_reward': [],
        }

    def run_episode(self):
        if self.rollout_history_cache is not None:
            parameter = next(self.robot.policy_net.parameters())
            self.rollout_history_cache.start_episode(
                episode_id=self.global_step,
                policy_version=self.policy_version,
                device=parameter.device,
                dtype=parameter.dtype,
                use_mamba=self.use_mamba,
                sequence_length=self.robot.policy_net.mamba_seq_len,
                raw_feature_dim=(
                    self.robot.policy_net
                    .history_encoder
                    .raw_feature_dim
                ),
                token_dim=self.robot.policy_net.mamba_d_model,
            )

        try:
            return self._run_episode()
        finally:
            if (
                self.rollout_history_cache is not None
                and self.rollout_history_cache.active
            ):
                self.rollout_history_cache.end_episode(
                    self.global_step
                )

    def _run_episode(self):
        done = False
        self.robot.update_planning_state(self.env.belief_info, self.env.robot_location)
        observation = self.robot.get_observation()

        if self.save_image:
            self.robot.plot_env()
            self.env.plot_env(0)

        for i in range(MAX_EPISODE_STEP):

            current_observation = observation
            if not self.use_mamba:
                self.save_observation(current_observation)

            coverage_before = self.env.get_exploration_rate()
            position_before = self.env.robot_location.copy()
            heading_before = self.robot_heading
            frontiers_before = get_frontier_in_map(self.env.belief_info)
            frontier_before = len(frontiers_before)
            local_frontiers_before = local_frontiers(
                frontiers_before,
                position_before,
                LOCAL_FRONTIER_RADIUS,
            )
            local_frontier_count = len(local_frontiers_before)

            if self.rollout_history_cache is not None:
                next_location, action_index = self.robot.select_next_waypoint_cached(
                    observation,
                    history_cache=self.rollout_history_cache,
                    episode_id=self.global_step,
                    policy_version=self.policy_version,
                    decision_step=i,
                )
            else:
                history_batch = None
                if self.use_mamba:
                    history_batch = build_history_sequence(
                        self.trajectory,
                        sequence_length=MAMBA_SEQ_LEN,
                    )
                    if history_batch is not None:
                        history_batch = history_batch.to(self.device)

                next_location, action_index = self.robot.select_next_waypoint(
                    observation,
                    history_batch=history_batch,
                )
            if not self.use_mamba:
                self.save_action(action_index)

            node = self.robot.node_manager.nodes_dict.find((self.robot.location[0], self.robot.location[1]))
            check = np.array(list(node.data.neighbor_set)).reshape(-1, 2)
            assert next_location[0] + next_location[1] * 1j in check[:, 0] + check[:, 1] * 1j, print(next_location, self.robot.location, node.data.neighbor_set)
            assert next_location[0] != self.robot.location[0] or next_location[1] != self.robot.location[1]

            # Execute a_t.  Every result below compares the captured s_t values
            # above with the updated s_(t+1) map and robot position.
            reward = self.env.step(next_location)
            delta_coverage = self.env.explored_rate - coverage_before
            frontiers_after = get_frontier_in_map(self.env.belief_info)
            frontier_after = len(frontiers_after)
            delta_frontier = frontier_after - frontier_before
            local_persistence = local_frontier_persistence(
                local_frontiers_before,
                frontiers_after,
                FRONTIER_MATCH_TOLERANCE,
            )
            local_reward = adaptive_local_completion_reward(
                local_frontier_count=local_frontier_count,
                persistence=local_persistence,
                lambda_min=LFC_LAMBDA_MIN,
                lambda_max=LFC_LAMBDA_MAX,
                frontier_half_saturation=LFC_FRONTIER_F0,
            )
            reward += local_reward.reward
            transition_feature = build_transition_feature(
                position_before=position_before,
                position_after=self.env.robot_location,
                heading_before=heading_before,
                previous_action_angle=self.previous_action_angle,
                delta_coverage=delta_coverage,
                delta_frontier=delta_frontier,
                local_frontier_count=local_frontier_count,
                local_persistence=local_persistence,
                distance_max=TEMPORAL_DISTANCE_MAX,
                delta_frontier_scale=DELTA_FRONTIER_SCALE,
                local_frontier_max=F_LOC_MAX,
            )

            self.robot.update_planning_state(self.env.belief_info, self.env.robot_location)
            if self.robot.utility.sum() == 0:
                done = True
                reward += 20
            if not self.use_mamba:
                self.save_reward_done(reward, done)

            observation = self.robot.get_observation()
            if not self.use_mamba:
                self.save_next_observations(observation)

            self.temporal_metric_values['mean_local_frontier_count'].append(
                local_frontier_count
            )
            self.temporal_metric_values[
                'mean_local_frontier_persistence'
            ].append(local_persistence)
            self.temporal_metric_values[
                'mean_local_frontier_completion'
            ].append(local_reward.completion)
            self.temporal_metric_values[
                'mean_local_completion_reward'
            ].append(local_reward.reward)
            self.temporal_metric_values['mean_delta_coverage'].append(
                delta_coverage
            )
            self.temporal_metric_values['mean_delta_frontier'].append(
                delta_frontier
            )
            self.temporal_metric_values['mean_step_distance'].append(
                transition_feature.step_distance
            )
            self.temporal_metric_values[
                'mean_abs_action_turn_angle'
            ].append(abs(transition_feature.action_turn_angle))
            self.temporal_metric_values['lambda_local_reward'].append(
                local_reward.weight
            )

            if self.trajectory is not None:
                self.trajectory.append(
                    TrajectoryStep(
                        observation=detach_observation(
                            current_observation
                        ),
                        action=int(action_index.item()),
                        reward=float(reward),
                        next_observation=detach_observation(observation),
                        temporal_feature=torch.from_numpy(
                            transition_feature.raw_feature.copy()
                        ),
                        done=bool(done),
                        step_index=i,
                    )
                )
            if self.rollout_history_cache is not None:
                (
                    raw_feature,
                    history_token,
                ) = self.robot.policy_net.finalize_rollout_history_token(
                    transition_feature.raw_feature,
                )
                self.rollout_history_cache.append(
                    episode_id=self.global_step,
                    policy_version=self.policy_version,
                    transition_id=i,
                    raw_feature=raw_feature,
                    token=history_token,
                )
            self.previous_action_angle = transition_feature.action_angle
            self.robot_heading = transition_feature.action_angle

            if self.save_image:
                self.robot.plot_env()
                self.env.plot_env(i+1)

            if done:
                break

        # save metrics
        self.perf_metrics['travel_dist'] = self.env.travel_dist
        self.perf_metrics['explored_rate'] = self.env.explored_rate
        self.perf_metrics['success_rate'] = done
        for name, values in self.temporal_metric_values.items():
            self.perf_metrics[name] = float(np.mean(values)) if values else 0.0

        # save gif
        if self.save_image:
            make_gif(gifs_path, self.global_step, self.env.frame_files, self.env.explored_rate)

    def save_observation(self, observation):
        node_inputs, node_padding_mask, edge_mask, current_index, current_edge, edge_padding_mask = observation
        self.episode_buffer[0] += node_inputs
        self.episode_buffer[1] += node_padding_mask.bool()
        self.episode_buffer[2] += edge_mask.bool()
        self.episode_buffer[3] += current_index
        self.episode_buffer[4] += current_edge
        self.episode_buffer[5] += edge_padding_mask.bool()

    def save_action(self, action_index):
        self.episode_buffer[6] += action_index.reshape(1, 1, 1)

    def save_reward_done(self, reward, done):
        self.episode_buffer[7] += torch.FloatTensor([reward]).reshape(1, 1, 1).to(self.device)
        self.episode_buffer[8] += torch.tensor([int(done)]).reshape(1, 1, 1).to(self.device)

    def save_next_observations(self, observation):
        node_inputs, node_padding_mask, edge_mask, current_index, current_edge, edge_padding_mask = observation
        self.episode_buffer[9] += node_inputs
        self.episode_buffer[10] += node_padding_mask.bool()
        self.episode_buffer[11] += edge_mask.bool()
        self.episode_buffer[12] += current_index
        self.episode_buffer[13] += current_edge
        self.episode_buffer[14] += edge_padding_mask.bool()


if __name__ == "__main__":
    torch.manual_seed(4777)
    np.random.seed(4777)
    model = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM)
    # checkpoint = torch.load(model_path + '/checkpoint.pth', map_location='cpu')
    # model.load_state_dict(checkpoint['policy_model'])
    worker = Worker(0, model, 77, save_image=True)
    worker.run_episode()

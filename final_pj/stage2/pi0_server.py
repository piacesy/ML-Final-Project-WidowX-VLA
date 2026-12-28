"""Stage-two policy server with explicit per-episode RNG reset."""
import draccus
from lerobot.common.policies.pi0.modeling_pi0 import PI0Policy
from policy_server_client.websocket_policy_server import WebsocketPolicyServer
from src.agent.configuration_pipeline import TrainPipelineConfig
from src.experiments.policies.policy_wrapper import LeRobotPolicyWrapper
from src.utils.pipeline import set_seed_everywhere


class SeededPolicy(LeRobotPolicyWrapper):
    def select_action(self, element):
        seed = element.pop('_episode_seed', None)
        if seed is not None:
            set_seed_everywhere(int(seed), train=False)
        return super().select_action(element)


@draccus.wrap()
def main(config: TrainPipelineConfig):
    policy = SeededPolicy(pipeline_cfg=config,model_class=PI0Policy)
    WebsocketPolicyServer(policy=policy,host=policy.host,port=policy.port).serve_forever()


if __name__ == '__main__': main()

import torch


class MultiAgentSystem:
    def __init__(self,agent_assignments):self.agent_assignments=agent_assignments
    def get_action(self,obs):return {a:self.agent_assignments[a].get_action(o) for a,o in obs.items()}
    def get_action_logits(self,obs):
        return {a:self.agent_assignments[a].get_action_logits(torch.as_tensor(o,dtype=torch.float32,device=self.agent_assignments[a].device)) for a,o in obs.items()}


def create_env(name,params):
    from .envs.MessageEnv import MessageEnv
    from .envs.PredatorPrey import PredatorPreyEnv
    from .envs.TrafficJunction import TrafficJunctionEnv
    cls={'PredatorPreyEnv':PredatorPreyEnv,'TrafficJunctionEnv':TrafficJunctionEnv}[name]
    env=MessageEnv(cls(**params['env']),**params['msg'])
    a=env.possible_agents[0]
    return env,env.observation_spaces[a].shape[0],env.possible_agents,env.message_space,int(env.env.action_spaces[a].n)

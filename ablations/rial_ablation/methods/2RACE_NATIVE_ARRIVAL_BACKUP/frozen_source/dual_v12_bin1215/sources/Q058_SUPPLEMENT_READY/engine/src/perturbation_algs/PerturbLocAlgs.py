import numpy as np
import torch

from perturbation_algs.PerturbCraftAlgs import BasePerturbCraftAlg


class BasePerturbLocAlg:
    def __init__(self, craft_method: BasePerturbCraftAlg):
        self.craft_method = craft_method

    def perturb(self, obs, model):
        raise NotImplementedError


class FullObsPerturb(BasePerturbLocAlg):
    def perturb(self, obs, model):
        def model_fn(agent_obs):
            action_logits = model.get_action_logits(agent_obs)
            return action_logits.unsqueeze(0)
        return self.craft_method.craft_perturb(model_fn, torch.tensor(obs)).cpu().detach().numpy()


class MessagePerturb(BasePerturbLocAlg):
    def __init__(self, craft_method: BasePerturbCraftAlg, n_agents, env_obs_len, msg_obs_len, k=1):
        super().__init__(craft_method)
        self.n_agents = n_agents
        self.k = k
        self.env_obs_len = env_obs_len
        self.msg_obs_len = msg_obs_len
        self.target_messages = None

    def combine_function(self, original_obs, perturbed_msgs):
        initial_env_obs = original_obs[:self.env_obs_len]
        message_obs = [original_obs[self.env_obs_len + self.msg_obs_len * target_message:self.env_obs_len + self.msg_obs_len * (target_message + 1)] for target_message in range(self.n_agents)]
        for i, target_message in enumerate(self.target_messages):
            message_obs[target_message] = perturbed_msgs[i]
        return torch.concatenate([initial_env_obs]+message_obs)

    def extract_msgs(self, obs, model):
        self.target_messages = self.select_target_messages(obs, model)
        return torch.stack([obs[self.env_obs_len + self.msg_obs_len * target_message:
                                self.env_obs_len + self.msg_obs_len * (target_message + 1)]
                            for target_message in self.target_messages])

    def select_target_messages(self, obs, model):
        raise NotImplementedError

    def perturb(self, obs, model):
        obs = torch.tensor(obs, dtype=torch.float, device=model.device)
        def model_fn(perturbed_msgs):
            agent_obs = self.combine_function(obs, perturbed_msgs)
            action_logits = model.get_action_logits(agent_obs)
            return action_logits.unsqueeze(0)

        msgs = self.extract_msgs(obs, model)

        perturb_msgs = self.craft_method.craft_perturb(model_fn, msgs)
        if perturb_msgs is not None:
            adv_obs = self.combine_function(obs, perturb_msgs)
            return adv_obs.cpu().detach().numpy()
        else:
            return None


class RandomMessagePerturb(MessagePerturb):
    def select_target_messages(self, obs, model):
        return torch.multinomial(torch.ones(self.n_agents, dtype=torch.float), self.k)


class RankedMessagePerturb(MessagePerturb):

    def select_target_messages(self, obs, model):
        def model_fn(agent_obs):
            action_logits = model.get_action_logits(agent_obs)
            return action_logits.unsqueeze(0)

        x = obs.clone().detach().to(torch.float).requires_grad_(True)
        if self.craft_method.loss_method == 'untargeted':
            _, y = torch.max(model_fn(x), 1)
            loss_fn = torch.nn.CrossEntropyLoss()
            loss = loss_fn(model_fn(x), y)
        elif self.craft_method.loss_method == 'weighted':
            with torch.no_grad():
                y = model_fn(x)
            loss_fn = torch.nn.CrossEntropyLoss(weight=y.max() - y[0])
            loss = -loss_fn(model_fn(x).repeat(y.shape[-1], 1), torch.arange(0, y.shape[-1],device=y.device))
        elif self.craft_method.loss_method == 'max':
            q = model_fn(x)
            y = torch.argmax(q.max() - q, dim=1)
            loss_fn = torch.nn.CrossEntropyLoss()
            loss = -loss_fn(model_fn(x), y)
        else:
            raise ValueError(f'unexpected loss method: {self.craft_method.loss_method}')

        loss.backward()


        message_grads = torch.zeros(self.n_agents)
        for message in range(self.n_agents):
            message_grads[message] = x.grad[self.env_obs_len + self.msg_obs_len * message:self.env_obs_len + self.msg_obs_len * (message+1)].abs().sum()


        return torch.argsort(-message_grads)[:self.k]



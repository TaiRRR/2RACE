import random
import torch


WEIGHTED_SCAN_REVISION = "JW_ZERO_WEIGHT_R3"


class BaseTempoAlg:
    def select_victim(self, agents: list, action_logits) -> str:
        raise NotImplementedError


class RandomTempo(BaseTempoAlg):
    def __init__(self, attack_prob):
        self.attack_prob = attack_prob

    def select_victim(self, agents: list, action_logits) -> str:
        if random.random() < self.attack_prob:
            return random.choice(agents)
        else:
            return None


class ThresholdTempoAlg(BaseTempoAlg):
    def __init__(self, threshold):
        self.threshold = threshold

    def get_metric(self, logits):
        raise NotImplementedError

    def select_victim(self, agents: list, action_logits) -> str:
        metrics = {a: self.get_metric(i) for a, i in action_logits.items()}
        if torch.stack(list(metrics.values())).max() > self.threshold:
            return list(action_logits.keys())[torch.stack(list(metrics.values())).argmax().item()]
        else:
            return None


class CriticalStateMaximumLogit(ThresholdTempoAlg):
    def get_metric(self, logits):
        return logits.max()


class CriticalStateMaxMinRatio(ThresholdTempoAlg):
    def get_metric(self, logits):
        return logits.max() / (logits.min() + 1)


class CriticalStateVarianceLogits(ThresholdTempoAlg):
    def get_metric(self, logits):
        return logits.var()


class CriticalStateNegativeSkew(ThresholdTempoAlg):
    def get_metric(self, logits):
        return 3*(logits.mean() - logits.median())/logits.var()


class StratgicallyTimed(ThresholdTempoAlg):
    def get_metric(self, logits):
        return logits.max() - logits.min()


class TentativeFrame(BaseTempoAlg):
    def __init__(self, threshold):
        self.threshold = threshold

    def get_metric(self, logits, original_action, adversarial_action):
        return logits[original_action] - logits[adversarial_action]

    def select_victim(self, agents: list, action_logits, agent_action, adversarial_action) -> str:
        metrics = {a: self.get_metric(i, agent_action[a][0], adversarial_action[a][0]) for a, i in action_logits.items()}
        if torch.stack(list(metrics.values())).max() > self.threshold:
            return list(action_logits.keys())[torch.stack(list(metrics.values())).argmax().item()]
        else:
            return None


class CriticalBasedTimingSelection(ThresholdTempoAlg):
    def get_metric(self, logits):
        return logits.max() - torch.topk(logits, 2)[0][1]


class Jacobian(BaseTempoAlg):
    def __init__(self, env_obs_len, msg_space, n_msgs, threshold=None, loss_method='untargeted'):
        self.threshold = threshold
        self.loss_method = loss_method
        self.env_obs_len = env_obs_len
        self.msg_space = msg_space
        self.n_msgs = n_msgs

    def select_victim(self, agents, observation) -> str:

        self.weighted_zero_weight_agents = []
        max_victim_jacobian = 0
        current_victim = None
        for victim, victim_model in agents.agent_assignments.items():

            x = torch.tensor(observation[victim], device=victim_model.device).clone().detach().to(
                torch.float).requires_grad_(True)
            logits = victim_model.get_action_logits(x)

            if self.loss_method == 'untargeted':
                loss_fn = torch.nn.CrossEntropyLoss()
                loss = loss_fn(logits, logits.argmax())
            elif self.loss_method == 'weighted':

                weights = (logits.max() - logits).detach()


                if bool((weights.sum() == 0).item()) and bool(torch.isfinite(logits).all().item()):
                    self.weighted_zero_weight_agents.append(str(victim))
                    loss = (logits * 0.0).sum()
                else:
                    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

                    loss = -loss_fn(logits.repeat(weights.shape[0], 1),
                                    torch.arange(weights.shape[0],device=logits.device))
            elif self.loss_method == 'max':

                loss_fn = torch.nn.CrossEntropyLoss()


                loss = -loss_fn(logits, torch.argmax(-logits))
            else:
                raise ValueError(f'Unexpected loss method: {self.loss_method}')
            loss.backward()
            candidate_jacobian = max([x.grad[self.env_obs_len + i * self.msg_space:
                                             self.env_obs_len + (i + 1) * self.msg_space].abs().sum().item()
                                      for i in range(self.n_msgs)])
            if candidate_jacobian > self.threshold and (current_victim is None or candidate_jacobian > max_victim_jacobian):
                current_victim = victim
                max_victim_jacobian = candidate_jacobian
        return current_victim

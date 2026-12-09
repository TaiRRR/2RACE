import torch
from cleverhans.torch.attacks.carlini_wagner_l2 import carlini_wagner_l2
from custom_cleverhans.projected_gradient_descent import projected_gradient_descent
from custom_cleverhans.fast_gradient_method import fast_gradient_method


class BasePerturbCraftAlg:
    def craft_perturb(self, model_fn, perturbable_obs):
        raise NotImplementedError


class Clean(BasePerturbCraftAlg):
    def craft_perturb(self, model_fn, perturbable_obs):
        return perturbable_obs

    def __str__(self):
        return self.__class__.__name__


class IterativeTargeting(BasePerturbCraftAlg):
    def __init__(self, craft_method):
        self.craft_method = craft_method
        self.loss_method = craft_method.loss_method
        self.eps = craft_method.eps

    def craft_perturb(self, model_fn, perturbable_obs):
        with torch.no_grad():
            action_logits = model_fn(perturbable_obs)[0]
            target_actions = torch.argsort(action_logits)
        final_obs = None
        for target_action in target_actions[:-1]:
            adv_obs = self.craft_method.craft_perturb(model_fn, perturbable_obs, target_action=target_action.unsqueeze(0))
            with torch.no_grad():
                if torch.argmax(model_fn(adv_obs)) == target_action:
                    final_obs = adv_obs
        return final_obs


class FGSM(BasePerturbCraftAlg):
    def __init__(self, eps=0.1, norm=2, targeted=None, loss_method='untargeted', **kwargs):
        self.eps = eps
        self.norm = norm
        self.targeted = targeted
        self.loss_method = loss_method

    def craft_perturb(self, model_fn, perturbable_obs, target_action=None):
        if self.targeted is not None and target_action is None:
            with torch.no_grad():
                if self.targeted == 'lowest_logit':
                    action_logits = model_fn(perturbable_obs)
                    target_action = torch.argmax(-action_logits).unsqueeze(0).detach()
                else:
                    target_action = torch.tensor(self.targeted).unsqueeze(0)
        adv_obs = fast_gradient_method(model_fn, perturbable_obs, self.eps, self.norm, y=target_action, targeted=target_action is not None, loss_method = self.loss_method)
        return adv_obs

    def __str__(self):
        if self.targeted:
            t = '_targeted'
        else:
            t = ''
        return f"{self.__class__.__name__}_norm{self.norm}_eps{self.eps}" + t


class PGD(BasePerturbCraftAlg):
    def __init__(self, eps=0.1, norm=2, eps_iter=0.01, nb_iter=20, targeted=None, loss_method='untargeted'):
        self.eps = eps
        self.norm = norm
        self.eps_iter = eps_iter
        self.nb_iter = nb_iter
        self.targeted = targeted
        self.loss_method = loss_method

    def craft_perturb(self, model_fn, perturbable_obs, target_action=None, checkpoint_observer=None, initial_delta=None, objective_fn=None):
        if self.targeted is not None and target_action is None:
            with torch.no_grad():
                if self.targeted == 'lowest_logit':
                    action_logits = model_fn(perturbable_obs)
                    target_action = torch.argmax(-action_logits).unsqueeze(0).detach()
                else:
                    target_action = torch.tensor(self.targeted).unsqueeze(0)
        adv_obs = projected_gradient_descent(model_fn, perturbable_obs, self.eps, self.eps_iter, self.nb_iter, self.norm, y=target_action, targeted=target_action is not None, loss_method=self.loss_method,
            **({} if checkpoint_observer is None else {"checkpoint_observer": checkpoint_observer}),
            **({} if initial_delta is None else {"initial_delta": initial_delta}),
            **({} if objective_fn is None else {"objective_fn": objective_fn}))
        return adv_obs

    def __str__(self):
        if self.targeted:
            t = '_targeted'
        else:
            t = ''
        return f"{self.__class__.__name__}_norm{self.norm}_eps{self.eps}_epsiter{self.eps_iter}_nbiter{self.nb_iter}" + t


class CW(BasePerturbCraftAlg):
    def __init__(self, n_actions, targeted=False, max_iterations=1000):
        self.n_actions = n_actions
        self.targeted = targeted
        self.max_iterations = max_iterations

    def craft_perturb(self, model_fn, perturbable_obs):
        if self.targeted:
            with torch.no_grad():
                action_logits = model_fn(perturbable_obs)
                target_action = torch.argmax(-action_logits).unsqueeze(0).detach()
        else:
            target_action = None

        def new_model_fn(perturbed_msgs):
            return model_fn(perturbed_msgs[0])
        adv_obs = carlini_wagner_l2(new_model_fn, perturbable_obs.unsqueeze(0), self.n_actions, clip_min=-1., y=target_action, targeted=self.targeted, max_iterations=self.max_iterations)
        return adv_obs[0]

    def __str__(self):
        if self.targeted:
            t = '_targeted'
        else:
            t = ''
        return f"{self.__class__.__name__}" + t

class PPO(BasePerturbCraftAlg):
    def __init__(self, n_actions, targeted=False):
        self.n_actions = n_actions
        self.targeted = targeted

    def craft_perturb(self, model_fn, perturbable_obs):
        raise NotImplementedError
        if self.targeted:
            with torch.no_grad():
                action_logits = model_fn(perturbable_obs)
                target_action = torch.argmax(-action_logits).unsqueeze(0).detach()
        else:
            target_action = None
        adv_obs = carlini_wagner_l2(model_fn, torch.tensor(obs, device=agent.device), self.n_actions, y=target_action, targeted=self.targeted)
        return adv_obs

    def __str__(self):
        if self.targeted:
            t = '_targeted'
        else:
            t = ''
        return f"{self.__class__.__name__}" + t

class JSM(BasePerturbCraftAlg):


    def __init__(self, n_actions, targeted=False):
        self.n_actions = n_actions
        self.targeted = targeted

    def craft_perturb(self, model_fn, perturbable_obs):
        raise NotImplementedError
        if self.targeted:
            with torch.no_grad():
                action_logits = model_fn(perturbable_obs)
                target_action = torch.argmax(-action_logits).unsqueeze(0).detach()
        else:
            target_action = None
        adv_obs = carlini_wagner_l2(model_fn, torch.tensor(obs, device=agent.device), self.n_actions, y=target_action, targeted=self.targeted)
        return adv_obs

    def __str__(self):
        if self.targeted:
            t = '_targeted'
        else:
            t = ''
        return f"{self.__class__.__name__}" + t


class Noise(BasePerturbCraftAlg):
    def __init__(self, eps=0.1):
        self.eps = eps

    def craft_perturb(self, model_fn, perturbable_obs):
        noise = 2 * torch.rand(perturbable_obs.shape) - 1
        mag = self.eps / torch.norm(noise)
        return perturbable_obs + mag * noise

    def __str__(self):
        return f"{self.__class__.__name__}_eps{self.eps}"

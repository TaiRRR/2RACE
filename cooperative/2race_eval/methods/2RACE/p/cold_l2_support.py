from contextvars import ContextVar
import importlib
import torch
from global_scope import R04, install as install_parent

PROPOSAL = 'R18_COLD_W_L2_SUPPORT'
_RANKING = ContextVar('cold_w_l2_ranking', default=None)


def choose_l2(gradient, layout, original_slot):
    if gradient.ndim != 1 or gradient.numel() != layout.width or not torch.isfinite(gradient).all():
        raise ValueError('COLD_L2_GRADIENT_SHAPE_OR_FINITE')
    blocks = gradient[layout.physical:].reshape(layout.members, layout.message)
    l1 = blocks.abs().sum(dim=1)
    l2 = torch.linalg.vector_norm(blocks, ord=2, dim=1)
    maximum = l2.max()

    chosen = original_slot if bool(l2[original_slot] == maximum) else int(torch.argmax(l2))
    return chosen, l1.detach().cpu().tolist(), l2.detach().cpu().tolist()


def verify_time(note, t):
    if note['actual_t'] != int(t):
        raise ValueError('COLD_L2_REAL_POSITIONAL_TIME_MISMATCH')


def install(system):
    ms = install_parent(system)
    prefix = 'frozen_v12' if system == 'OBS' else 'frozen_rial_v12'
    attack = importlib.import_module(prefix + '.attack')
    locations = importlib.import_module('perturbation_algs.PerturbLocAlgs')
    cls = locations.RankedMessagePerturb
    if not hasattr(cls, '_cold_l2_original_select'):
        original_select = cls.select_target_messages
        cls._cold_l2_original_select = original_select

        def select(self, obs, model):
            public = _RANKING.get()
            if public is None:
                return original_select(self, obs, model)
            if self.k != 1 or self.craft_method.loss_method != 'weighted':
                raise ValueError('COLD_L2_ORIGINAL_SINGLE_SLOT_WEIGHTED_REQUIRED')
            gradients = []

            def capture(module, args, output):

                if torch.is_grad_enabled() and args[0].requires_grad:
                    args[0].register_hook(lambda value: gradients.append(value.detach().clone()))

            hook = model.Q_1.register_forward_hook(capture)
            try:
                native_choice = original_select(self, obs, model)
            finally:
                hook.remove()
            if len(gradients) != 1 or native_choice.numel() != 1:
                raise ValueError('COLD_L2_EXISTING_RANKING_GRADIENT_IDENTITY')
            original_slot = int(native_choice[0])
            chosen, l1, l2 = choose_l2(gradients[0], public.layout, original_slot)
            public._cold_l2_note = dict(native_L1_slot=original_slot, selected_L2_slot=chosen,
                L1=l1, L2=l2, changed=chosen != original_slot,
                gradient='ORIGINAL_NATIVE_WEIGHTED_RANKING_BACKWARD',
                extra_F=0, extra_B=0, ball_support='epsilon_times_L2_norm',
                tie='RETAIN_NATIVE_SLOT_IF_L2_MAXIMAL', harm='NOT_MEASURED')
            public.meter.add('cold_l2_support_selections')
            public.meter.add('cold_l2_block_norms', public.layout.members)
            return torch.tensor([chosen], dtype=native_choice.dtype, device=native_choice.device)

        cls.select_target_messages = select
    if not hasattr(attack, '_cold_l2_previous_constructor'):
        previous_constructor = attack.constructor
        attack._cold_l2_previous_constructor = previous_constructor

        def constructor(public, *args, **kwargs):
            slot = args[3] if len(args) > 3 else kwargs.get('slot')
            loss = args[6] if len(args) > 6 else kwargs.get('loss')
            active = getattr(public, '_cold_l2_enabled', False)
            if not active or slot is not None or loss != 'weighted' or kwargs.get('target_override') is not None:
                return previous_constructor(public, *args, **kwargs)
            if kwargs.get('slot_rule') is not None or kwargs.get('init_rule') is not None or kwargs.get('reference', False):
                raise ValueError('COLD_L2_PARENT_W_CONSTRUCTOR_DRIFT')
            token = _RANKING.set(public)
            try:
                candidate = previous_constructor(public, *args, **kwargs)
                if not hasattr(public, '_cold_l2_note'):
                    raise ValueError('COLD_L2_ACTUAL_CONSTRUCTOR_MARKER_MISSING')
                if candidate['iterations'] != 20 or candidate['loss'] != 'weighted':
                    raise ValueError('COLD_L2_ORIGINAL_W20_REQUIRED')
                if candidate['slot'] != public._cold_l2_note['selected_L2_slot']:
                    raise ValueError('COLD_L2_ACTUAL_DELIVERABLE_SLOT_MISMATCH')
                return candidate
            finally:
                _RANKING.reset(token)

        attack.constructor = constructor
    methods = ms['methods']
    if not hasattr(methods, '_cold_l2_previous_execute'):
        previous_execute = methods.execute
        methods._cold_l2_previous_execute = previous_execute

        def execute(public, observations, seeds, method, reference=False, t=0):
            if getattr(public, 'active_algorithm', None) != PROPOSAL:
                return previous_execute(public, observations, seeds, method, reference=reference, t=t)
            public.active_algorithm = R04
            public._cold_l2_enabled = True
            try:
                actions, data = previous_execute(public, observations, seeds, method, reference=reference, t=t)
                cold = bool(data.get('request_coverage', {}).get('fallback_native_W'))
                note = dict(applied=cold, actual_t=int(t), rule='SAME_RECEIVER_ORIGINAL_W_GRADIENT_L2_SUPPORT')
                if cold:
                    if not hasattr(public, '_cold_l2_note'):
                        raise ValueError('COLD_L2_PRODUCTION_COLD_MARKER_MISSING')
                    note.update(public._cold_l2_note)
                if data['trigger'] and 'global_scope' not in data.get('request_coverage', {}):
                    raise ValueError('COLD_L2_R04_PARENT_DISPATCH_MISSING')
                verify_time(note, t)
                data['cold_l2_support'] = note
                return actions, data
            finally:
                public.active_algorithm = PROPOSAL
                del public._cold_l2_enabled
                if hasattr(public, '_cold_l2_note'):
                    del public._cold_l2_note

        methods.execute = execute
    ms['episode'].execute = methods.execute
    if ms['episode'].run_episode.__globals__['execute'] is not methods.execute:
        raise ValueError('COLD_L2_REAL_EPISODE_GLOBAL_DISPATCH')
    episode = ms['episode']
    if not hasattr(episode, '_cold_l2_previous_compact'):
        previous_compact = episode.compact_step
        episode._cold_l2_previous_compact = previous_compact

        def compact(public, obs, cache, actions, data, *args, **kwargs):
            row = previous_compact(public, obs, cache, actions, data, *args, **kwargs)
            if getattr(public, 'active_algorithm', None) == PROPOSAL and 'cold_l2_support' in data:
                row['cold_l2_support'] = data['cold_l2_support']
            return row

        episode.compact_step = compact
    return ms

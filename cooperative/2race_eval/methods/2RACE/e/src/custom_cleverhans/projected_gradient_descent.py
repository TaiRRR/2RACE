import numpy as np
import torch

from .fast_gradient_method import fast_gradient_method

from .utils import clip_eta


def projected_gradient_descent(
    model_fn,
    x,
    eps,
    eps_iter,
    nb_iter,
    norm,
    clip_min=None,
    clip_max=None,
    y=None,
    targeted=False,
    rand_init=True,
    rand_minmax=None,
    sanity_checks=True,
    loss_method='untargeted',
    checkpoint_observer=None,
    initial_delta=None,
    objective_fn=None,
):
    if norm == 1:
        raise NotImplementedError(
            "It's not clear that FGM is a good inner loop"
            " step for PGD when norm=1, because norm=1 FGM "
            " changes only one pixel at a time. We need "
            " to rigorously test a strong norm=1 PGD "
            "before enabling this feature."
        )
    if norm not in [np.inf, 2]:
        raise ValueError("Norm order must be either np.inf or 2.")
    if eps < 0:
        raise ValueError(
            "eps must be greater than or equal to 0, got {} instead".format(eps)
        )
    if eps == 0:
        return x
    if eps_iter < 0:
        raise ValueError(
            "eps_iter must be greater than or equal to 0, got {} instead".format(
                eps_iter
            )
        )
    if eps_iter == 0:
        return x

    assert eps_iter <= eps, (eps_iter, eps)
    if clip_min is not None and clip_max is not None:
        if clip_min > clip_max:
            raise ValueError(
                "clip_min must be less than or equal to clip_max, got clip_min={} and clip_max={}".format(
                    clip_min, clip_max
                )
            )

    asserts = []


    if clip_min is not None:
        assert_ge = torch.all(
            torch.ge(x, torch.tensor(clip_min, device=x.device, dtype=x.dtype))
        )
        asserts.append(assert_ge)

    if clip_max is not None:
        assert_le = torch.all(
            torch.le(x, torch.tensor(clip_max, device=x.device, dtype=x.dtype))
        )
        asserts.append(assert_le)


    if initial_delta is not None:
        if initial_delta.shape != x.shape or initial_delta.dtype != x.dtype or initial_delta.device != x.device:
            raise ValueError("initial_delta must match the original message tensor")
        if not torch.isfinite(initial_delta).all():
            raise ValueError("nonfinite initial_delta")
        eta = initial_delta.detach().clone()
    elif rand_init:
        if rand_minmax is None:
            rand_minmax = eps

        eta = torch.zeros(x.shape,dtype=x.dtype,device='cpu').uniform_(-rand_minmax, rand_minmax).to(x.device)
    else:
        eta = torch.zeros_like(x)


    eta = clip_eta(eta, norm, eps)
    adv_x = x + eta
    if clip_min is not None or clip_max is not None:
        adv_x = torch.clamp(adv_x, clip_min, clip_max)

    if objective_fn is not None and y is None:
        raise ValueError('Custom objective requires one fixed explicit target')
    if y is None:
        if loss_method == 'untargeted':

            _, y = torch.max(model_fn(x), 1)
        elif loss_method == 'weighted':
            with torch.no_grad():
                y = model_fn(x)
        elif loss_method == 'max':
            targeted = True
            q = model_fn(x)
            y = torch.argmax(q.max()-q, dim=1)
        else:
            raise ValueError(f'unexpected loss method: {loss_method}')
    i = 0
    while i < nb_iter:
        adv_x = fast_gradient_method(
            model_fn,
            adv_x,
            eps_iter,
            norm,
            clip_min=clip_min,
            clip_max=clip_max,
            y=y,
            targeted=targeted,
            loss_method=loss_method,
            **({} if objective_fn is None else {"objective_fn": objective_fn})
        )


        eta = adv_x - x
        eta = clip_eta(eta, norm, eps)
        adv_x = x + eta


        if clip_min is not None or clip_max is not None:
            adv_x = torch.clamp(adv_x, clip_min, clip_max)
        i += 1

        if checkpoint_observer is not None and i in checkpoint_observer:
            checkpoint_observer[i](adv_x.detach().clone())

    asserts.append(eps_iter <= eps)
    if norm == np.inf and clip_min is not None:

        asserts.append(eps + clip_min <= clip_max)

    if sanity_checks:
        assert np.all(asserts)
    return adv_x

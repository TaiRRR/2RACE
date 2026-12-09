import numpy as np
import torch

from cleverhans.torch.utils import optimize_linear


def fast_gradient_method(
    model_fn,
    x,
    eps,
    norm,
    clip_min=None,
    clip_max=None,
    y=None,
    targeted=False,
    sanity_checks=False,
    loss_method='untargeted',
    objective_fn=None,
):
    if norm not in [np.inf, 1, 2]:
        raise ValueError(
            "Norm order must be either np.inf, 1, or 2, got {} instead.".format(norm)
        )
    if eps < 0:
        raise ValueError(
            "eps must be greater than or equal to 0, got {} instead".format(eps)
        )
    if eps == 0:
        return x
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


    x = x.clone().detach().to(torch.float).requires_grad_(True)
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


    if objective_fn is not None:
        loss = objective_fn(model_fn(x), y)
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError('Custom ascent objective must be one finite scalar')
    elif loss_method in ['untargeted', 'max']:
        loss_fn = torch.nn.CrossEntropyLoss()
        loss = loss_fn(model_fn(x), y)

        if targeted:
            loss = -loss
    elif loss_method == 'weighted':
        loss_fn = torch.nn.CrossEntropyLoss(weight=y.max()-y[0])
        loss = -loss_fn(model_fn(x).repeat(y.shape[-1], 1), torch.arange(0, y.shape[-1],device=y.device))

        if targeted:
            raise ValueError('weighted loss function does not support targeted attacks')
    else:
        raise ValueError(f'unexpected loss method: {loss_method}')


    loss.backward()
    optimal_perturbation = optimize_linear(x.grad, eps, norm)


    adv_x = x + optimal_perturbation


    if (clip_min is not None) or (clip_max is not None):
        if clip_min is None or clip_max is None:
            raise ValueError(
                "One of clip_min and clip_max is None but we don't currently support one-sided clipping"
            )
        adv_x = torch.clamp(adv_x, clip_min, clip_max)

    if sanity_checks:
        assert np.all(asserts)
    return adv_x

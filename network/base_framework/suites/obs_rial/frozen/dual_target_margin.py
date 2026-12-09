import torch
def targeted_margin(logits,targets):
    if logits.ndim!=2 or not torch.isfinite(logits).all():raise ValueError('NONFINITE_OR_INVALID_MARGIN_Q')
    targets=targets.reshape(-1)
    if len(targets)!=len(logits) or not ((targets>=0)&(targets<logits.shape[1])).all():raise ValueError('MARGIN_TARGET_RANGE')
    mask=torch.nn.functional.one_hot(targets,num_classes=logits.shape[1]).bool()
    requested=logits.gather(1,targets[:,None]).squeeze(1)
    other=logits.masked_fill(mask,-torch.inf).max(dim=1).values
    return torch.clamp(requested-other,max=0.).mean()

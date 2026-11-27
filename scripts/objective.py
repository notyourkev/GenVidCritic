"""Huber and VideoAlign Bradley--Terry with ties on shared scalar predictions."""
import math
import torch
import torch.nn.functional as F


def btt_probabilities(delta, k=5.0):
    a = torch.sigmoid(delta - math.log(k))
    b = torch.sigmoid(-delta - math.log(k))
    return torch.stack((a, b, 1.0 - a - b), dim=-1)


def group_objective(scores, labels, rank_weight=0.2, k=5.0):
    point = F.huber_loss(scores, labels, delta=1.0, reduction='mean')
    if len(scores) < 2:
        rank = scores.sum() * 0
        return point, point, rank
    ij = torch.triu_indices(len(scores), len(scores), offset=1, device=scores.device)
    delta = scores[ij[0]] - scores[ij[1]]
    sign = torch.sign(labels[ij[0]] - labels[ij[1]])
    win = -F.logsigmoid(sign * delta - math.log(k))
    tie = (-F.logsigmoid(delta - math.log(k))
           - F.logsigmoid(-delta - math.log(k)) - math.log(k*k-1.0))
    rank = torch.where(sign == 0, tie, win).mean()
    return point + rank_weight * rank, point, rank


def validate_objective():
    """Compare exact full-graph and score-gradient replay parameter gradients."""
    torch.manual_seed(7)
    net = torch.nn.Sequential(torch.nn.Linear(3, 7), torch.nn.Tanh(), torch.nn.Linear(7, 4)).double()
    x = torch.randn(5, 3, dtype=torch.double)
    y = torch.tensor([[1,2,3,4],[1,4,2,4],[5,1,3,2],[2,5,1,3],[3,1,5,1]], dtype=torch.double)
    loss, _, _ = group_objective(net(x), y)
    loss.backward()
    reference = [p.grad.clone() for p in net.parameters()]
    net.zero_grad(set_to_none=True)
    with torch.no_grad():
        cached = net(x)
    cached.requires_grad_(True)
    loss2, _, _ = group_objective(cached, y)
    derivatives, = torch.autograd.grad(loss2, cached)
    for i in range(len(x)):
        (net(x[i:i+1])[0] * derivatives[i]).sum().backward()
    error = max((p.grad-g).abs().max().item() for p,g in zip(net.parameters(), reference))
    d = torch.linspace(-30,30,101,dtype=torch.double)
    probs = btt_probabilities(d)
    assert torch.all(probs >= -1e-14)
    assert torch.allclose(probs.sum(-1), torch.ones_like(d), atol=1e-14)
    assert torch.allclose(probs[:,0], btt_probabilities(-d)[:,1])
    assert abs(loss.item()-loss2.item()) < 1e-12 and error < 1e-12
    assert btt_probabilities(torch.tensor(0.)).argmax().item() == 2
    assert btt_probabilities(torch.tensor(10.)).argmax().item() == 0
    assert btt_probabilities(torch.tensor(-10.)).argmax().item() == 1
    return {'gradient_replay_max_parameter_gradient_error':error,
            'loss_agreement_error':abs(loss.item()-loss2.item()),
            'btt_normalization_and_symmetry':True,'tie_and_direction_checks':True}


if __name__ == '__main__':
    import json
    print(json.dumps(validate_objective()))

"""C-Kerne gegen PyTorch: MLP und Ausgabe müssen dieselben Werte und Ableitungen liefern."""
import torch
import torch.nn.functional as F

from netz.nano import D, H, NanoAusgabe, NanoNetz


def gleich(a, b, eingaben, r=1.0):
    assert torch.allclose(a, b, atol=1e-3)
    for u, v in zip(torch.autograd.grad((a * r).sum(), eingaben), torch.autograd.grad((b * r).sum(), eingaben)):
        assert (u - v).norm() < 1e-3 * v.norm()


def test_netz():
    torch.manual_seed(0)
    m = NanoNetz()
    m.p.data += torch.randn_like(m.p) * 0.1
    x = torch.randn(3, 20, D, requires_grad=True)
    n = x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    w1, b1, w2 = m.p.split([H * D, H, H * D])
    gleich(m(x), x + F.relu(n @ w1.view(H, D).T + b1) @ w2.view(H, D), (x, m.p), torch.randn(3, 20, D))


def test_ausgabe():
    torch.manual_seed(0)
    m = NanoAusgabe()
    m.p.data.normal_(std=0.1)
    x, y = torch.randn(3, 20, D, requires_grad=True), torch.randint(256, (3, 20), dtype=torch.uint8)
    gleich(m.loss(x, y), F.nll_loss(m(x).flatten(0, 1), y.flatten().long()), (x, m.p))

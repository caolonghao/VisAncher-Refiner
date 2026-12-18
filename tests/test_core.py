import torch

from visanchor import VisAnchor
from visanchor.loss import refinement_loss, skeleton_targets
from visanchor.model import av_to_avv


def test_soft_union():
    av = torch.tensor([[[[-80.0, 2.0]], [[80.0, -1.0]]]])
    out = av_to_avv(av)
    assert out.isfinite().all()
    a, v, u = out.sigmoid().unbind(1)
    torch.testing.assert_close(u, a + v - a * v)


def test_ignored_pixels():
    x = torch.randn(1, 3, 16, 16, requires_grad=True)
    target = torch.zeros(1, 4, 16, 16)
    target[:, 3] = 1
    loss = refinement_loss((x, [x, x], [x]), target)
    loss.backward()
    assert loss.isfinite() and not x.grad.any()


def test_skeleton_border():
    target = torch.zeros(1, 4, 16, 16)
    target[:, 0, 8] = 1
    s = skeleton_targets(target)
    assert s.sum() == 12 and s[0, 0, 8, 2:14].all()


@torch.inference_mode()
def test_full_model():
    model = VisAnchor(deep_supervision=True).eval()
    assert sum(p.numel() for p in model.parameters()) == 171188919
    assert not model.refiner_context.weight.any()
    image = torch.rand(1, 3, 256, 256)
    final, scales, steps = model(image)
    assert len(scales) == 7 and len(steps) == 5
    assert final.shape == image.shape and final.isfinite().all()
    torch.testing.assert_close(final, steps[-1])
    torch.testing.assert_close(scales, model.backbone(image))

"""One synthetic update. Replace the batch with augmented RGB patches and masks."""

import torch

from visanchor import VisAnchor
from visanchor.loss import refinement_loss


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VisAnchor(deep_supervision=True, use_grad_checkpoint=True).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.01, momentum=0.99, nesterov=True, weight_decay=3e-5
    )
    images = torch.rand(1, 3, 256, 256, device=device)
    target = torch.zeros(1, 4, 256, 256, device=device)
    target[:, 0, 120:125, :] = 1
    target[:, 1, :, 100:105] = 1
    target[:, 2] = target[:, :2].amax(1)
    optimizer.zero_grad(set_to_none=True)
    loss = refinement_loss(model(images), target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 12, error_if_nonfinite=True)
    optimizer.step()
    print(f"Training loss {loss.item():.4f}")


if __name__ == "__main__":
    main()

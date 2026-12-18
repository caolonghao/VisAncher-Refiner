"""VisAnchor with the eight-stage retinal ResEnc-M plan."""

import torch
from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def resenc_m(deep_supervision=False):
    model = ResidualEncoderUNet(
        input_channels=3,
        num_classes=3,
        n_stages=8,
        features_per_stage=[32, 64, 128, 256, 512, 512, 512, 512],
        conv_op=nn.Conv2d,
        kernel_sizes=[(3, 3)] * 8,
        strides=[(1, 1)] + [(2, 2)] * 7,
        n_blocks_per_stage=[1, 3, 4, 6, 6, 6, 6, 6],
        n_conv_per_stage_decoder=[1] * 7,
        conv_bias=True,
        norm_op=nn.InstanceNorm2d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision=deep_supervision,
    )
    model.apply(model.initialize)
    return model


def av_to_avv(logits: torch.Tensor) -> torch.Tensor:
    a, v = logits.float().split(1, dim=1)
    union = torch.logsumexp(torch.stack((a, v, a + v), dim=0), dim=0)
    return torch.cat((a, v, union), dim=1)


class FastGroupNorm(nn.GroupNorm):
    """GroupNorm with FP32 statistics that casts output back to input dtype under AMP."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = super().forward(x)
        return out.to(x.dtype) if torch.is_autocast_enabled() else out


class NormConvBlock(nn.Module):
    def __init__(self, input_ch: int, output_ch: int, num_groups: int = 8):
        super().__init__()
        g = min(num_groups, output_ch)
        while output_ch % g != 0:
            g -= 1
        self.conv1 = nn.Conv2d(input_ch, output_ch, 3, 1, 1, bias=False)
        self.norm1 = FastGroupNorm(g, output_ch)
        self.act1 = nn.LeakyReLU(0.01, inplace=True)
        self.conv2 = nn.Conv2d(output_ch, output_ch, 3, 1, 1, bias=False)
        self.norm2 = FastGroupNorm(g, output_ch)
        self.act2 = nn.LeakyReLU(0.01, inplace=True)
        self.conv_block = nn.Sequential(
            self.conv1,
            self.norm1,
            self.act1,
            self.conv2,
            self.norm2,
            self.act2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_block(x)


class NormUNetModule(nn.Module):
    """Drop-in normalized UNetModule (FastGroupNorm + LeakyReLU(0.01) + He init)."""

    def __init__(
        self,
        input_ch: int = 3,
        output_ch: int = 2,
        base_ch: int = 64,
        max_groups: int = 32,
    ):
        super().__init__()

        def _g(c: int) -> int:
            return min(max_groups, max(1, c // 8))

        self.conv1 = NormConvBlock(input_ch, base_ch, _g(base_ch))
        self.conv2 = NormConvBlock(base_ch, 2 * base_ch, _g(2 * base_ch))
        self.conv3 = NormConvBlock(2 * base_ch, 4 * base_ch, _g(4 * base_ch))
        self.conv4 = NormConvBlock(4 * base_ch, 8 * base_ch, _g(8 * base_ch))
        self.conv5 = NormConvBlock(8 * base_ch, 16 * base_ch, _g(16 * base_ch))

        self.upconv1 = nn.ConvTranspose2d(16 * base_ch, 8 * base_ch, 2, 2, bias=True)
        self.conv6 = NormConvBlock(16 * base_ch, 8 * base_ch, _g(8 * base_ch))
        self.upconv2 = nn.ConvTranspose2d(8 * base_ch, 4 * base_ch, 2, 2, bias=True)
        self.conv7 = NormConvBlock(8 * base_ch, 4 * base_ch, _g(4 * base_ch))
        self.upconv3 = nn.ConvTranspose2d(4 * base_ch, 2 * base_ch, 2, 2, bias=True)
        self.conv8 = NormConvBlock(4 * base_ch, 2 * base_ch, _g(2 * base_ch))
        self.upconv4 = nn.ConvTranspose2d(2 * base_ch, base_ch, 2, 2, bias=True)
        self.conv9 = NormConvBlock(2 * base_ch, base_ch, _g(base_ch))
        self.outconv = nn.Conv2d(base_ch, output_ch, 1, bias=True)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, a=0.01, nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        x1 = self.conv1(x)
        x2 = self.conv2(F.max_pool2d(x1, 2, 2))
        x3 = self.conv3(F.max_pool2d(x2, 2, 2))
        x4 = self.conv4(F.max_pool2d(x3, 2, 2))
        if context is not None:
            x4 = x4 + context.to(x4.dtype)
        x = self.upconv1(self.conv5(F.max_pool2d(x4, 2, 2)))
        x = self.upconv2(self.conv6(torch.cat((x4, x), dim=1)))
        x = self.upconv3(self.conv7(torch.cat((x3, x), dim=1)))
        x = self.upconv4(self.conv8(torch.cat((x2, x), dim=1)))
        hidden = self.conv9(torch.cat((x1, x), dim=1))
        with torch.autocast(hidden.device.type, enabled=False):
            return self.outconv(hidden.float())


class VisAnchor(nn.Module):
    """ResidualEncoderUNet backbone + zero-init Anchor C + T=5 NormUNetModule Refiner."""

    def __init__(
        self,
        backbone: nn.Module | None = None,
        deep_supervision: bool = False,
        use_anchor: bool = True,
        refiner_iterations: int = 5,
        use_grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.backbone = resenc_m(deep_supervision) if backbone is None else backbone
        if refiner_iterations < 1:
            raise ValueError("Expected at least one refinement step")
        self.use_anchor = bool(use_anchor)
        self.refiner_iterations = int(refiner_iterations)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)

        self.refiner = NormUNetModule(3, 2, 64)
        if self.use_anchor:
            self.refiner_context = nn.Conv2d(256, 512, 1)
            nn.init.zeros_(self.refiner_context.weight)
            nn.init.zeros_(self.refiner_context.bias)
        else:
            self.refiner_context = None

    @property
    def decoder(self):
        return self.backbone.decoder

    def forward(self, x: torch.Tensor):
        skips = self.backbone.encoder(x)
        dec = self.backbone.decoder
        lres_input = skips[-1]
        seg_outputs = []
        dec_1_8 = None
        n_stages = len(dec.stages)
        for s in range(n_stages):
            u = dec.transpconvs[s](lres_input)
            u = torch.cat((u, skips[-(s + 2)]), dim=1)
            u = dec.stages[s](u)
            if s == 3:
                dec_1_8 = u
            if dec.deep_supervision:
                seg_outputs.append(dec.seg_layers[s](u))
            elif s == (n_stages - 1):
                seg_outputs.append(dec.seg_layers[-1](u))
            lres_input = u
        seg_outputs = seg_outputs[::-1]
        base_fullres = seg_outputs[0]

        context = None
        if self.refiner_context is not None:
            context = F.interpolate(
                self.refiner_context(dec_1_8),
                size=(x.shape[-2] // 8, x.shape[-1] // 8),
                mode="bilinear",
                align_corners=False,
            )

        current = base_fullres
        ref_outputs = []
        use_ckpt = self.training and self.use_grad_checkpoint
        for _ in range(self.refiner_iterations):
            probs = current.float().sigmoid()
            if use_ckpt:
                proposal = checkpoint(self.refiner, probs, context, use_reentrant=False)
            else:
                proposal = self.refiner(probs, context)
            current = av_to_avv(proposal)
            ref_outputs.append(current)
        if not dec.deep_supervision:
            return current
        return current, seg_outputs, ref_outputs

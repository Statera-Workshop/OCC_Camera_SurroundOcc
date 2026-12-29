"""camocc4.py - camera-only 3D occupancy II, first-pass check (S-train).

    python p4/camocc4.py --model surroundocc      # surroundocc occformer gaussianformer
Data, metric, reference and rules are those of cambev4.py (KITTI object, one front camera, occupied / free cells of 0.8 x 0.8 x 0.5 m from
a single LiDAR scan; the papers use nuScenes with six cameras and semantic classes). Compact re-implementations, not the authors' code.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import cambev4 as M
from cambev4 import G, Z, Vox3, c2, c3, centres
from fusion3d import C, uv, pick

NOTES = {
    "surroundocc": "SurroundOcc (Wei et al. 2023): voxel queries at two scales read the image by projection with learned offsets, 3D "
                   "convolutions up-sample and join the scales, every scale is supervised",
    "occformer": "OccFormer (Zhang et al. 2023): lifted voxel features, dual-path blocks (windowed attention in every height slice and "
                 "global bird's-eye-view context), mask classification with learned queries",
    "gaussianformer": "GaussianFormer (Huang et al. 2024): 3D Gaussians as queries, refined by image sampling and neighbour interaction, "
                      "splatted into the voxel grid. Workshop: 2048 Gaussians",
}


class Net(M.Net):
    def __init__(self, m, pre=True):
        super().__init__("lss" if m == "occformer" else "monoscene", pre)
        self.m = m
        if m == "surroundocc":
            del self.net
            self.q = nn.ParameterList([nn.Parameter(torch.randn(1, C, G // s, G // s, Z // s) * 0.02) for s in (4, 2)])
            self.off, self.w = nn.ModuleList([nn.Linear(C, 8) for _ in range(2)]), nn.ModuleList([nn.Linear(C, 4) for _ in range(2)])
            self.v = nn.ModuleList([nn.Linear(C, C) for _ in range(2)])
            self.b = nn.ModuleList([nn.Sequential(c3(C, C), c3(C, C)) for _ in range(2)])
            self.up, self.last = nn.ModuleList([nn.ConvTranspose3d(C, C, 2, 2), nn.ConvTranspose3d(C, C, 2, 2)]), c3(2 * C, C)
            self.o = nn.ModuleList([nn.Conv3d(C, 1, 1) for _ in range(3)])
            for o in self.off:
                nn.init.zeros_(o.weight)
                nn.init.uniform_(o.bias, -0.03, 0.03)
        elif m == "occformer":
            del self.bev
            self.i = c3(C, C, 2)
            self.at = nn.ModuleList([nn.TransformerEncoderLayer(C, 4, 128, 0.0, batch_first=True, norm_first=True) for _ in range(3)])
            self.glob = nn.ModuleList([nn.Sequential(c2(C, C, 2), c2(C, C)) for _ in range(3)])
            self.g = nn.ModuleList([nn.Conv3d(C, C, 1) for _ in range(3)])
            self.up = c3(C, C)
            self.qs, self.ca = nn.Parameter(torch.randn(1, 16, C) * 0.02), nn.TransformerDecoderLayer(C, 4, 128, 0.0, batch_first=True, norm_first=True)
            self.mc, self.me = nn.Linear(C, 1), nn.Linear(C, C)
        else:
            del self.net
            g = torch.rand(2048, 3)
            self.mu, self.f0 = nn.Parameter(torch.logit(g.clamp(0.02, 0.98))), nn.Parameter(torch.randn(2048, C) * 0.02)
            self.pe = nn.ModuleList([nn.Linear(3, C) for _ in range(4)])
            self.v = nn.ModuleList([nn.Linear(C, C) for _ in range(4)])
            self.sa = nn.ModuleList([nn.TransformerEncoderLayer(C, 4, 128, 0.0, batch_first=True, norm_first=True) for _ in range(4)])
            self.h = nn.ModuleList([nn.Linear(C, 3 + 3 + 1) for _ in range(4)])
            self.bias = nn.Parameter(torch.tensor(-2.0))
            for h in self.h:
                nn.init.zeros_(h.weight)
                nn.init.zeros_(h.bias)

    def forward(self, im, P):
        f, z = self.img(im)
        B, x = len(im), {}
        if self.m == "surroundocc":
            h, outs = None, []
            for n, s in enumerate((4, 2)):
                q = self.q[n].expand(B, -1, -1, -1, -1)
                q = q if h is None else q + h
                g = [torch.arange(k // s, device=P.device) + 0.5 for k in (G, G, Z)]
                a, b, c = torch.meshgrid(*g, indexing="ij")
                p = torch.stack([a * 0.8 * s, b * 0.8 * s - 25.6, c * 0.5 * s - 3], -1).view(1, -1, 3).expand(B, -1, -1)
                t, vis = uv(p, P)
                e = q.flatten(2).transpose(1, 2)
                tt = (t[:, :, None] + self.off[n](e).float().view(B, -1, 4, 2)).flatten(1, 2)
                v = pick(z if n == 0 else f, tt, vis.repeat_interleave(4, 1)).view(B, -1, 4, C) * self.w[n](e).softmax(-1)[..., None]
                q = q + self.v[n](v.sum(2)).transpose(1, 2).reshape(q.shape)
                h = self.b[n](q)
                outs.append(self.o[n](h)[:, 0].float())
                h = self.up[n](h)
            t, vis = uv(centres(P.device).expand(B, -1, -1), P)
            h = self.last(torch.cat([h, pick(f, t, vis).transpose(1, 2).reshape(B, C, G, G, Z)], 1))
            x["aux"] = outs
            return self.o[2](h)[:, 0].float(), x
        if self.m == "occformer":
            g = F.avg_pool2d(f, 2)
            de = self.dep(g).float()
            q = self.rays(P, *g.shape[-2:])
            i, j, k = (q[..., 0] / 0.8).floor().long(), ((q[..., 1] + 25.6) / 0.8).floor().long(), ((q[..., 2] + 3) / 0.5).floor().long()
            ok = (i >= 0) & (i < G) & (j >= 0) & (j < G) & (k >= 0) & (k < Z)
            v = (de.softmax(1)[:, :, None] * g.float()[:, None]).permute(0, 1, 3, 4, 2)[ok]
            t = (torch.arange(B, device=P.device)[:, None, None, None] * G * G * Z + i * G * Z + j * Z + k)[ok]
            h = torch.zeros(B * G * G * Z, C, device=P.device).index_add_(0, t, v).view(B, G, G, Z, C).permute(0, 4, 1, 2, 3)
            h0 = h
            h = self.i(h)                                                                               # 32 x 32 x 4
            for n in range(3):
                a = h.permute(0, 4, 2, 3, 1)                                                            # B 4 32 32 C, 8 x 8 windows, shifted every second block
                a = torch.roll(a, (4 * (n % 2), 4 * (n % 2)), (2, 3))
                w = a.reshape(B * 4, 4, 8, 4, 8, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, 64, C)
                w = self.at[n](w).reshape(B * 4, 4, 4, 8, 8, C).permute(0, 1, 3, 2, 4, 5).reshape(B, 4, 32, 32, C)
                w = torch.roll(w, (-4 * (n % 2), -4 * (n % 2)), (2, 3)).permute(0, 4, 2, 3, 1)
                gl = F.interpolate(self.glob[n](h.mean(4)), size=(32, 32), mode="bilinear", align_corners=False)[..., None]
                h = h + torch.sigmoid(self.g[n](w)) * gl + w
            v = self.up(F.interpolate(h, scale_factor=2, mode="nearest") + h0.to(h.dtype))
            q = self.ca(self.qs.expand(B, -1, -1), F.avg_pool3d(h, (2, 2, 1)).flatten(2).transpose(1, 2))
            mk = torch.einsum("bqc,bcxyz->bqxyz", self.me(q).float(), v.float()) / 8
            return torch.logsumexp(mk + F.logsigmoid(self.mc(q).float())[..., None, None], 1), x
        lo = torch.tensor([0, -25.6, -3.0], device=P.device)
        size = torch.tensor([51.2, 51.2, 4.0], device=P.device)
        mu, e = self.mu[None].expand(B, -1, -1), self.f0[None].expand(B, -1, -1)
        for n in range(4):
            p = torch.sigmoid(mu) * size + lo
            t, vis = uv(p, P)
            e = self.sa[n](e + self.pe[n](torch.sigmoid(mu) * 2 - 1) + self.v[n](pick(f, t, vis) + pick(z, t, vis)))
            o = self.h[n](e).float()
            mu = mu + o[..., :3]
        p, s, a = torch.sigmoid(mu) * size + lo, (o[..., 3:6].clamp(-2, 2).exp() * torch.tensor([0.8, 0.8, 0.5], device=P.device)), F.softplus(o[..., 6] + 1)
        c = ((p - lo) / torch.tensor([0.8, 0.8, 0.5], device=P.device)).floor()                         # splat into 5 x 5 x 3 cells around the centre
        r = torch.stack(torch.meshgrid(*[torch.arange(-k, k + 1, device=P.device) for k in (2, 2, 1)], indexing="ij"), -1).view(-1, 3)
        k = c[:, :, None] + r
        d = (k + 0.5) * torch.tensor([0.8, 0.8, 0.5], device=P.device) + lo - p[:, :, None]
        w = a[..., None] * torch.exp(-0.5 * (d / s[:, :, None]).pow(2).sum(-1))
        ok = ((k >= 0) & (k < torch.tensor([G, G, Z], device=P.device))).all(-1)
        i = (torch.arange(B, device=P.device)[:, None, None] * G * G * Z + k[..., 0] * G * Z + k[..., 1] * Z + k[..., 2]).long()
        o = torch.zeros(B * G * G * Z, device=P.device).index_add_(0, i[ok], w[ok])
        return o.view(B, G, G, Z) * 4 + self.bias * 2, x


if __name__ == "__main__":
    M.Net = Net
    M.NOTES.clear()
    M.NOTES.update(NOTES)
    M.main()

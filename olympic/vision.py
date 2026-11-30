"""Readable trainable baselines; class names describe the implementation, not a paper reproduction."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(4, cout), nn.GELU())


class Encoder(nn.Module):
    def __init__(self, cin=3, width=32):
        super().__init__()
        self.net = nn.Sequential(block(cin, width, 2), block(width, width, 2), block(width, width))

    def forward(self, x):
        return self.net(x)


class ImageClassifier(nn.Module):
    def __init__(self, classes, cin=3, width=32, backbone='small'):
        super().__init__()
        self.backbone = backbone
        if backbone == 'small':
            self.encoder = Encoder(cin, width)
            self.head = nn.Linear(width, classes)
        else:
            from torchvision import models
            constructors = {'resnet18': models.resnet18, 'efficientnet_b0': models.efficientnet_b0,
                            'convnext_tiny': models.convnext_tiny, 'vit_b_16': models.vit_b_16,
                            'swin_t': models.swin_t}
            if cin != 3:
                raise ValueError('Use small backbone for non-RGB inputs')
            self.encoder = constructors[backbone](weights=None)
            if backbone == 'resnet18':
                self.encoder.fc = nn.Linear(self.encoder.fc.in_features, classes)
            elif backbone == 'vit_b_16':
                self.encoder.heads.head = nn.Linear(self.encoder.heads.head.in_features, classes)
            elif backbone == 'swin_t':
                self.encoder.head = nn.Linear(self.encoder.head.in_features, classes)
            else:
                last = self.encoder.classifier[-1]
                self.encoder.classifier[-1] = nn.Linear(last.in_features, classes)

    def forward(self, x):
        z = self.encoder(x)
        return self.head(z.mean((-2, -1))) if self.backbone == 'small' else z


class UNet(nn.Module):
    def __init__(self, cin=3, cout=2, width=32):
        super().__init__()
        self.shallow = block(cin, width)
        self.down = nn.Sequential(block(width, width*2, 2), block(width*2, width*2))
        self.fuse = nn.Sequential(block(width*3, width), nn.Conv2d(width, cout, 1))

    def forward(self, x):
        low = self.shallow(x)
        high = F.interpolate(self.down(low), size=low.shape[-2:], mode='bilinear', align_corners=False)
        return self.fuse(torch.cat([low, high], 1))


class GatedResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.GroupNorm(1, width)
        self.expand = nn.Conv2d(width, width*2, 1)
        self.spatial = nn.Conv2d(width*2, width*2, 3, padding=1, groups=width*2)
        self.project = nn.Conv2d(width, width, 1)
        self.scale = nn.Parameter(torch.zeros(1, width, 1, 1))

    def forward(self, x):
        a, b = self.spatial(self.expand(self.norm(x))).chunk(2, 1)
        return x + self.scale * self.project(a*b)


class Restoration(nn.Module):
    def __init__(self, cin=3, scale=1, width=32, depth=6, residual=True):
        super().__init__()
        self.scale, self.residual = scale, residual
        self.body = nn.Sequential(nn.Conv2d(cin, width, 3, padding=1),
                                  *[GatedResidual(width) for _ in range(depth)])
        self.head = nn.Sequential(nn.Conv2d(width, cin*scale*scale, 3, padding=1), nn.PixelShuffle(scale))

    def forward(self, x):
        prediction = self.head(self.body(x))
        base = F.interpolate(x, scale_factor=self.scale, mode='bicubic', align_corners=False)
        return base + prediction if self.residual else prediction


def warp(image, flow):
    """Backward sampling: output(p)=image(p+flow(p)); displacement is in IMAGE pixels."""
    b, _, h, w = image.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=image.device), torch.arange(w, device=image.device), indexing='ij')
    grid = torch.stack([xx, yy], -1).float()[None] + flow.permute(0, 2, 3, 1)
    grid = grid * grid.new_tensor([2/max(w-1, 1), 2/max(h-1, 1)]) - 1
    return F.grid_sample(image, grid, mode='bilinear', padding_mode='border', align_corners=True)


def correlation(a, b, radius=3):
    a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
    padded = F.pad(b, [radius]*4)
    h, w = a.shape[-2:]
    costs = [(a*padded[:, :, dy:dy+h, dx:dx+w]).sum(1)
             for dy in range(2*radius+1) for dx in range(2*radius+1)]
    return torch.stack(costs, 1)


class CorrelationFlow(nn.Module):
    """Shared CNN + explicit local cost volume + learned residual refinement (not RAFT)."""
    def __init__(self, width=32, radius=3, iterations=3):
        super().__init__()
        self.encoder = Encoder(3, width)
        self.radius, self.iterations = radius, iterations
        self.update = nn.Sequential(block((2*radius+1)**2 + width + 2, width),
                                    block(width, width), nn.Conv2d(width, 2, 3, padding=1))

    def forward(self, pair):
        first, second = pair[:, 0], pair[:, 1]
        a, b = self.encoder(first), self.encoder(second)
        flow = a.new_zeros(a.shape[0], 2, *a.shape[-2:])
        predictions = []
        for _ in range(self.iterations):
            costs = correlation(a, warp(b, flow), self.radius)
            flow = flow + self.update(torch.cat([a, costs, flow], 1))
            full = F.interpolate(flow, size=first.shape[-2:], mode='bilinear', align_corners=False)
            sx, sy = first.shape[-1]/a.shape[-1], first.shape[-2]/a.shape[-2]
            full = full * full.new_tensor([sx, sy])[None, :, None, None]
            predictions.append(full)
        return predictions


class Stereo(nn.Module):
    def __init__(self, width=32, max_disp=32):
        super().__init__()
        self.encoder = Encoder(3, width)
        self.max_disp = max_disp
        self.regularize = nn.Sequential(nn.Conv3d(1, 8, 3, padding=1), nn.GELU(), nn.Conv3d(8, 1, 3, padding=1))

    def forward(self, pair):
        a, b = self.encoder(pair[:, 0]), self.encoder(pair[:, 1])
        volume = []
        for d in range(self.max_disp):
            shifted = F.pad(b, (d, 0, 0, 0))[..., :b.shape[-1]]
            cost = (a-shifted).square().mean(1)
            # Border pixels cannot observe a disparity larger than their x coordinate.
            cost = cost + (torch.arange(a.shape[-1], device=a.device)[None, None, :] < d)*1e3
            volume.append(cost)
        logits = -self.regularize(torch.stack(volume, 1)[:, None]).squeeze(1)
        values = torch.arange(self.max_disp, device=a.device)[None, :, None, None]
        low = (logits.softmax(1)*values).sum(1, keepdim=True)
        return F.interpolate(low, size=pair.shape[-2:], mode='bilinear', align_corners=False)*(pair.shape[-1]/a.shape[-1])


class Keypoints(nn.Module):
    def __init__(self, count, variant='heatmap', width=32):
        super().__init__()
        self.variant, self.count = variant, count
        self.encoder = Encoder(3, width)
        self.maps = nn.Conv2d(width, count, 1)
        self.coordinates = nn.Linear(width, count*2)

    def forward(self, x):
        feature = self.encoder(x)
        if self.variant == 'coordinate':
            return self.coordinates(feature.mean((-2, -1))).sigmoid().reshape(-1, self.count, 2)
        return self.maps(feature)


class OCR(nn.Module):
    def __init__(self, vocab_size, width=32):
        super().__init__()
        self.encoder = Encoder(3, width)
        self.sequence = nn.LSTM(width, width, batch_first=True, bidirectional=True)
        self.head = nn.Linear(width*2, vocab_size)

    def forward(self, x):
        columns = self.encoder(x).mean(2).transpose(1, 2)
        hidden, _ = self.sequence(columns)
        return self.head(hidden)


class ImageSeq2Seq(nn.Module):
    def __init__(self, vocab_size, width=32, max_length=256):
        super().__init__()
        self.encoder = Encoder(3, width)
        self.word = nn.Embedding(vocab_size, width, padding_idx=0)
        self.position = nn.Embedding(max_length, width)
        layer = nn.TransformerDecoderLayer(width, 4, width*4, .1, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 2)
        self.head = nn.Linear(width, vocab_size)

    def encode(self, image):
        feature = self.encoder(image)
        # Fixed normalized 2D Fourier coordinates preserve layout without an arbitrary token cap.
        yy, xx = torch.meshgrid(torch.linspace(0, 1, feature.shape[-2], device=image.device),
                                torch.linspace(0, 1, feature.shape[-1], device=image.device), indexing='ij')
        frequency = torch.arange(1, feature.shape[1]//4+1, device=image.device)[:, None, None]*math.pi
        pos = torch.cat([(xx*frequency).sin(), (xx*frequency).cos(), (yy*frequency).sin(), (yy*frequency).cos()])
        return (feature+pos[None]).flatten(2).transpose(1, 2)

    def decode(self, memory, target):
        embedding = self.word(target) + self.position(torch.arange(target.shape[1], device=target.device))[None]
        mask = torch.ones(target.shape[1], target.shape[1], device=target.device, dtype=torch.bool).triu(1)
        hidden = self.decoder(embedding, memory, tgt_mask=mask, tgt_key_padding_mask=target.eq(0))
        return self.head(hidden)

    def forward(self, image, target):
        return self.decode(self.encode(image), target)

    @torch.no_grad()
    def generate(self, image, max_tokens=64):
        memory = self.encode(image)
        output = torch.full((len(image), 1), 2, device=image.device, dtype=torch.long)
        done = torch.zeros(len(image), device=image.device, dtype=torch.bool)
        for _ in range(max_tokens):
            logits = self.decode(memory, output)[:, -1]; logits[:, [0, 2]] = -torch.inf
            token = logits.argmax(-1); token = torch.where(done, 3, token)
            output = torch.cat([output, token[:, None]], 1); done |= token.eq(3)
            if done.all(): break
        return output[:, 1:]


class VideoClassifier(nn.Module):
    def __init__(self, classes, width=32):
        super().__init__()
        self.encoder = Encoder(3, width)
        self.temporal = nn.GRU(width, width, batch_first=True)
        self.head = nn.Linear(width, classes)

    def forward(self, x):
        b, t, c, h, w = x.shape
        features = self.encoder(x.reshape(b*t, c, h, w)).mean((-2, -1)).reshape(b, t, -1)
        _, hidden = self.temporal(features)
        return self.head(hidden[-1])


class VideoMask(nn.Module):
    """First-mask-conditioned temporal baseline with differentiable mask propagation."""
    def __init__(self, width=32):
        super().__init__()
        self.net = UNet(7, 1, width)

    def forward(self, frames, first_mask):
        previous, mask = frames[:, 0], first_mask[:, None].float()
        output = []
        for current in frames.unbind(1)[1:]:
            logits = self.net(torch.cat([current, previous, mask], 1))
            output.append(logits[:, 0])
            previous, mask = current, logits.sigmoid()
        return torch.stack(output, 1)


class PointNet(nn.Module):
    def __init__(self, classes, width=64):
        super().__init__()
        self.points = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, width*2), nn.GELU())
        self.head = nn.Linear(width*2, classes)

    def forward(self, points):
        return self.head(self.points(points).amax(1))


class FeatureMatcher(nn.Module):
    def __init__(self, dim=128, width=64):
        super().__init__()
        self.project = nn.Linear(dim, width)
        self.dustbin = nn.Parameter(torch.tensor(0.))

    def forward(self, pair):
        a, b = F.normalize(self.project(pair[:, 0]), dim=-1), F.normalize(self.project(pair[:, 1]), dim=-1)
        scores = a @ b.transpose(1, 2) * 10
        return torch.cat([scores, self.dustbin.expand(*scores.shape[:2], 1)], -1)


class Robot(nn.Module):
    def __init__(self, vocab_size, width=32):
        super().__init__()
        self.object = nn.Embedding(16, width)
        self.color = nn.Embedding(8, width)
        self.position = nn.Embedding(64, width)
        self.word = nn.Embedding(vocab_size, width, padding_idx=0)
        self.robot = nn.Embedding(6, 8)
        self.direction = nn.Embedding(4, 8)
        self.read = nn.MultiheadAttention(width, 4, batch_first=True)
        self.head = nn.Sequential(nn.Linear(width*3+16, width), nn.GELU(), nn.Linear(width, 6))

    def forward(self, grid, mission, meta):
        cells = self.object(grid[..., 0]) + self.color(grid[..., 1])
        cells = cells.flatten(1, 2) + self.position(torch.arange(64, device=grid.device))[None]
        valid = mission.ne(0)
        query = (self.word(mission)*valid[..., None]).sum(1)/valid.sum(1, keepdim=True).clamp_min(1)
        state, _ = self.read(query[:, None], cells, cells, need_weights=False)
        carry = self.object(meta[:, 2]) + self.color(meta[:, 3])
        return self.head(torch.cat([state[:, 0], query, carry, self.robot(meta[:, 0]), self.direction(meta[:, 1])], -1))


class Diffusion(nn.Module):
    def __init__(self, channels=3, width=32, steps=100):
        super().__init__()
        self.time = nn.Embedding(steps, width)
        self.net = UNet(channels+width, channels, width)
        self.register_buffer('beta', torch.linspace(1e-4, .02, steps))
        self.register_buffer('alpha_bar', (1-self.beta).cumprod(0))

    def forward(self, noisy, time):
        embedding = self.time(time)[..., None, None].expand(-1, -1, *noisy.shape[-2:])
        return self.net(torch.cat([noisy, embedding], 1))

    @torch.no_grad()
    def sample(self, shape, device):
        x = torch.randn(shape, device=device)
        for t in reversed(range(len(self.beta))):
            alpha = 1-self.beta[t]
            predicted = self(x, torch.full((shape[0],), t, device=device, dtype=torch.long))
            mean = (x-self.beta[t]/(1-self.alpha_bar[t]).sqrt()*predicted)/alpha.sqrt()
            previous_bar = self.alpha_bar[t-1] if t else x.new_tensor(1.)
            variance = self.beta[t]*(1-previous_bar)/(1-self.alpha_bar[t])
            x = mean + variance.sqrt()*torch.randn_like(x) if t else mean
        return x.clamp(-1, 1)


class LatentDecoder(nn.Module):
    def __init__(self, latent_dim=128, size=32, channels=3, width=32):
        super().__init__()
        self.size, self.width = size, width
        self.project = nn.Linear(latent_dim, width*4*4)
        self.refine = UNet(width, channels, width)

    def forward(self, z):
        features = self.project(z).reshape(len(z), self.width, 4, 4)
        features = F.interpolate(features, size=(self.size, self.size), mode='bilinear', align_corners=False)
        return self.refine(features).sigmoid()

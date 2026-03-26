import torch
import torch.nn as nn

# === Patch Embedding ===
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=3, embed_dim=96, patch_size=4):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x), H, W


# === Patch Merging ===
class PatchMerging(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.reduction = nn.Linear(4 * input_dim, 2 * input_dim)
        self.norm = nn.LayerNorm(4 * input_dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        x = x.view(B, H, W, C)

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]

        x = torch.cat([x0, x1, x2, x3], -1).view(B, -1, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x, H // 2, W // 2

# === MLP ===
class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))

# === Window Partition and Reverse ===
def window_partition(x, window_size):
    B, C, H, W = x.shape
    x = x.view(B, C, H // window_size, window_size, W // window_size, window_size)
    x = x.permute(0, 2, 4, 3, 5, 1).reshape(-1, window_size * window_size, C)
    return x

def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 5, 1, 3, 2, 4).reshape(B, -1, H, W)
    return x

# === Window Attention ===
class WindowAttention(nn.Module):
    def __init__(self, dim, window_size=7, heads=3):
        super().__init__()
        self.heads = heads
        self.window_size = window_size
        self.scale = (dim // heads) ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.bias = nn.Parameter(torch.zeros(1, heads, window_size * window_size, window_size * window_size))

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn + self.bias[:, :, :attn.size(-2), :attn.size(-1)]
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)

# === Swin Block with optional Shift ===
class SwinBlock(nn.Module):
    def __init__(self, dim, input_resolution, window_size=7, shift=False, heads=3):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.window_size = window_size
        self.shift = shift
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        shortcut = x
        x = self.norm1(x)
        x = x.transpose(1, 2).view(B, C, H, W)

        if self.shift:
            x = torch.roll(x, shifts=(-self.window_size // 2, -self.window_size // 2), dims=(2, 3))

        x_windows = window_partition(x, self.window_size)
        x_windows = self.attn(x_windows)
        x = window_reverse(x_windows, self.window_size, H, W)

        if self.shift:
            x = torch.roll(x, shifts=(self.window_size // 2, self.window_size // 2), dims=(2, 3))

        x = x.flatten(2).transpose(1, 2)
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x

# === SwinTiny-T Implementation ===
class SwinTinyT(nn.Module):
    def __init__(self, num_classes=2, patch_size=4, embed_dim=96, window_size=7):
        super().__init__()
        self.patch_embed = PatchEmbedding(patch_size=patch_size, embed_dim=embed_dim)

        self.stage1 = nn.ModuleList([
            SwinBlock(embed_dim, (56, 56), window_size=window_size, shift=(i % 2 == 1), heads=3) for i in range(2)
        ])
        self.merge1 = PatchMerging(embed_dim)

        self.stage2 = nn.ModuleList([
            SwinBlock(embed_dim * 2, (28, 28), window_size=window_size, shift=(i % 2 == 1), heads=6) for i in range(2)
        ])
        self.merge2 = PatchMerging(embed_dim * 2)

        self.stage3 = nn.ModuleList([
            SwinBlock(embed_dim * 4, (14, 14), window_size=window_size, shift=(i % 2 == 1), heads=12) for i in range(6)
        ])
        self.merge3 = PatchMerging(embed_dim * 4)

        self.stage4 = nn.ModuleList([
            SwinBlock(embed_dim * 8, (7, 7), window_size=window_size, shift=(i % 2 == 1), heads=24) for i in range(2)
        ])

        self.norm = nn.LayerNorm(embed_dim * 8)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(embed_dim * 8, num_classes)

    def forward(self, x):
        x, H, W = self.patch_embed(x)
        for blk in self.stage1: x = blk(x, H, W)
        x, H, W = self.merge1(x, H, W)

        for blk in self.stage2: x = blk(x, H, W)
        x, H, W = self.merge2(x, H, W)

        for blk in self.stage3: x = blk(x, H, W)
        x, H, W = self.merge3(x, H, W)

        for blk in self.stage4: x = blk(x, H, W)

        x = self.norm(x)
        x = x.transpose(1, 2)
        x = self.pool(x).squeeze(-1)
        return self.head(x)
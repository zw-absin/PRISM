import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

try:
    import selective_scan_cuda_core
except Exception as e:
    ...
    print(f"WARNING: can not import selective_scan_cuda_core.", flush=True)
    print(e, flush=True)


from itertools import repeat
import collections.abc as container_abcs
import torch.nn.init as init

# From PyTorch internals
def _ntuple(n):
    def parse(x):
        if isinstance(x, container_abcs.Iterable):
            return x
        return tuple(repeat(x, n))

    return parse

to_2tuple = _ntuple(2)

from mamba_ssm import Mamba


class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """

    def __init__(self, img_size=(256, 128), patch_size=16, in_chans=3, embed_dim=512):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class SelectiveScanCore(torch.autograd.Function):
    @staticmethod
    @torch.cuda.amp.custom_fwd
    def forward(ctx, u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=False, nrows=1, backnrows=1,
                oflex=True):
        ctx.delta_softplus = delta_softplus
        out, x, *rest = selective_scan_cuda_core.fwd(u, delta, A, B, C, D, delta_bias, delta_softplus, 1)
        ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)
        return out

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, dout, *args):
        u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = selective_scan_cuda_core.bwd(
            u, delta, A, B, C, D, delta_bias, dout, x, ctx.delta_softplus, 1
        )
        return (du, ddelta, dA, dB, dC, dD, ddelta_bias, None, None, None, None)


class PS6(nn.Module):
    def __init__(self, inner_dim, in_dim, N=1, K=4):
        super(PS6, self).__init__()
        self.inner_dim = inner_dim
        self.in_dim = in_dim
        self.K = K
        self.N = N
        
        self.dim_expander = nn.Linear(in_dim, inner_dim)
        self.A = nn.Parameter(
            torch.log(torch.arange(1, N + 1, dtype=torch.float32)).repeat(inner_dim, 1),
            requires_grad=True
        )
        self.wB = nn.Parameter(torch.ones(K, inner_dim, N) * 1.0 / (K * inner_dim * N), requires_grad=True)
        self.wC = nn.Parameter(torch.ones(K, inner_dim, N) * 1.0 / (K * inner_dim * N), requires_grad=True)
        self.Delta = nn.Parameter(torch.ones(inner_dim, inner_dim) * 1.0 / (inner_dim * inner_dim), requires_grad=True)
        self.delta_bias = nn.Parameter(torch.ones(inner_dim) * 1.0 / inner_dim, requires_grad=True)
        
        self.D = nn.Parameter(torch.ones(inner_dim), requires_grad=True)
        self.conv = nn.Conv1d(inner_dim, inner_dim, kernel_size=1)

    @staticmethod
    def selective_scan(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True):
        return SelectiveScanCore.apply(u, delta, A, B, C, D, delta_bias, delta_softplus)

    def forward(self, x, t, tp):
        # Expand input dimensions
        x = self.dim_expander(x)
        x = self.conv(x.permute(0, 2, 1)).permute(0, 2, 1)
        t = self.dim_expander(t)
        tp = self.dim_expander(tp)

        B = torch.matmul(t.unsqueeze(1), self.wB).permute(0, 1, 3, 2) 
        C = torch.matmul(tp.unsqueeze(1), self.wC).permute(0, 1, 3, 2)

        dlt = torch.log(1 + torch.exp(torch.matmul(x, self.Delta) + self.delta_bias))  # softplus-like

        A = -torch.exp(self.A)

        # Call selective scan
        ys = self.selective_scan(
            x.float().permute(0, 2, 1).contiguous(),
            dlt.float().permute(0, 2, 1).contiguous(), 
            A.float().contiguous(), 
            B.float().contiguous(),
            C.float().contiguous(),
            self.D.float().contiguous(),
            self.delta_bias.float().contiguous(),
            True
        )
        return ys.permute(0, 2, 1)

class Topk(nn.Module):
    def __init__(self, ratio=0.014):
        super(Topk, self).__init__()
        self.ratio = ratio
    def forward(self, _feat, B, N):
        _, topk_indices_5 = torch.topk(_feat, int(N * 0.5), dim=1)
        topk_indices_5 = torch.sort(topk_indices_5, dim=1).values
        selected_tokens_mask_5 = torch.zeros((B, N), dtype=torch.bool).cuda()
        selected_tokens_mask_5.scatter_(1, topk_indices_5, 1) 
        return selected_tokens_mask_5

class Mlp_(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0., qkv_bias=True):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=qkv_bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, in_features, bias=qkv_bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
    
def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)

class PS6_ma(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ps6 = PS6(inner_dim=dim, in_dim=dim, N=1, K=4)
        self.linear_r = Mlp_(in_features=dim, hidden_features=dim*2)
        self.linear_n = Mlp_(in_features=dim, hidden_features=dim*2)
        self.linear_t = Mlp_(in_features=dim, hidden_features=dim*2)
      
        self.norm_r = nn.LayerNorm(dim)
        self.norm_n = nn.LayerNorm(dim)
        self.norm_t = nn.LayerNorm(dim)

        self.norm_r_ = nn.LayerNorm(dim)
        self.norm_n_ = nn.LayerNorm(dim)
        self.norm_t_ = nn.LayerNorm(dim)

    def forward(self, RGB_feat, mask_r, NIR_feat, mask_n, TIR_feat, mask_t):
        RGB_feat_ = self.norm_r(RGB_feat)+self.ps6(self.norm_r(RGB_feat), self.norm_r(RGB_feat), mask_r)
        NIR_feat_ = self.norm_n(NIR_feat)+self.ps6(self.norm_n(NIR_feat), self.norm_n(NIR_feat), mask_n)
        TIR_feat_ = self.norm_t(TIR_feat)+self.ps6(self.norm_t(TIR_feat), self.norm_t(TIR_feat), mask_t)

        RGB_feat_ = self.linear_r(self.norm_r_(RGB_feat_))
        NIR_feat_ = self.linear_n(self.norm_n_(NIR_feat_))
        TIR_feat_ = self.linear_t(self.norm_t_(TIR_feat_))

        return RGB_feat_, NIR_feat_, TIR_feat_
    

class PS6_ma_(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear_r = Mlp_(in_features=dim, hidden_features=dim*2)
        self.linear_n = Mlp_(in_features=dim, hidden_features=dim*2)
        self.linear_t = Mlp_(in_features=dim, hidden_features=dim*2)
        self.model = Mamba(
            d_model=dim,
            d_state=16,
            d_conv=4,
            expand=2,
        )

        self.norm_r = nn.LayerNorm(dim)
        self.norm_n = nn.LayerNorm(dim)
        self.norm_t = nn.LayerNorm(dim)

        self.norm_r_ = nn.LayerNorm(dim)
        self.norm_n_ = nn.LayerNorm(dim)
        self.norm_t_ = nn.LayerNorm(dim)
        self.linear_layer = nn.Linear(in_features=1024, out_features=512)

    def forward(self, RGB_feat, mask_r, NIR_feat, mask_n, TIR_feat, mask_t):

        RGB_feat_ = self.model(self.norm_r(RGB_feat))
        NIR_feat_ = self.model(self.norm_n(NIR_feat))
        TIR_feat_ = self.model(self.norm_t(TIR_feat))
        RGB_feat_m = self.model(mask_r)
        NIR_feat_m = self.model(mask_n)
        TIR_feat_m = self.model(mask_t)

        RGB_feat_ = torch.cat([RGB_feat_, RGB_feat_m], dim=-1)
        NIR_feat_ = torch.cat([NIR_feat_, NIR_feat_m], dim=-1)
        TIR_feat_ = torch.cat([TIR_feat_, TIR_feat_m], dim=-1)

        RGB_feat_ = self.linear_r(self.norm_r_(self.linear_layer(RGB_feat_)))
        NIR_feat_ = self.linear_n(self.norm_n_(self.linear_layer(NIR_feat_)))
        TIR_feat_ = self.linear_t(self.norm_t_(self.linear_layer(TIR_feat_)))

        return RGB_feat_, NIR_feat_, TIR_feat_


def visualize_multiple_masks(images, masks, mode, pre_fix, writer=None, epoch=None):
    num_images_to_display = 12  
    first_dim_size = masks.shape[0]
    if num_images_to_display > first_dim_size:
        num_images_to_display = first_dim_size
    images = images[:num_images_to_display]
    masks = masks[:num_images_to_display]
    num_rows = 2
    num_cols = 6 
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 6))

    for i in range(num_images_to_display):
        # Reshape the mask to 16x8
        mask_2d = masks[i].reshape(16, 8).cpu().numpy()

        # Upscale the mask to 256x128
        mask_upscaled = np.kron(mask_2d, np.ones((16, 16)))

        # Append the appropriate mode prefix
        if mode == 1 or mode == 0 or mode == 4 or mode == 5:
            prefix = pre_fix + 'RGB/'
        elif mode == 2 or mode == 10:
            prefix = pre_fix + 'NI/'
        elif mode == 3 or mode == 11:
            prefix = pre_fix + 'TI/'

        # Load the original image
        image = Image.open(prefix + images[i])
        original_image = image.resize((128, 256))  # Resize to 256x128

        # Convert the image to numpy array
        original_np = np.array(original_image)

        # Apply a color to the mask (e.g., yellow)
        mask_color = np.array([0, 0, 0])  # Black color for the mask
        masked_image = np.where(mask_upscaled[..., None], original_np, mask_color)
        if mode == 0 or mode == 10 or mode == 11:
            masked_image = original_np
        row = i // num_cols
        col = i % num_cols

        # Display the masked image
        axes[row, col].imshow(masked_image)
        axes[row, col].axis('off')
    plt.tight_layout()
    plt.show()
    plt.close()
    if writer is not None:
        if mode == 0:
            sign = 'Original'
        elif mode == 1:
            sign = 'RGB'
        elif mode == 2:
            sign = 'NIR'
        elif mode == 3:
            sign = 'TIR'
        elif mode == 4:
            sign = 'FRE'
        elif mode == 5:
            sign = 'ATTN'
        writer.add_figure('Person_Token_Select_' + sign, fig, global_step=epoch)


class PatchPooling(nn.Module):
    def __init__(self, pool_size=(16, 16), output_channels=1):
        super(PatchPooling, self).__init__()
        self.pool_size = pool_size
        self.output_channels = output_channels
        self.pooling_layer = nn.AdaptiveAvgPool2d(output_size=None)  # 动态设置输出大小

    def forward(self, x):
        batch_size, in_channels, height, width = x.shape
        x = x[:, :self.output_channels]
        output_height, output_width = height // self.pool_size[0], width // self.pool_size[1]
        self.pooling_layer.output_size = (output_height, output_width)
        x = self.pooling_layer(x)
        x = x.view(batch_size, self.output_channels, -1)  
        x = x.permute(0, 2, 1)
        return x


class SFTS(nn.Module):
    def __init__(self, ratio=0.5,image_size=(256, 128), dim=512,  temp=0.07):
        super(SFTS, self).__init__()
        self.ratio = ratio
        self.temp = temp
        self.PS6_ma1 = PS6_ma(dim)
        self.PS6_ma2 = PS6_ma(dim)
        self.PatchEmbed = PatchEmbed(img_size=image_size, patch_size=16, in_chans=3, embed_dim=512)
        self.linear_r = nn.Linear(dim, 1)
        self.linear_r.apply(weights_init_classifier)
        self.linear_n = nn.Linear(dim, 1)
        self.linear_n.apply(weights_init_classifier)
        self.linear_t = nn.Linear(dim, 1)
        self.linear_t.apply(weights_init_classifier)
        self.Topk = Topk(ratio=self.ratio)

    def forward(self, RGB_feat,NIR_feat=None, TIR_feat=None, mask_processed=None, img_path=None,
                writer=None, epoch=None):
        if epoch is None:
            epoch = 0
        mask = self.PatchEmbed(mask_processed)
        N = mask.shape[1]
        B = mask.shape[0]
        
        RGB_feat_cla = RGB_feat[:, 0, :].unsqueeze(1)
        NIR_feat_cla = NIR_feat[:, 0, :].unsqueeze(1)
        TIR_feat_cla = TIR_feat[:, 0, :].unsqueeze(1)
        mask_r = torch.cat([RGB_feat_cla, mask], dim=1)
        mask_n = torch.cat([NIR_feat_cla, mask], dim=1)
        mask_t = torch.cat([TIR_feat_cla, mask], dim=1)
        
        RGB_feat_, NIR_feat_, TIR_feat_ = self.PS6_ma1(RGB_feat, mask_r, NIR_feat, mask_n, TIR_feat, mask_t)
        RGB_feat_, NIR_feat_, TIR_feat_ = self.PS6_ma2(RGB_feat_, mask_r, NIR_feat_, mask_n, TIR_feat_, mask_t)
        
        RGB_feat_ = RGB_feat_ + RGB_feat
        NIR_feat_ = NIR_feat_ + NIR_feat
        TIR_feat_ = TIR_feat_ + TIR_feat
        
        RGB_feat__ = RGB_feat_[:, 1:, :]
        NIR_feat__ = NIR_feat_[:, 1:, :]
        TIR_feat__ = TIR_feat_[:, 1:, :]
        
        RGB_feat_l = self.linear_r(RGB_feat__).squeeze(-1) 
        NIR_feat_l = self.linear_n(NIR_feat__).squeeze(-1) 
        TIR_feat_l = self.linear_t(TIR_feat__).squeeze(-1) 
        
        RGB_index_5 = self.Topk(RGB_feat_l, B, N)
        NIR_index_5 = self.Topk(NIR_feat_l, B, N)
        TIR_index_5 = self.Topk(TIR_feat_l, B, N)
       
        original_index_5 = RGB_index_5 | NIR_index_5 | TIR_index_5
        index_5 = original_index_5.unsqueeze(-1)
        
        RGB_parts = RGB_feat__ * index_5 
        NIR_parts = NIR_feat__ * index_5 
        TIR_parts = TIR_feat__ * index_5 
        
        RGB_feats =torch.cat([RGB_feat_[:, 0].unsqueeze(1), RGB_parts], dim=1)
        NIR_feats =torch.cat([NIR_feat_[:, 0].unsqueeze(1), NIR_parts], dim=1)
        TIR_feats =torch.cat([TIR_feat_[:, 0].unsqueeze(1), TIR_parts], dim=1)
        
        return RGB_feats, NIR_feats, TIR_feats

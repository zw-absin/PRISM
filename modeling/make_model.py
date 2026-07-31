import torch
import torch.nn as nn
from modeling.backbones.vit_pytorch import vit_base_patch16_224, vit_small_patch16_224, \
    deit_small_patch16_224
from modeling.backbones.t2t import t2t_vit_t_14, t2t_vit_t_24
from timm.models.layers import trunc_normal_
from modeling.make_model_clipreid import load_clip_to_cpu
from modeling.clip.LoRA import mark_only_lora_as_trainable as lora_train
# from modeling.fusion_part.AAM import AAM

#-----------------------------------------------------------------------------#
from modeling.fusion_part.SFTS import SFTS
from modeling.backbones.vit_pytorch import BlockMask
# from modeling.fusion_part.Frequency import Frequency_based_Token_Selection
from modeling.backbones.basic_cnn_params.flops import give_supported_ops
import copy
from fvcore.nn import flop_count
#-----------------------------------------------------------------------------#


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)

    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


class build_transformer(nn.Module):
    def __init__(self, num_classes, cfg, camera_num, view_num, factory,feat_dim):
        super(build_transformer, self).__init__()
        model_path = cfg.MODEL.PRETRAIN_PATH_T
        self.in_planes = feat_dim
        self.cv_embed_sign = cfg.MODEL.SIE_CAMERA     
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT
        self.model_name = cfg.MODEL.TRANSFORMER_TYPE
        self.trans_type = cfg.MODEL.TRANSFORMER_TYPE
        self.flops_test = cfg.MODEL.FLOPS_TEST        
        print('using Transformer_type: {} as a backbone'.format(cfg.MODEL.TRANSFORMER_TYPE))

        if cfg.MODEL.SIE_CAMERA:
            self.camera_num = camera_num
        else:
            self.camera_num = 0
        # No view
        self.view_num = 0
        if cfg.MODEL.TRANSFORMER_TYPE == 'vit_base_patch16_224':
            self.base = factory[cfg.MODEL.TRANSFORMER_TYPE](img_size=cfg.INPUT.SIZE_TRAIN, sie_xishu=cfg.MODEL.SIE_COE,
                                                            num_classes=num_classes,
                                                            camera=self.camera_num, view=self.view_num,
                                                            stride_size=cfg.MODEL.STRIDE_SIZE,
                                                            drop_path_rate=cfg.MODEL.DROP_PATH,
                                                            drop_rate=cfg.MODEL.DROP_OUT,
                                                            attn_drop_rate=cfg.MODEL.ATT_DROP_RATE,
                                                            cfg = cfg)
            self.clip = 0
            self.base.load_param(model_path)
            print('Loading pretrained model from ImageNet')
            if cfg.MODEL.FROZEN:
                lora_train(self.base)
        elif cfg.MODEL.TRANSFORMER_TYPE == 'ViT-B-16':
            self.clip = 1
            self.sie_xishu = cfg.MODEL.SIE_COE
            clip_model = load_clip_to_cpu(cfg, self.model_name, cfg.INPUT.SIZE_TRAIN[0] // cfg.MODEL.STRIDE_SIZE[0],
                                          cfg.INPUT.SIZE_TRAIN[1] // cfg.MODEL.STRIDE_SIZE[1],
                                          cfg.MODEL.STRIDE_SIZE)
            print('Loading pretrained model from CLIP')
            clip_model.to("cuda")
            self.base = clip_model.visual
            if cfg.MODEL.FROZEN:
                lora_train(self.base)

            if cfg.MODEL.SIE_CAMERA and cfg.MODEL.SIE_VIEW:
                self.cv_embed = nn.Parameter(torch.zeros(camera_num * view_num, 768))
                trunc_normal_(self.cv_embed, std=.02)
                print('camera number is : {}'.format(camera_num))
            elif cfg.MODEL.SIE_CAMERA:
                self.cv_embed = nn.Parameter(torch.zeros(camera_num, 768))
                trunc_normal_(self.cv_embed, std=.02)
                print('camera number is : {}'.format(camera_num))
            elif cfg.MODEL.SIE_VIEW:
                self.cv_embed = nn.Parameter(torch.zeros(view_num, 768))
                trunc_normal_(self.cv_embed, std=.02)
                print('camera number is : {}'.format(view_num))

        self.num_classes = num_classes
        self.ID_LOSS_TYPE = cfg.MODEL.ID_LOSS_TYPE

        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)

        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)

    def forward(self, x, label=None, cam_label=None, view_label=None, modality=None):
        if self.clip == 0:
            x = self.base(x, cam_label=cam_label, view_label=view_label, modality=modality)
        else:
            if self.cv_embed_sign: ## True
                if self.flops_test: ##False
                    cam_label = 0
                cv_embed = self.sie_xishu * self.cv_embed[cam_label]
            else:
                cv_embed = None
            x = self.base(x, cv_embed, modality)

        global_feat = x[:, 0]
        feat = self.bottleneck(global_feat)

        if self.training:
            if self.ID_LOSS_TYPE in ('arcface', 'cosface', 'amsoftmax', 'circle'):
                cls_score = self.classifier(feat, label)
            else:
                cls_score = self.classifier(feat)
            return x, cls_score, global_feat  
        else:
            if self.neck_feat == 'after':
                return x, feat
            else:
                return x, global_feat

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))
    

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))

class MambaPro(nn.Module):
    def __init__(self, num_classes, cfg, camera_num, view_num, factory):
        super(MambaPro, self).__init__()
        # # Three Modalities share the same backbone
        # self.BACKBONE = build_transformer(num_classes, cfg, camera_num, factory)
        self.image_size = cfg.INPUT.SIZE_TRAIN
        if 'vit_base_patch16_224' in cfg.MODEL.TRANSFORMER_TYPE:
            self.feat_dim = 768
        elif 'ViT-B-16' in cfg.MODEL.TRANSFORMER_TYPE:
            self.feat_dim = 512
        self.BACKBONE = build_transformer(num_classes, cfg, camera_num, view_num, factory,feat_dim=self.feat_dim)
        self.num_classes = num_classes
                
        self.num_patches = int(cfg.INPUT.SIZE_TRAIN[0] // cfg.MODEL.STRIDE_SIZE[0]) * int(
            cfg.INPUT.SIZE_TRAIN[1] // cfg.MODEL.STRIDE_SIZE[1])
        # Ratio means the keep ratio of the patches in each head
        self.ratio = (1 / self.num_patches) * int(cfg.MODEL.HEAD_KEEP)
        self.SFTS = SFTS(ratio=self.ratio, image_size =self.image_size)
        self.FUSE_block = BlockMask(num_class=num_classes, dim=self.feat_dim, num_heads=16, mlp_ratio=4.,
                                    qkv_bias=False, momentum=0.8)
        self.RGB_REDUCE = nn.Linear(2 * self.feat_dim, self.feat_dim)
        self.RGB_REDUCE.apply(weights_init_kaiming)
        self.NIR_REDUCE = nn.Linear(2 * self.feat_dim, self.feat_dim)
        self.NIR_REDUCE.apply(weights_init_kaiming)
        self.TIR_REDUCE = nn.Linear(2 * self.feat_dim, self.feat_dim)
        self.TIR_REDUCE.apply(weights_init_kaiming)

        # The output learning params of fused features
        self.FUSE_HEAD = nn.Linear(3 * self.feat_dim, num_classes, bias=False)
        self.FUSE_BN = nn.BatchNorm1d(3 * self.feat_dim)
        self.FUSE_HEAD.apply(weights_init_classifier)

        self.direct = cfg.MODEL.DIRECT
        if self.direct:
            self.classifier = nn.Linear(3 * self.feat_dim, self.num_classes, bias=False)
            self.classifier.apply(weights_init_classifier)
            self.bottleneck = nn.BatchNorm1d(3 * self.feat_dim)
            self.bottleneck.bias.requires_grad_(False)
            self.bottleneck.apply(weights_init_kaiming)
        else:
            self.classifier_v_nir = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_v_nir.apply(weights_init_classifier)
            self.bottleneck_v_nir = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_v_nir.bias.requires_grad_(False)
            self.bottleneck_v_nir.apply(weights_init_kaiming)

            self.classifier_v_tir = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_v_tir.apply(weights_init_classifier)
            self.bottleneck_v_tir = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_v_tir.bias.requires_grad_(False)
            self.bottleneck_v_tir.apply(weights_init_kaiming)

            self.classifier_v_rgb = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_v_rgb.apply(weights_init_classifier)
            self.bottleneck_v_rgb = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_v_rgb.bias.requires_grad_(False)
            self.bottleneck_v_rgb.apply(weights_init_kaiming)

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    # def flops(self, shape=(3, 256, 128)):
    #     if self.image_size[0] != shape[1] or self.image_size[1] != shape[2]:
    #         shape = (3, self.image_size[0], self.image_size[1])
    #         # For vehicle reid, the input shape is (3, 128, 256)
    #     supported_ops = give_supported_ops()
    #     model = copy.deepcopy(self)
    #     model.cuda().eval()
    #     input_r = torch.randn((1, *shape), device=next(model.parameters()).device)
    #     input_n = torch.randn((1, *shape), device=next(model.parameters()).device)
    #     input_t = torch.randn((1, *shape), device=next(model.parameters()).device)
    #     input_m = torch.randn((1, *shape), device=next(model.parameters()).device)
    #     cam_label = 0
    #     input = {"RGB": input_r, "NI": input_n, "TI": input_t, "mask_r": input_m, "cam_label": cam_label}
    #     Gflops, unsupported = flop_count(model=model, inputs=(input,), supported_ops=supported_ops)
    #     print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
    #     print(
    #         "The out_proj here is called by the nn.MultiheadAttention, which has been calculated in th .forward(), so just ignore it.")
    #     print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
    #     print("For the bottleneck or classifier, it is not calculated during inference, so just ignore it.")
    #     print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
    #     del model, input
    #     return sum(Gflops.values()) * 1e9

    def forward(self, x, label=None, cam_label=None, view_label=None, img_path=None, mode=1,
                writer=None, epoch=None):
        if self.training:
            RGB = x['RGB']
            NIR = x['NI']
            TIR = x['TI']

            mask_processed = x['mask_r']
            
            RGB_feat, RGB_score, RGB_global =  self.BACKBONE(RGB, cam_label=cam_label, view_label=view_label,
                                                            modality='rgb')
            NIR_feat, NIR_score, NIR_global = self.BACKBONE(NIR, cam_label=cam_label, view_label=view_label, modality='nir')
            TIR_feat, TIR_score, TIR_global = self.BACKBONE(TIR, cam_label=cam_label, view_label=view_label, modality='tir')

            RGB_feat_s, NIR_feat_s, TIR_feat_s= self.SFTS(RGB_feat=RGB_feat, NIR_feat=NIR_feat,
                                    TIR_feat=TIR_feat, mask_processed=mask_processed ,img_path=img_path,
                                                                           epoch=epoch, writer=writer)
            
            feat_s= self.FUSE_block(RGB_feat_s, NIR_feat_s, TIR_feat_s, label=label,
                                                epoch=1)

            RGB_feat_s = feat_s[:, :RGB_feat_s.shape[1]]
            NIR_feat_s = feat_s[:, RGB_feat_s.shape[1]:RGB_feat_s.shape[1] + NIR_feat_s.shape[1]]
            TIR_feat_s = feat_s[:, RGB_feat_s.shape[1] + NIR_feat_s.shape[1]:]

            RGB_cls = RGB_feat_s[:, 0, :]
            NIR_cls = NIR_feat_s[:, 0, :]
            TIR_cls = TIR_feat_s[:, 0, :]

            RGB_patch = RGB_feat_s[:, 1:, :]
            NIR_patch = NIR_feat_s[:, 1:, :]
            TIR_patch = TIR_feat_s[:, 1:, :]

            row_sum = torch.sum(RGB_patch, dim=2)
            num = (row_sum != 0).sum(dim=1).unsqueeze(-1)

            RGB_patch = torch.sum(RGB_patch, dim=1) / num
            NIR_patch = torch.sum(NIR_patch, dim=1) / num
            TIR_patch = torch.sum(TIR_patch, dim=1) / num

            rgb = self.RGB_REDUCE(torch.cat([RGB_cls, RGB_patch], dim=-1))
            nir = self.NIR_REDUCE(torch.cat([NIR_cls, NIR_patch], dim=-1))
            tir = self.TIR_REDUCE(torch.cat([TIR_cls, TIR_patch], dim=-1))
            cls4t = torch.cat([rgb, nir, tir], dim=-1)
            score = self.FUSE_HEAD(self.FUSE_BN(cls4t))

            if self.direct:
                ori = torch.cat([RGB_global, NIR_global, TIR_global], dim=-1)
                ori_global = self.bottleneck(ori)
                ori_score = self.classifier(ori_global)
                return ori_score, ori, score, cls4t
            else:
                score_rgb_v = self.classifier_v_rgb(self.bottleneck_v_rgb(RGB_global))
                score_nir_v = self.classifier_v_nir(self.bottleneck_v_nir(NIR_global))
                score_tir_v = self.classifier_v_tir(self.bottleneck_v_tir(TIR_global))
                return score_rgb_v, RGB_global, score_nir_v, NIR_global, score_tir_v, TIR_global, score, cls4t
        
        else:
            RGB = x['RGB']
            NIR = x['NI']
            TIR = x['TI']
            mask_processed = x['mask_r']
            
            RGB_feat, RGB_global =  self.BACKBONE(RGB, cam_label=cam_label, view_label=view_label,
                                                            modality='rgb')
            NIR_feat, NIR_global = self.BACKBONE(NIR, cam_label=cam_label, view_label=view_label, modality='nir')
            TIR_feat, TIR_global = self.BACKBONE(TIR, cam_label=cam_label, view_label=view_label, modality='tir')
            
            
            RGB_feat_s, NIR_feat_s, TIR_feat_s= self.SFTS(RGB_feat=RGB_feat, NIR_feat=NIR_feat,
                                    TIR_feat=TIR_feat, mask_processed=mask_processed, img_path=img_path,
                                                                           epoch=epoch, writer=writer)#,####

            feat_s = self.FUSE_block(RGB_feat_s, NIR_feat_s, TIR_feat_s, label=label,
                                     epoch=1)

            RGB_feat_s = feat_s[:, :RGB_feat_s.shape[1]]
            NIR_feat_s = feat_s[:, RGB_feat_s.shape[1]:RGB_feat_s.shape[1] + NIR_feat_s.shape[1]]
            TIR_feat_s = feat_s[:, RGB_feat_s.shape[1] + NIR_feat_s.shape[1]:]

            RGB_cls = RGB_feat_s[:, 0, :]
            NIR_cls = NIR_feat_s[:, 0, :]
            TIR_cls = TIR_feat_s[:, 0, :]

            RGB_patch = RGB_feat_s[:, 1:, :]
            NIR_patch = NIR_feat_s[:, 1:, :]
            TIR_patch = TIR_feat_s[:, 1:, :]
           
            row_sum = torch.sum(RGB_patch, dim=2)
            num = (row_sum != 0).sum(dim=1).unsqueeze(-1)
            RGB_patch = torch.sum(RGB_patch, dim=1) / num
            NIR_patch = torch.sum(NIR_patch, dim=1) / num
            TIR_patch = torch.sum(TIR_patch, dim=1) / num
            
            rgb = self.RGB_REDUCE(torch.cat([RGB_cls, RGB_patch], dim=-1))
            nir = self.NIR_REDUCE(torch.cat([NIR_cls, NIR_patch], dim=-1))
            tir = self.TIR_REDUCE(torch.cat([TIR_cls, TIR_patch], dim=-1))
            cls4t = torch.cat([rgb, nir, tir], dim=-1)
            
            return cls4t


__factory_T_type = {
    'vit_base_patch16_224': vit_base_patch16_224,
    'deit_base_patch16_224': vit_base_patch16_224,
    'vit_small_patch16_224': vit_small_patch16_224,
    'deit_small_patch16_224': deit_small_patch16_224,
    't2t_vit_t_14': t2t_vit_t_14,
    't2t_vit_t_24': t2t_vit_t_24,
}


def make_model(cfg, num_class, camera_num, view_num=0):
    model = MambaPro(num_class, cfg, camera_num, view_num, __factory_T_type)
    print('===========Building MambaPro===========')
    return model

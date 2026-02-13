import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import pretraining.tools as tools
from torchvision.models.resnet import conv3x3, resnet18, resnet50,resnet101
from torchvision.models.efficientnet import (
    efficientnet_b0,
    efficientnet_b1,
    efficientnet_b2,
    efficientnet_b3,
    efficientnet_b4,
    efficientnet_b5,
    efficientnet_b6,
    efficientnet_b7,
    efficientnet_v2_s,
    efficientnet_v2_m,
    efficientnet_v2_l,
    EfficientNet_B0_Weights,
    EfficientNet_B1_Weights,
    EfficientNet_B2_Weights,
    EfficientNet_B3_Weights,
    EfficientNet_B4_Weights,
    EfficientNet_B5_Weights,
    EfficientNet_B6_Weights,
    EfficientNet_B7_Weights,
    EfficientNet_V2_S_Weights,
    EfficientNet_V2_M_Weights,
    EfficientNet_V2_L_Weights,
)
from torchvision.models.vision_transformer import (
    vit_b_16,
    vit_b_32,
    vit_l_16,
    vit_l_32,
    ViT_B_16_Weights,
    ViT_B_32_Weights,
    ViT_L_16_Weights,
    ViT_L_32_Weights,
)


class BasicBlockV2(nn.Module):
    """
    Basic Residual Block of ResNet V2
    """
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlockV2, self).__init__()
        self.relu = nn.ReLU(inplace=True)

        self.bn1 = nn.BatchNorm2d(inplanes)
        self.conv1 = conv3x3(inplanes, planes, stride=stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes, stride=1)

        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        # Phase 1
        out = self.bn1(x)
        out = self.relu(out)
        if self.downsample is not None:
            residual = self.downsample(out)
        out = self.conv1(out)

        # Phase 2
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)

        out += residual

        return out


class BasicBlockV1(nn.Module):
    """
    Basic Residual Block of ResNet V1
    """
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlockV1, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNetV2(nn.Module):
    """
    Adapted fom torchvision ResNet, converted to v2
    """
    def __init__(self,
                 input_channels, num_filters,
                 first_layer_kernel_size, first_layer_conv_stride,
                 blocks_per_layer_list, block_strides_list, block_fn,
                 first_layer_padding=0,
                 first_pool_size=None, first_pool_stride=None, first_pool_padding=0,
                 growth_factor=2):
        super(ResNetV2, self).__init__()
        self.first_conv = nn.Conv2d(
            in_channels=input_channels, out_channels=num_filters,
            kernel_size=first_layer_kernel_size,
            stride=first_layer_conv_stride,
            padding=first_layer_padding,
            bias=False,
        )
        self.first_pool = nn.MaxPool2d(
            kernel_size=first_pool_size,
            stride=first_pool_stride,
            padding=first_pool_padding,
        )

        self.layer_list = nn.ModuleList()
        current_num_filters = num_filters
        self.inplanes = num_filters
        for i, (num_blocks, stride) in enumerate(zip(
                blocks_per_layer_list, block_strides_list)):
            self.layer_list.append(self._make_layer(
                block=block_fn,
                planes=current_num_filters,
                blocks=num_blocks,
                stride=stride,
            ))
            current_num_filters *= growth_factor
        self.final_bn = nn.BatchNorm2d(
            current_num_filters // growth_factor * block_fn.expansion
        )
        self.relu = nn.ReLU()

        # Expose attributes for downstream dimension computation
        self.num_filters = num_filters
        self.growth_factor = growth_factor

    def forward(self, x):
        h = self.first_conv(x)
        h = self.first_pool(h)
        for i, layer in enumerate(self.layer_list):
            h = layer(h)
        h = self.final_bn(h)
        h = self.relu(h)
        return h

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = nn.Sequential(
            nn.Conv2d(self.inplanes, planes * block.expansion,
                      kernel_size=1, stride=stride, bias=False),
        )

        layers_ = [
            block(self.inplanes, planes, stride, downsample)
        ]
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers_.append(block(self.inplanes, planes))

        return nn.Sequential(*layers_)


class ResNetV1(nn.Module):
    """
    Class that represents a ResNet with classifier sequence removed
    """
    def __init__(self, initial_filters, block, layers, input_channels=1):

        self.inplanes = initial_filters
        self.num_layers = len(layers)
        super(ResNetV1, self).__init__()

        # initial sequence
        # the first sequence only has 1 input channel which is different from original ResNet
        self.conv1 = nn.Conv2d(input_channels, initial_filters, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(initial_filters)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # residual sequence
        for i in range(self.num_layers):
            num_filters = initial_filters * pow(2,i)
            num_stride = (1 if i == 0 else 2)
            setattr(self, 'layer{0}'.format(i+1), self._make_layer(block, num_filters, layers[i], stride=num_stride))
        self.num_filter_last_seq = initial_filters * pow(2, self.num_layers-1)

        # initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        # first sequence
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # residual sequences
        for i in range(self.num_layers):
            x = getattr(self, 'layer{0}'.format(i+1))(x)
        return x


class DownsampleNetworkResNet18V1(nn.Module):
    """
    Downsampling using ResNet V1
    First conv is 7*7, stride 2, padding 3, cut 1/2 resolution
    """
    def __init__(self):
        super(DownsampleNetworkResNet18V1, self).__init__()
        self.f = []
        # backbone = resnet101(pretrained=True)
        backbone = resnet50(pretrained=True)
        # backbone = resnet18(pretrained=True)

        
        for name, module in backbone.named_children():
            if name != 'fc' and name != 'avgpool':
                self.f.append(module)
        #print(self.f)
        # encoder
        self.f = nn.Sequential(*self.f)

    def forward(self, x):
        last_feature_map = self.f(x)
        #print(last_feature_map.shape)
        return last_feature_map


class AbstractMILUnit:
    """
    An abstract class that represents an MIL unit module
    """
    def __init__(self, parameters, parent_module):
        self.parameters = parameters
        self.parent_module = parent_module


class PostProcessingStandard(nn.Module):
    """
    Unit in Global Network that takes in x_out and produce saliency maps
    """
    def __init__(self, parameters):
        super(PostProcessingStandard, self).__init__()
        # map all filters to output classes
        self.gn_conv_last = nn.Conv2d(parameters["post_processing_dim"]*4,
                                      parameters["num_classes"],
                                      (1, 1), bias=False)

    def forward(self, x_out):
        out = self.gn_conv_last(x_out)
        return out


class GlobalNetwork(AbstractMILUnit):
    """
    Implementation of Global Network using ResNet-22
    """
    def   __init__(self, parameters, parent_module):
        super(GlobalNetwork, self).__init__(parameters, parent_module)
        # downsampling-branch4
        if "use_v1_global" in parameters and parameters["use_v1_global"]:
            self.downsampling_branch = DownsampleNetworkResNet18V1()
        else:
            self.downsampling_branch = ResNetV2(input_channels=1, num_filters=16,
                     # first conv layer
                     first_layer_kernel_size=(7, 7), first_layer_conv_stride=2,
                     first_layer_padding=3,
                     # first pooling layer
                     first_pool_size=3, first_pool_stride=2, first_pool_padding=0,
                     # res blocks architecture
                     blocks_per_layer_list=[2, 2, 2, 2, 2],
                     block_strides_list=[1, 2, 2, 2, 2],
                     block_fn=BasicBlockV2,
                     growth_factor=2)
        # post-processing
        self.postprocess_module = PostProcessingStandard(parameters)

    def add_layers(self):
        self.parent_module.ds_net = self.downsampling_branch
        self.parent_module.left_postprocess_net = self.postprocess_module

    def forward(self, x):
        # retrieve results from downsampling network at all 4 levels
        last_feature_map = self.downsampling_branch.forward(x)
        # feed into postprocessing network
        cam = self.postprocess_module.forward(last_feature_map)
        return last_feature_map, cam


class GlobalTransformerNetwork(AbstractMILUnit):
    """
    Transformer-based global network.

    Design goals (for DCG/DCG_transformer):
    - Produce a fixed-resolution saliency map with size == parameters["cam_size"] (default 7x7)
    - Return the same output interface as GlobalNetwork.forward():
        (global_feature_map, saliency_map)
      where:
        global_feature_map: [B, post_processing_dim*4, H_cam, W_cam]  (default [B, 2048, 7, 7])
        saliency_map:       [B, num_classes,          H_cam, W_cam]  (default [B, C,    7, 7])
    - No extra 1x1 conv "postprocess" stage; classification/CAM is produced directly from tokens
      via a linear head.
    """

    def __init__(self, parameters, parent_module):
        super(GlobalTransformerNetwork, self).__init__(parameters, parent_module)

        cam_h, cam_w = parameters.get("cam_size", (7, 7))
        self.cam_size = (cam_h, cam_w)

        self.num_classes = parameters["num_classes"]
        self.out_feat_dim = parameters["post_processing_dim"] * 4

        # Transformer hyper-params (reasonable defaults; can be overridden via parameters dict)
        self.d_model = int(parameters.get("global_transformer_dim", 256))
        self.nhead = int(parameters.get("global_transformer_heads", 8))
        self.num_layers = int(parameters.get("global_transformer_layers", 4))
        self.mlp_dim = int(parameters.get("global_transformer_mlp_dim", self.d_model * 4))
        self.dropout = float(parameters.get("global_transformer_dropout", 0.0))

        if self.d_model % self.nhead != 0:
            raise ValueError(
                f"global_transformer_dim ({self.d_model}) must be divisible by "
                f"global_transformer_heads ({self.nhead})."
            )

        # NOTE: Global branch historically used ResNet50 pretrained, which expects 3 channels.
        # To stay compatible, we map input to 3 channels if needed, and embed per-location
        # vectors (no Conv2d needed).
        self.pool_to_cam = nn.AdaptiveAvgPool2d(self.cam_size)
        self.token_embed = nn.Linear(3, self.d_model, bias=False)

        seq_len = cam_h * cam_w
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, self.d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.mlp_dim,
            dropout=self.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=self.num_layers)

        self.feat_head = nn.Linear(self.d_model, self.out_feat_dim, bias=False)
        self.cam_head = nn.Linear(self.d_model, self.num_classes, bias=False)

        self._init_parameters()

    def _init_parameters(self):
        # Small init helps stability when training from scratch.
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.token_embed.weight)
        nn.init.xavier_uniform_(self.feat_head.weight)
        nn.init.xavier_uniform_(self.cam_head.weight)

    def add_layers(self):
        # Attach submodules to parent nn.Module so parameters are registered.
        self.parent_module.gn_pool_to_cam = self.pool_to_cam
        self.parent_module.gn_token_embed = self.token_embed
        self.parent_module.gn_pos_embed = self.pos_embed
        self.parent_module.gn_transformer = self.encoder
        self.parent_module.gn_feat_head = self.feat_head
        self.parent_module.gn_cam_head = self.cam_head

    def forward(self, x):
        """
        x: [B, C, H, W]
        returns:
          global_feature_map: [B, out_feat_dim, H_cam, W_cam]
          saliency_map:       [B, num_classes, H_cam, W_cam]
        """
        if x.dim() != 4:
            raise ValueError(f"Expected input with shape [B,C,H,W], got {tuple(x.shape)}")

        # Ensure 3-channel input for token embedding.
        if x.size(1) == 1:
            x = x.expand(-1, 3, -1, -1)
        elif x.size(1) != 3:
            # fall back to first 3 channels to avoid changing parameters
            x = x[:, :3, :, :]

        # Force fixed CAM grid (e.g., 7x7) for downstream ROI selection.
        x_cam = self.pool_to_cam(x)  # [B, 3, H_cam, W_cam]
        b, c, h, w = x_cam.shape
        seq_len = h * w

        # [B, 3, H_cam, W_cam] -> [B, H_cam*W_cam, 3]
        tokens = x_cam.flatten(2).transpose(1, 2)
        tokens = self.token_embed(tokens)  # [B, seq_len, d_model]

        # Add positional embeddings.
        pos = self.pos_embed
        if pos.size(1) != seq_len:
            # Safety: regenerate positional embedding on the fly if cam_size changed.
            # (Keeps shape correctness; for training, keep cam_size fixed.)
            pos = pos[:, :seq_len, :]
        tokens = tokens + pos

        # Transformer encoding.
        tokens = self.encoder(tokens)  # [B, seq_len, d_model]

        # Produce outputs directly from tokens via linear heads (no 1x1 conv stage).
        feat_tokens = self.feat_head(tokens)  # [B, seq_len, out_feat_dim]
        cam_tokens = self.cam_head(tokens)    # [B, seq_len, num_classes]

        # Reshape back to feature maps.
        global_feature_map = feat_tokens.transpose(1, 2).contiguous().view(b, self.out_feat_dim, h, w)
        saliency_map = cam_tokens.transpose(1, 2).contiguous().view(b, self.num_classes, h, w)
        return global_feature_map, saliency_map


class GlobalViTNetwork(AbstractMILUnit):
    """
    ViT-based global network using torchvision pretrained weights.

    Key properties to match the original DCG pipeline:
    - Fixed CAM grid size: parameters["cam_size"] (default 7x7)
    - Outputs:
        h_g:  [B, post_processing_dim*4, H_cam, W_cam]  (default [B, 2048, 7, 7])
        cam:  [B, num_classes,          H_cam, W_cam]  (default [B, C,    7, 7])

    Implementation notes:
    - Uses ViT patch size 32 so 224x224 -> 7x7 patch tokens (49 tokens).
    - Uses pretrained ViT (vit_l_32 by default) to increase capacity.
    - Does NOT use a conv 1x1 postprocess stage; CAM is produced directly from tokens via a linear head.
    """

    def __init__(self, parameters, parent_module):
        super(GlobalViTNetwork, self).__init__(parameters, parent_module)

        cam_h, cam_w = parameters.get("cam_size", (7, 7))
        self.cam_size = (cam_h, cam_w)

        self.num_classes = int(parameters["num_classes"])
        self.out_feat_dim = int(parameters["post_processing_dim"] * 4)  # default 2048

        variant = str(parameters.get("global_vit_variant", "vit_l_32")).lower()
        use_pretrained = bool(parameters.get("global_vit_pretrained", True))

        if variant == "vit_l_32":
            weights = ViT_L_32_Weights.DEFAULT if use_pretrained else None
            ctor = vit_l_32
        elif variant == "vit_l_16":
            weights = ViT_L_16_Weights.DEFAULT if use_pretrained else None
            ctor = vit_l_16
        elif variant == "vit_b_32":
            weights = ViT_B_32_Weights.DEFAULT if use_pretrained else None
            ctor = vit_b_32
        elif variant == "vit_b_16":
            weights = ViT_B_16_Weights.DEFAULT if use_pretrained else None
            ctor = vit_b_16
        else:
            raise ValueError(
                f"Unsupported global_vit_variant: {variant} "
                f"(use vit_b_32/vit_b_16/vit_l_32/vit_l_16)"
            )

        try:
            self.vit = ctor(weights=weights)
        except Exception as e:
            # If pretrained weights download is unavailable, fall back to random init.
            print(f"[GlobalViTNetwork] failed to load {variant} weights={weights}: {e}. Falling back to weights=None.")
            weights = None
            self.vit = ctor(weights=None)
        self._vit_weights = weights

        # torchvision ViT has:
        # - conv_proj: patch embedding conv (stride=patch_size)
        # - encoder: transformer encoder
        # - class_token: [1,1,D]
        # We'll use patch tokens (exclude class token) as spatial tokens.
        self.vit_hidden_dim = int(self.vit.hidden_dim)

        # Token heads to produce outputs matching legacy pipeline dims
        self.feat_head = nn.Linear(self.vit_hidden_dim, self.out_feat_dim, bias=False)
        self.cam_head = nn.Linear(self.vit_hidden_dim, self.num_classes, bias=False)

        # ImageNet normalization for pretrained ViT
        if self._vit_weights is not None and hasattr(self._vit_weights, "transforms"):
            # torchvision 0.16 provides weights.transforms() but it's a callable transform pipeline,
            # not ideal inside forward. We'll store mean/std for fast normalization.
            meta = getattr(self._vit_weights, "meta", {}) or {}
            mean = meta.get("mean", (0.485, 0.456, 0.406))
            std = meta.get("std", (0.229, 0.224, 0.225))
        else:
            mean = (0.485, 0.456, 0.406)
            std = (0.229, 0.224, 0.225)
        # NOTE: this class is not an nn.Module (it follows the AbstractMILUnit pattern),
        # so we can't use register_buffer here. Keep mean/std as plain tuples and
        # materialize tensors on the correct device in forward.
        self._img_mean = tuple(float(v) for v in mean)
        self._img_std = tuple(float(v) for v in std)

        nn.init.xavier_uniform_(self.feat_head.weight)
        nn.init.xavier_uniform_(self.cam_head.weight)

    def add_layers(self):
        # Attach to parent for parameter registration consistency (matches GlobalNetwork pattern)
        self.parent_module.gn_vit = self.vit
        self.parent_module.gn_vit_feat_head = self.feat_head
        self.parent_module.gn_vit_cam_head = self.cam_head

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure 3-channel float, resize to ViT's expected image size (224)
        if x.size(1) == 1:
            x = x.expand(-1, 3, -1, -1)
        elif x.size(1) != 3:
            x = x[:, :3, :, :]

        x = x.float()
        # torchvision ViT asserts exact image size 224 in _process_input, so we resize here.
        if x.size(-1) != 224 or x.size(-2) != 224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)

        # Normalize for pretrained weights
        mean = x.new_tensor(self._img_mean).view(1, 3, 1, 1)
        std = x.new_tensor(self._img_std).view(1, 3, 1, 1)
        x = (x - mean) / std
        return x

    def forward(self, x: torch.Tensor):
        x = self._preprocess(x)

        # Equivalent to torchvision VisionTransformer.forward, but we keep patch tokens.
        n = x.shape[0]
        x = self.vit._process_input(x)  # [B, 49, D]
        batch_class_token = self.vit.class_token.expand(n, -1, -1)  # [B,1,D]
        x = torch.cat([batch_class_token, x], dim=1)  # [B, 50, D]
        x = self.vit.encoder(x)  # [B, 50, D]

        patch_tokens = x[:, 1:, :]  # [B, N, D]

        # Convert token sequence to a 2D grid and pool to cam_size (e.g., 7x7).
        b, n_tok, d = patch_tokens.shape
        grid = int(round(n_tok ** 0.5))
        if grid * grid != n_tok:
            raise ValueError(f"Expected square number of patch tokens, got {n_tok}")
        token_map = patch_tokens.transpose(1, 2).contiguous().view(b, d, grid, grid)  # [B, D, Gh, Gw]
        h, w = self.cam_size
        if (grid, grid) != (h, w):
            token_map = F.adaptive_avg_pool2d(token_map, output_size=(h, w))

        # Heads operate on pooled tokens.
        pooled_tokens = token_map.flatten(2).transpose(1, 2).contiguous()  # [B, h*w, D]
        feat_tokens = self.feat_head(pooled_tokens)  # [B,h*w,2048]
        cam_tokens = self.cam_head(pooled_tokens)    # [B,h*w,C]

        global_feature_map = feat_tokens.transpose(1, 2).contiguous().view(b, self.out_feat_dim, h, w)
        cam = cam_tokens.transpose(1, 2).contiguous().view(b, self.num_classes, h, w)
        return global_feature_map, cam


class GlobalEfficientNetNetwork(AbstractMILUnit):
    """
    EfficientNet-based global network using torchvision pretrained weights.

    Returns the same interface as GlobalNetwork.forward():
      (global_feature_map, saliency_map)
    where saliency_map is pooled to parameters["cam_size"] (default 7x7).
    """

    def __init__(self, parameters, parent_module):
        super(GlobalEfficientNetNetwork, self).__init__(parameters, parent_module)

        cam_h, cam_w = parameters.get("cam_size", (7, 7))
        self.cam_size = (int(cam_h), int(cam_w))

        self.num_classes = int(parameters["num_classes"])
        self.out_feat_dim = int(parameters["post_processing_dim"]) * 4

        variant = str(parameters.get("global_effnet_variant", "efficientnet_b0")).lower()
        use_pretrained = bool(parameters.get("global_effnet_pretrained", True))

        if variant == "efficientnet_b0":
            weights = EfficientNet_B0_Weights.DEFAULT if use_pretrained else None
            ctor = efficientnet_b0
        elif variant == "efficientnet_b1":
            weights = EfficientNet_B1_Weights.DEFAULT if use_pretrained else None
            ctor = efficientnet_b1
        elif variant == "efficientnet_b2":
            weights = EfficientNet_B2_Weights.DEFAULT if use_pretrained else None
            ctor = efficientnet_b2
        elif variant == "efficientnet_b3":
            weights = EfficientNet_B3_Weights.DEFAULT if use_pretrained else None
            ctor = efficientnet_b3
        elif variant == "efficientnet_b4":
            weights = EfficientNet_B4_Weights.DEFAULT if use_pretrained else None
            ctor = efficientnet_b4
        elif variant == "efficientnet_b5":
            weights = EfficientNet_B5_Weights.DEFAULT if use_pretrained else None
            ctor = efficientnet_b5
        elif variant == "efficientnet_b6":
            weights = EfficientNet_B6_Weights.DEFAULT if use_pretrained else None
            ctor = efficientnet_b6
        elif variant == "efficientnet_b7":
            weights = EfficientNet_B7_Weights.DEFAULT if use_pretrained else None
            ctor = efficientnet_b7
        elif variant == "efficientnet_v2_s":
            weights = EfficientNet_V2_S_Weights.DEFAULT if use_pretrained else None
            ctor = efficientnet_v2_s
        elif variant == "efficientnet_v2_m":
            weights = EfficientNet_V2_M_Weights.DEFAULT if use_pretrained else None
            ctor = efficientnet_v2_m
        elif variant == "efficientnet_v2_l":
            weights = EfficientNet_V2_L_Weights.DEFAULT if use_pretrained else None
            ctor = efficientnet_v2_l
        else:
            raise ValueError(
                f"Unsupported global_effnet_variant: {variant} "
                f"(use efficientnet_b0..b7 or efficientnet_v2_s/m/l)"
            )

        try:
            self.effnet = ctor(weights=weights)
        except Exception as e:
            print(
                f"[GlobalEfficientNetNetwork] failed to load {variant} weights={weights}: {e}. "
                f"Falling back to weights=None."
            )
            weights = None
            self.effnet = ctor(weights=None)
        self._effnet_weights = weights

        try:
            backbone_out_channels = int(self.effnet.classifier[1].in_features)
        except Exception:
            backbone_out_channels = 1280

        self.pool_to_cam = nn.AdaptiveAvgPool2d(self.cam_size)
        self.feat_proj = nn.Conv2d(backbone_out_channels, self.out_feat_dim, (1, 1), bias=False)
        self.cam_head = nn.Conv2d(backbone_out_channels, self.num_classes, (1, 1), bias=False)

        if self._effnet_weights is not None and hasattr(self._effnet_weights, "transforms"):
            t = self._effnet_weights.transforms()
            mean = getattr(t, "mean", (0.485, 0.456, 0.406))
            std = getattr(t, "std", (0.229, 0.224, 0.225))
            crop_size = getattr(t, "crop_size", [224])
            self._img_size = int(crop_size[0]) if crop_size else 224
        else:
            mean = (0.485, 0.456, 0.406)
            std = (0.229, 0.224, 0.225)
            self._img_size = 224

        self._img_mean = tuple(float(v) for v in mean)
        self._img_std = tuple(float(v) for v in std)

        nn.init.xavier_uniform_(self.feat_proj.weight)
        nn.init.xavier_uniform_(self.cam_head.weight)

    def add_layers(self):
        self.parent_module.gn_effnet = self.effnet
        self.parent_module.gn_effnet_feat_proj = self.feat_proj
        self.parent_module.gn_effnet_cam_head = self.cam_head

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) == 1:
            x = x.expand(-1, 3, -1, -1)
        elif x.size(1) != 3:
            x = x[:, :3, :, :]

        x = x.float()
        target = int(getattr(self, "_img_size", 224))
        if x.size(-1) != target or x.size(-2) != target:
            x = F.interpolate(x, size=(target, target), mode="bilinear", align_corners=False)

        mean = x.new_tensor(self._img_mean).view(1, 3, 1, 1)
        std = x.new_tensor(self._img_std).view(1, 3, 1, 1)
        return (x - mean) / std

    def forward(self, x: torch.Tensor):
        x = self._preprocess(x)

        feat = self.effnet.features(x)  # [B, C, H', W']
        feat = self.pool_to_cam(feat)   # [B, C, H_cam, W_cam]

        global_feature_map = self.feat_proj(feat)  # [B, 2048, H_cam, W_cam]
        cam = self.cam_head(feat)                  # [B, num_classes, H_cam, W_cam]
        return global_feature_map, cam


class TopTPercentAggregationFunction(AbstractMILUnit):
    """
    An aggregator that uses the SM to compute the y_global.
    Use the sum of topK value
    """
    def __init__(self, parameters, parent_module):
        super(TopTPercentAggregationFunction, self).__init__(parameters, parent_module)
        self.percent_t = parameters["percent_t"]
        self.parent_module = parent_module

    def forward(self, cam):
        batch_size, num_class, H, W = cam.size()
        cam_flatten = cam.view(batch_size, num_class, -1)
        top_t = int(round(W*H*self.percent_t))
        selected_area = cam_flatten.topk(top_t, dim=2)[0]
        return selected_area.mean(dim=2)


class RetrieveROIModule(AbstractMILUnit):
    """
    A Regional Proposal Network instance that computes the locations of the crops
    Greedy select crops with largest sums
    """
    def __init__(self, parameters, parent_module):
        super(RetrieveROIModule, self).__init__(parameters, parent_module)
        self.crop_method = "upper_left"
        self.num_crops_per_class = parameters["K"]
        self.crop_shape = parameters["crop_shape"]
        self.gpu_number = None if parameters["device_type"]!="gpu" else parameters["gpu_number"]

    def forward(self, x_original, cam_size, h_small):
        """
        Function that use the low-res image to determine the position of the high-res crops
        :param x_original: N, C, H, W pytorch tensor
        :param cam_size: (h, w)
        :param h_small: N, C, h_h, w_h pytorch tensor
        :return: N, num_classes*k, 2 numpy matrix; returned coordinates are corresponding to x_small
        """
        # retrieve parameters
        _, _, H, W = x_original.size()
        (h, w) = cam_size
        N, C, h_h, w_h = h_small.size()
        #print(h_small.size())
        # make sure that the size of h_small == size of cam_size
        assert h_h == h, "h_h!=h"
        assert w_h == w, "w_h!=w"

        # adjust crop_shape since crop shape is based on the original image
        crop_x_adjusted = int(np.round(self.crop_shape[0] * h / H))
        crop_y_adjusted = int(np.round(self.crop_shape[1] * w / W))
        crop_shape_adjusted = (crop_x_adjusted, crop_y_adjusted)

        # greedily find the box with max sum of weights
        current_images = h_small
        all_max_position = []
        # combine channels
        max_vals = current_images.view(N, C, -1).max(dim=2, keepdim=True)[0].unsqueeze(-1)
        min_vals = current_images.view(N, C, -1).min(dim=2, keepdim=True)[0].unsqueeze(-1)
        range_vals = max_vals - min_vals
        normalize_images = current_images - min_vals
        normalize_images = normalize_images / range_vals
        current_images = normalize_images.sum(dim=1, keepdim=True)

        for _ in range(self.num_crops_per_class):
            max_pos = tools.get_max_window(current_images, crop_shape_adjusted, "avg")
            all_max_position.append(max_pos)
            mask = tools.generate_mask_uplft(current_images, crop_shape_adjusted, max_pos, self.gpu_number)
            current_images = current_images * mask
        return torch.cat(all_max_position, dim=1).data.cpu().numpy()


class LocalNetwork(AbstractMILUnit):
    """
    The local network that takes a crop and computes its hidden representation
    Use ResNet
    """
    def add_layers(self):
        """
        Function that add layers to the parent module that implements nn.Module
        :return:
        """
        self.parent_module.dn_resnet = DownsampleNetworkResNet18V1()

    def forward(self, x_crop):
        """
        Function that takes in a single crop and return the hidden representation
        :param x_crop: (N,C,h,w)
        :return:
        """
        # forward propagte using ResNet
        res = self.parent_module.dn_resnet(x_crop.expand(-1, 3, -1 , -1))
        # global average pooling
        res = res.mean(dim=2).mean(dim=2)
        return res


class AttentionModule(AbstractMILUnit):
    """
    The attention module takes multiple hidden representations and compute the attention-weighted average
    Use Gated Attention Mechanism in https://arxiv.org/pdf/1802.04712.pdf
    """
    def add_layers(self):
        """
        Function that add layers to the parent module that implements nn.Module
        :return:
        """
        # The gated attention mechanism
        self.parent_module.mil_attn_V = nn.Linear(512*4, 128, bias=False)
        self.parent_module.mil_attn_U = nn.Linear(512*4, 128, bias=False)
        self.parent_module.mil_attn_w = nn.Linear(128, 1, bias=False)
        # classifier
        self.parent_module.classifier_linear = nn.Linear(512*4, self.parameters["num_classes"], bias=False)

    def forward(self, h_crops):
        """
        Function that takes in the hidden representations of crops and use attention to generate a single hidden vector
        :param h_small:
        :param h_crops:
        :return:
        """
        batch_size, num_crops, h_dim = h_crops.size()
        h_crops_reshape = h_crops.view(batch_size * num_crops, h_dim)
        # calculate the attn score
        attn_projection = torch.sigmoid(self.parent_module.mil_attn_U(h_crops_reshape)) * \
                          torch.tanh(self.parent_module.mil_attn_V(h_crops_reshape))
        attn_score = self.parent_module.mil_attn_w(attn_projection)
        # use softmax to map score to attention
        attn_score_reshape = attn_score.view(batch_size, num_crops)
        attn = F.softmax(attn_score_reshape, dim=1)

        # final hidden vector
        z_weighted_avg = torch.sum(attn.unsqueeze(-1) * h_crops, 1)

        # map to the final layer
        y_crops = self.parent_module.classifier_linear(z_weighted_avg)
        return z_weighted_avg, attn, y_crops

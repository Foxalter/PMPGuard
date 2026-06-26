# Multi-Grained Vision Language Pre-Training: Aligning Texts with Visual Concepts (https://arxiv.org/abs/2111.08276)
# Github: https://github.com/zengyan-97/X-VLM
# Copyright (c) 2022, ByteDance Inc.
# All rights reserved.

import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from functools import partial

from models import box_ops

from models.vit import VisionTransformer, interpolate_pos_embed
from models.clip_vit import CLIPVisionTransformer
from models.swin_transformer import SwinTransformer, interpolate_relative_pos_embed, Mlp
from transformers import BertModel, BertConfig
# from models.bert import BertModel, BertConfig
# from models.xbert import BertConfig, BertForMaskedLM, BertModel
# from models.xroberta import RobertaConfig, RobertaForMaskedLM, RobertaModel
from models._Bert import TextNet
from utils import read_json


class AllGather(torch.autograd.Function):
    """An autograd function that performs allgather on a tensor."""

    @staticmethod
    def forward(ctx, tensor, rank, world_size):
        output = [torch.empty_like(tensor) for _ in range(world_size)]
        dist.all_gather(output, tensor)
        ctx.rank = rank
        ctx.batch_size = tensor.shape[0]
        return torch.cat(output, 0)

    @staticmethod
    def backward(ctx, grad_output):
        return (
            grad_output[ctx.batch_size * ctx.rank: ctx.batch_size * (ctx.rank + 1)],
            None,
            None
        )


allgather = AllGather.apply


def build_vision_encoder(config, load_params=False):
    """
    Args:
        load_params: False when building fine-tuning models
    """
    num_patches = (config['image_res'] // config['patch_size']) ** 2

    if config['use_clip_vit']:  # good performance, but only base model available
        vision_config = read_json(config['vision_config'])
        assert config['patch_size'] == vision_config['patch_size']
        vision_width = vision_config['vision_width']

        vision_encoder = CLIPVisionTransformer(image_size=config['image_res'], patch_size=vision_config['patch_size'],
                                               hidden_size=vision_config['vision_width'],
                                               hidden_act=vision_config['hidden_act'],
                                               num_attention_heads=vision_config['num_attention_heads'],
                                               attention_dropout=vision_config['attention_dropout'],
                                               intermediate_size=vision_config['intermediate_size'],
                                               num_hidden_layers=vision_config['num_hidden_layers'],
                                               local_attn_depth=vision_config['local_attn_depth'])

        if load_params:
            # download from https://huggingface.co/openai/clip-vit-base-patch16/tree/main
            state_dict_orig = torch.load(vision_config['ckpt'], map_location="cpu")
            state_dict = {}
            for k, v in state_dict_orig.items():
                if k.startswith('vision_model.'):
                    k = k[13:]
                    if k.startswith('embeddings.'):
                        k = k[11:]
                        k = k.replace('patch_embedding.weight', 'patch_embed.weight')
                        k = k.replace('position_embedding.weight', 'pos_embed.weight')

                    if k != 'position_ids':
                        state_dict[k] = v

            pos_embed_reshaped = interpolate_pos_embed(state_dict['pos_embed.weight'].unsqueeze(dim=0),
                                                       num_patches=num_patches, num_extra_tokens=1)
            state_dict['pos_embed.weight'] = pos_embed_reshaped.squeeze(dim=0)

    elif config['use_swin']:
        vision_config = read_json(config['vision_config'])
        assert config['image_res'] == vision_config['image_res']
        assert config['patch_size'] == 32
        vision_width = vision_config['vision_width']

        vision_encoder = SwinTransformer(img_size=vision_config['image_res'],
                                         patch_size=4,
                                         in_chans=3,
                                         embed_dim=vision_config['embed_dim'],
                                         depths=vision_config['depths'],
                                         num_heads=vision_config['num_heads'],
                                         window_size=vision_config['window_size'],
                                         mlp_ratio=4.,
                                         qkv_bias=True,
                                         drop_rate=0.0,
                                         drop_path_rate=0.1,
                                         ape=False,
                                         patch_norm=True,
                                         use_checkpoint=False)

        if load_params:
            # download from https://github.com/microsoft/Swin-Transformer
            state_dict = torch.load(vision_config['ckpt'], map_location="cpu")['model']

            for k in list(state_dict.keys()):
                if 'relative_position_bias_table' in k:
                    dst_num_pos = (2 * vision_config['window_size'] - 1) ** 2
                    state_dict[k] = interpolate_relative_pos_embed(state_dict[k], dst_num_pos, param_name=k)
                elif ('relative_position_index' in k) or ('attn_mask' in k):
                    del state_dict[k]
    elif config['use_Cswin']:
        pass

    else:  # deit, worse than clip-vit/swin...
        assert config['patch_size'] == 16
        vision_width = 768

        vision_encoder = VisionTransformer(
            img_size=config['image_res'], patch_size=config['patch_size'], embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            local_attn_depth=4)

        if load_params:
            # download from https://dl.fbaipublicfiles.com/deit/deit_base_patch16_224-b5f2ef4d.pth
            state_dict = torch.load("data/deit_base_patch16_224-b5f2ef4d.pth", map_location="cpu")["model"]
            pos_embed_reshaped = interpolate_pos_embed(state_dict['pos_embed'], num_patches=num_patches, num_extra_tokens=1)
            state_dict['pos_embed'] = pos_embed_reshaped

    if load_params:
        print("### Load ViT: ", flush=True)
        msg = vision_encoder.load_state_dict(state_dict, strict=False)
        print("missing_keys: ", msg.missing_keys)
        print("unexpected_keys: ", msg.unexpected_keys)

    return vision_encoder, vision_width

def build_text_encoder(config, load_text_params=False):
    # 加载text config
    text_config = read_json(config['text_config'])
    text_width = text_config['hidden_size']
    # 建立bert模型
    bert_config = BertConfig.from_json_file(config['text_config'])
    text_encoder = BertModel(bert_config)

    if load_text_params:
        # 加载预训练参数
        print("### Load Trans-Encoder[Bert-B]: ", flush=True)
        init_checkpoint = config['text_encoder'] + '/pytorch_model.bin'
        state_dict = torch.load(init_checkpoint, map_location='cpu')
        text_encoder.load_state_dict(state_dict, strict=False)
        # 更新参数
        for child in text_encoder.children():
            for param in child.parameters():
                param.requires_grad = True

    return text_encoder, text_width


def build_mlp(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, input_dim * 2),
        nn.LayerNorm(input_dim * 2),
        nn.GELU(),
        nn.Linear(input_dim * 2, output_dim)
    )


def load_pretrained(ckpt_rpath, config, is_eval=False, load_text=False):
    checkpoint = torch.load(ckpt_rpath, map_location='cpu')
    state_dict = checkpoint['model'] if 'model' in checkpoint.keys() else checkpoint

    if is_eval:
        return state_dict

    num_patches = (config['image_res'] // config['patch_size']) ** 2

    print("### Loading pretrained vision encoder", flush=True)
    if config['use_clip_vit']:
        del state_dict['vision_encoder.position_ids']
        pos_embed_reshaped = interpolate_pos_embed(state_dict['vision_encoder.pos_embed.weight'].unsqueeze(dim=0),
                                                   num_patches=num_patches, num_extra_tokens=1)
        state_dict['vision_encoder.pos_embed.weight'] = pos_embed_reshaped.squeeze(dim=0)

    elif config['use_swin']:

        window_size = read_json(config['vision_config'])['window_size']

        for k in list(state_dict.keys()):
            if 'relative_position_bias_table' in k:
                dst_num_pos = (2 * window_size - 1) ** 2
                state_dict[k] = interpolate_relative_pos_embed(state_dict[k], dst_num_pos, param_name=k)
            elif ('relative_position_index' in k) or ('attn_mask' in k):
                del state_dict[k]

    else:
        pos_embed_reshaped = interpolate_pos_embed(state_dict['vision_encoder.pos_embed'],
                                                   num_patches=num_patches, num_extra_tokens=1)
        state_dict['vision_encoder.pos_embed'] = pos_embed_reshaped

    if load_text:
        print("### Loading pretrained text encoder", flush=True)
        for key in list(state_dict.keys()):
            if 'text_encoder.' in key:
                if config['use_roberta']:
                    if 'roberta.' in key:
                        encoder_key = key.replace('roberta.', '')
                        state_dict[encoder_key] = state_dict[key]
                        del state_dict[key]

                else:
                    if 'bert.' in key:
                        encoder_key = key.replace('bert.', '')
                        state_dict[encoder_key] = state_dict[key]
                        del state_dict[key]

    return state_dict

class GRU(nn.Module):
    def __init__(self, input_num, hidden_num, output_num, layer_num, bidirectional, dropout):
        super(GRU, self).__init__()
        self.GRU_layer = nn.GRU(input_size=input_num,
                                hidden_size=hidden_num,
                                num_layers=layer_num,
                                bidirectional=bidirectional,
                                dropout = 0 if layer_num < 2 else dropout,
                                batch_first=True)
        self.fc = nn.Linear(hidden_num*2 if bidirectional else hidden_num, output_num)
        self.dropout = nn.Dropout(dropout)
        # self.norm = nn.LayerNorm(hidden_num*2 if bidirectional else hidden_num)

        # self.hidden = None
    def forward(self, x):
        # x = x.data
        _, hidden = self.GRU_layer(x)

        if self.GRU_layer.bidirectional:
            hidden = self.dropout(torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1))
        else:
            hidden = self.dropout(hidden[-1, :, :])
        # x = self.fc(x)
        return self.fc(hidden)

class TextMixNN(nn.Module):
    def __init__(self, layer = 2, text_width=768):
        super(TextMixNN, self).__init__()
        self.layer = layer
        self.text_width = text_width
        # self.init_params = []
        self.alpha = nn.Parameter(torch.ones([]))/3
        # self.init_params.extend(['alpha'])

        self.beta = nn.Parameter(torch.ones([]))/3
        # self.init_params.extend(['beta'])

        self.gamma = nn.Parameter(torch.ones([]))/3
        # self.init_params.extend(['gamma'])
        self.GRU = GRU(input_num=self.text_width,
                       hidden_num=self.text_width * 2,
                       output_num=self.text_width,
                       layer_num=2,
                       bidirectional=True,
                       dropout=0.1)
    def forward(self, x):
        # x = x.detach()
        # x = x.data
        mix = x[: ,0 ,:]
        # temp = x
        for i in range(self.layer):
            # x[: ,0 ,:] = mix
            cls = mix
            bigru = self.GRU(x[: ,1: ,:])
            pool = torch.mean(x[: ,1: ,:], dim=1)
            mix = self.alpha*cls + self.beta*bigru + self.gamma*pool
        return mix
class CrossAttention(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(CrossAttention, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.query = nn.Linear(in_dim, out_dim, bias=False)
        self.key = nn.Linear(in_dim, out_dim, bias=False)
        self.value = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, y):
        batch_size = x.shape[0]
        num_queries = x.shape[1]
        num_keys = y.shape[1]
        x = self.query(x)
        y = self.key(y)

        attn_scores = torch.matmul(x, y.transpose(-2, -1)) / (self.out_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        V = self.value(y)
        output = torch.bmm(attn_weights, V)
        return output

class Misperception(nn.Module):
    def __init__(self, dim):
        super(Misperception, self).__init__()
        self.mlp = build_mlp(dim, 2)
    def forward(self, x):
        x = self.mlp(x)
        return torch.sigmoid(x[:,1])


class Attention(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout):
        super(Attention, self).__init__()
        self.hid_dim = hid_dim
        self.n_heads = n_heads
        assert hid_dim % n_heads == 0
        self.query = nn.Linear(hid_dim, hid_dim * n_heads)
        self.key = nn.Linear(hid_dim, hid_dim * n_heads)
        self.value = nn.Linear(hid_dim, hid_dim * n_heads)
        self.fc = nn.Linear(hid_dim * n_heads, hid_dim)
        self.drop = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([hid_dim // n_heads])).cuda()

    def forward(self, query, key, value):
        # batch_size = x.shape[0]
        # num_queries = x.shape[1]
        # num_keys = y.shape[1]
        bsz = query.shape[0]
        Q = self.query(query)
        K = self.key(key)
        V = self.value(value)

        Q = Q.view(bsz, -1, self.n_heads, self.hid_dim ).permute(0, 2, 1, 3)
        K = K.view(bsz, -1, self.n_heads, self.hid_dim ).permute(0, 2, 1, 3)
        V = V.view(bsz, -1, self.n_heads, self.hid_dim ).permute(0, 2, 1, 3)

        attention = torch.matmul(Q, K.permute(0, 1, 3, 2)) / self.scale
        attention = self.drop(torch.softmax(attention, dim=-1))

        x = torch.matmul(attention, V)
        x = x.permute(0, 2, 1, 3).contiguous()

        x = x.view(bsz, -1)
        x = self.fc(x)

        return x.contiguous()

class BaseTransformer(nn.Module):
    def __init__(self, config=None, load_vision_params=False, load_text_params=True,
                 use_contrastive_loss=False, use_matching_loss=False, use_mlm_loss=False, use_bbox_loss=False,
                 use_triplet_loss=False,fusion_feature=False,
                 config_text=None):
        super().__init__()
        self.init_params = []  # train from scratch with larger lr
        self.beta = 0.1439592188037251
        self.vision_encoder, vision_width = build_vision_encoder(config, load_params=True)
        self.text_encoder = BertModel.from_pretrained('/home/SSD_248/ouyangpx/CMR/RSCMITR/PreTrainModel/data/bert-base-uncased', add_pooling_layer=False)
        self.vision_width = vision_width
        self.text_width = self.text_encoder.config.hidden_size  # i.e. cross_width
        self.ce = nn.CrossEntropyLoss()
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

        if use_contrastive_loss:
            self.embed_dim = config['embed_dim']
            self.vision_proj = nn.Linear(self.vision_width, self.embed_dim)
            self.text_proj = nn.Linear(self.text_width, self.embed_dim)
            self.init_params.extend(['vision_proj.' + n for n, _ in self.vision_proj.named_parameters()])
            self.init_params.extend(['text_proj.' + n for n, _ in self.text_proj.named_parameters()])

            # self.vision_fc = nn.Linear(self.embed_dim,self.embed_dim)
            # self.text_fc = nn.Linear(self.embed_dim,self.embed_dim)

            self.temp = nn.Parameter(torch.ones([]) * config['temp'])
            self.init_params.extend(['temp'])

            # self.alpha = nn.Parameter(torch.ones([]))
            # self.init_params.extend(['alpha'])
            #
            # self.beta = nn.Parameter(torch.ones([]))
            # self.init_params.extend(['beta'])
            #
            # self.gamma = nn.Parameter(torch.ones([]))
            # self.init_params.extend(['gamma'])
            # self.lambdax = nn.Parameter(torch.ones([])) / 30.0

        if use_matching_loss:
            self.itm_head = build_mlp(input_dim=self.text_width, output_dim=2)
            self.init_params.extend(['itm_head.' + n for n, _ in self.itm_head.named_parameters()])
            # self.temp = torch.ones([]) * config['temp']
            # self.init_params.extend(['temp'])

        if use_bbox_loss:
            self.bbox_head = build_mlp(input_dim=self.text_width, output_dim=4)
            self.init_params.extend(['bbox_head.' + n for n, _ in self.bbox_head.named_parameters()])

        if use_triplet_loss:
            self.embed_dim = config['embed_dim']
            self.vision_proj = nn.Linear(self.vision_width, self.embed_dim)
            self.text_proj = nn.Linear(self.text_width, self.embed_dim)
            self.init_params.extend(['vision_proj.' + n for n, _ in self.vision_proj.named_parameters()])
            self.init_params.extend(['text_proj.' + n for n, _ in self.text_proj.named_parameters()])


        if fusion_feature:
            self.mlm = Mlp(in_features=512, hidden_features=1024, out_features=256)
            self.vision_proj = nn.Linear(self.vision_width, self.embed_dim)
            self.text_proj = nn.Linear(self.text_width, self.embed_dim)
    def SA(self, feature, embeds):
        feature = torch.unsqueeze(feature, dim=1)
        return torch.squeeze(self.self_attention( feature, embeds, embeds))

    def CA(self, feature1, feature2):
        feature1 = torch.unsqueeze(feature1, dim=1)
        feature2 = torch.unsqueeze(feature2, dim=1)
        return torch.squeeze(self.cross_attention(feature1, feature2, feature2))

    def get_Text_mix_feature(self, text_embeds):
        return [F.normalize(self.text_proj(text_embeds[:, 0, :]), dim=-1),
                F.normalize(self.text_proj(torch.mean(text_embeds[:, 1:, :], dim=1)), dim=-1),
                F.normalize(self.text_proj(self.tanh(self.GRU_T(text_embeds))), dim=-1)]
    def get_Vision_mix_feature(self, vision_embeds):
        return [F.normalize(self.vision_proj(vision_embeds[:, 0, :]), dim=-1),
                F.normalize(self.vision_proj(torch.mean(vision_embeds[:, 1:, :], dim=1)), dim=-1),
                F.normalize(self.vision_proj(self.tanh(self.GRU_V(vision_embeds))), dim=-1)]
    def get_Text_fusion_feature(self, text_embeds):
        return F.normalize(self.text_proj(self.alpha*text_embeds[:, 0, :]
                                          +self.beta*torch.mean(text_embeds[:, 1:, :], dim=1)
                                          +self.gamma*self.tanh(self.GRU_T(text_embeds))), dim=-1)
    def get_Vision_fusion_feature(self, vision_embeds):
        return F.normalize(self.vision_proj(self.alpha*vision_embeds[:, 0, :]
                                          +self.beta*torch.mean(vision_embeds[:, 1:, :], dim=1)
                                          +self.gamma*self.tanh(self.GRU_V(vision_embeds))), dim=-1)

    def load_pretrained(self, ckpt_rpath, config, is_eval=False):
        state_dict = load_pretrained(ckpt_rpath, config, is_eval=is_eval, load_text=True)
        msg = self.load_state_dict(state_dict, strict=False)
        print('load checkpoint from %s' % ckpt_rpath)
        print("missing_keys: ", [p for p in msg.missing_keys if 'vision_encoder' not in p])
        print("unexpected_keys: ", msg.unexpected_keys)

    def get_vision_embeds(self, image, image_atts=None, idx_to_group_img=None):
        """
        vision_embeds: cls + patch embeds
        """
        if idx_to_group_img is None:
            image_embeds = self.vision_encoder(image)
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image.device)
            return image_embeds, image_atts

        else:
            if image_atts is None:
                image_embeds_fullatts = self.vision_encoder(image)
                image_embeds_fullatts = torch.gather(image_embeds_fullatts, dim=0,
                                                     index=idx_to_group_img.view(-1, 1, 1).expand(
                                                         -1, image_embeds_fullatts.shape[1],
                                                         image_embeds_fullatts.shape[2]))

                image_atts = torch.ones(image_embeds_fullatts.size()[:-1], dtype=torch.long).to(image.device)

                return image_embeds_fullatts, image_atts

            else:
                assert image_atts.size(0) == idx_to_group_img.size(0)  # bsz
                image_embeds, image_embeds_fullatts = \
                    self.vision_encoder(image, idx_to_group_img=idx_to_group_img, image_atts=image_atts)

                image_embeds_fullatts = torch.gather(image_embeds_fullatts, dim=0,
                                                     index=idx_to_group_img.view(-1, 1, 1).expand(
                                                         -1, image_embeds_fullatts.shape[1],
                                                         image_embeds_fullatts.shape[2]))

                return image_embeds, image_atts, image_embeds_fullatts

    def get_text_embeds(self, text_ids, text_atts):
        encoder = self.text_encoder
        return encoder(text_ids).last_hidden_state

    def get_cross_embeds(self, image_embeds, image_atts, text_ids=None, text_embeds=None, text_atts=None):
        assert text_atts is not None

        encoder = self.text_encoder.bert if hasattr(self.text_encoder, 'bert') else self.text_encoder

        # if text_embeds is not None:
        #     return encoder(encoder_embeds=text_embeds,
        #                    attention_mask=text_atts,
        #                    encoder_hidden_states=image_embeds,
        #                    encoder_attention_mask=image_atts,
        #                    return_dict=True
        #                    ).last_hidden_state
        if text_ids is not None:
            return encoder(text_ids,
                            attention_mask=text_atts,
                            encoder_hidden_states=image_embeds,
                            encoder_attention_mask=image_atts,
                            return_dict=True,
                            ).last_hidden_state
        # else:
        #     raise ValueError

    def get_features(self, image_embeds=None, text_embeds=None):
        if image_embeds is None:
            return F.normalize(self.text_proj(text_embeds[:, 0, :]), dim=-1)
        elif text_embeds is None:
            return F.normalize(self.vision_proj(image_embeds[:, 0, :]), dim=-1)
        else:
            # print("="*30)
            return F.normalize(self.vision_proj(image_embeds[:, 0, :]), dim=-1), F.normalize(self.text_proj(text_embeds[:, 0, :]), dim=-1)
            # return F.normalize(self.vision_proj(self.VisMixNN(image_embeds)), dim=-1), F.normalize(self.text_proj(self.TexMixNN(text_embeds)), dim=-1)
    def euler_distance(self,a,b,temp=1.0):
        sum2_a = torch.sum(a ** 2, dim=1).unsqueeze(0)
        sum2_b = torch.sum(a ** 2, dim=1).unsqueeze(0)
        return torch.sqrt(sum2_a + sum2_b.t() - 2 * a @ b.t())/temp
    def n_t_loss(self, score):
        n_score = pow(torch.abs(score), self.alpha) * torch.sign(score)
        t_n_score = torch.tanh(n_score)
        return t_n_score
    def get_contrastive_loss(self, image_feat, text_feat, idx=None):
        """
        Args:
            image_feat, text_feat: normalized

        Returns: contrastive loss

        """
        # assert image_feat.size(-1) == self.embed_dim
        # assert text_feat.size(-1) == self.embed_dim

        # image_feat_all = image_feat
        # text_feat_all = text_feat

        image_feat_all = allgather(image_feat, torch.distributed.get_rank(), torch.distributed.get_world_size())
        text_feat_all = allgather(text_feat, torch.distributed.get_rank(), torch.distributed.get_world_size())
        logits = image_feat_all @ text_feat_all.t()
        # logits = self.n_t_loss(logits)
        logits = logits / self.temp
        # logits = self.euler_distance(image_feat_all, text_feat_all,self.temp)

        bsz = image_feat_all.shape[0]

        if idx is None:
            labels = torch.arange(bsz, device=image_feat.device)
            loss_i2t = F.cross_entropy(logits, labels)
            loss_t2i = F.cross_entropy(logits.t(), labels)

        else:
            idx = idx.view(-1, 1)
            assert idx.size(0) == image_feat.size(0)
            idx_all = allgather(idx, torch.distributed.get_rank(), torch.distributed.get_world_size())
            pos_idx = torch.eq(idx_all, idx_all.t()).float()
            labels = pos_idx / pos_idx.sum(1, keepdim=True)
            # labels[labels==0]=1/(bsz**4)
            loss_i2t = -torch.sum(F.log_softmax(logits, dim=1) * labels, dim=1).mean()
            loss_t2i = -torch.sum(F.log_softmax(logits.t(), dim=1) * labels, dim=1).mean()

        return (loss_i2t + loss_t2i) / 2
    def get_triplet_loss(self,image_feat, text_feat):
        # assert image_feat.size(-1) == self.embed_dim
        # assert text_feat.size(-1) == self.embed_dim

        image_feat_all = allgather(image_feat, torch.distributed.get_rank(), torch.distributed.get_world_size())
        text_feat_all = allgather(text_feat, torch.distributed.get_rank(), torch.distributed.get_world_size())
        indx = [i for i in range(len(image_feat_all))]
        random.shuffle((indx))
        # nn.PairwiseDistance
        triplet_loss = nn.TripletMarginLoss(margin=0.5,p=1.0)
        # triplet_loss = nn.TripletMarginWithDistanceLoss(distance_function=lambda x,y:1-F.cosine_similarity(x,y),margin=0.5)
        return (triplet_loss(image_feat_all,text_feat_all,text_feat_all[indx]) + triplet_loss(text_feat_all,image_feat_all,image_feat_all[indx]))/2

    def swap_fusion(self, image_embeds, image_feat, text_embeds, text_feat, idx=None):
        image_embeds[:, 0, :],text_embeds[:, 0, :] = text_embeds[:, 0, :],image_embeds[:, 0, :]
        pass
    def get_itm(self, image_feat, image_embeds, text_feat, text_embeds, idx=None):
        bs = image_feat.size(0)
        with torch.no_grad():
            sim_i2t = image_feat @ text_feat.t() / self.temp
            sim_t2i = text_feat @ image_feat.t() / self.temp

            weights_i2t = F.softmax(sim_i2t, dim=1) + 1e-5
            weights_t2i = F.softmax(sim_t2i, dim=1) + 1e-5

            if idx is None:
                weights_i2t.fill_diagonal_(0)
                weights_t2i.fill_diagonal_(0)
            else:
                idx = idx.view(-1, 1)
                assert idx.size(0) == bs
                mask = torch.eq(idx, idx.t())
                weights_i2t.masked_fill_(mask, 0)
                weights_t2i.masked_fill_(mask, 0)

        image_fea_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_t2i[b], 1).item()
            image_fea_neg.append(image_feat[neg_idx])
        image_fea_neg = torch.stack(image_fea_neg, dim=0)

        txt_fea_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_t2i[b], 1).item()
            txt_fea_neg.append(text_feat[neg_idx])
        txt_fea_neg = torch.stack(txt_fea_neg, dim=0)

        fusion_pos = torch.einsum("ab,ac->abc", image_feat, text_feat)
        fusion_neg = torch.einsum("ab,ac->abc", image_fea_neg, txt_fea_neg)
        fusion_pos = torch.flatten(fusion_pos, start_dim=1, end_dim=-1)
        fusion_neg = torch.flatten(fusion_neg, start_dim=1, end_dim=-1)
        output = self.itm_head(torch.cat([fusion_pos, fusion_neg], dim=0))
        itm_labels = torch.cat([torch.ones(bs, dtype=torch.long),
                                torch.zeros(bs, dtype=torch.long)], dim=0).to(image_feat.device)

        return F.cross_entropy(output, itm_labels)

    def get_matching_loss(self, image_embeds, image_feat, text_embeds, text_feat, idx=None):
        """
        Matching Loss with hard negatives
        """
        bs = image_embeds.size(0)
        with torch.no_grad():
            sim_i2t = image_feat @ text_feat.t() / self.temp
            sim_t2i = text_feat @ image_feat.t() / self.temp

            weights_i2t = F.softmax(sim_i2t, dim=1) + 1e-5
            weights_t2i = F.softmax(sim_t2i, dim=1) + 1e-5

            if idx is None:
                weights_i2t.fill_diagonal_(0)
                weights_t2i.fill_diagonal_(0)
            else:
                idx = idx.view(-1, 1)
                assert idx.size(0) == bs
                mask = torch.eq(idx, idx.t())
                weights_i2t.masked_fill_(mask, 0)
                weights_t2i.masked_fill_(mask, 0)

        image_embeds_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_t2i[b], 1).item()
            image_embeds_neg.append(image_embeds[neg_idx])

        image_embeds_neg = torch.stack(image_embeds_neg, dim=0)

        text_embeds_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_i2t[b], 1).item()
            text_embeds_neg.append(text_embeds[neg_idx])

        text_embeds_neg = torch.stack(text_embeds_neg, dim=0)

        # text_embeds_all = torch.cat([text_embeds, text_embeds_neg], dim=0)
        # image_embeds_all = torch.cat([image_embeds_neg, image_embeds], dim=0)

        cross_pos = self.cross_attention_pos(text_embeds, image_embeds)[:, 0, :]
        # print(cross_pos.shape)
        # cross_pos = torch.stack(cross_pos, dim=0)
        cross_neg = self.cross_attention_neg(text_embeds_neg, image_embeds_neg)[:, 0, :]
        # print(cross_neg.shape)
        # cross_neg = torch.stack(cross_neg, dim=0)
        # return self.get_contrastive_loss(cross_pos.contiguous(), cross_neg.contiguous())
        output = self.itm_head(torch.cat([cross_pos, cross_neg], dim=0))
        itm_labels = torch.cat([torch.ones(bs, dtype=torch.long),
                                torch.zeros(bs, dtype=torch.long)], dim=0).to(image_embeds.device)

        return F.cross_entropy(output, itm_labels)

    def get_mlm_loss(self, text_ids_masked, text_atts, image_embeds, image_atts, masked_pos, masked_ids):
        return self.text_encoder(text_ids_masked,
                                 attention_mask=text_atts,
                                 encoder_hidden_states=image_embeds,
                                 encoder_attention_mask=image_atts,
                                 return_dict=True,
                                 labels=masked_ids,
                                 masked_pos=masked_pos).loss

    # def get_adversarial_Loss(self, D_image, D_text):
    #     # D_image = torch.sigmoid(self.vision_D(image_feat))
    #     # D_text = torch.sigmoid(self.text_D(text_feat))
    #     return -torch.mean(torch.log(D_image)+torch.log(1-D_text))


    def predict_bbox(self, image_embeds, text_embeds, text_atts):
        """
        Args:
            image_embeds: encoding full images

        Returns:
            output_coord: bsz, 4
        """
        assert image_embeds.size(0) == text_embeds.size(0)

        output_cls = self.get_cross_embeds(image_embeds, torch.ones(image_embeds.shape[:2]).to(image_embeds.device),
                                           text_embeds=text_embeds, text_atts=text_atts)[:, 0, :]
        output_coord = self.bbox_head(output_cls).sigmoid()

        return output_coord

    def get_bbox_loss(self, output_coord, target_bbox, is_image=None):
        """
        Bounding Box Loss: L1 & GIoU

        Args:
            image_embeds: encoding full images
        """
        loss_bbox = F.l1_loss(output_coord, target_bbox, reduction='none')  # bsz, 4

        boxes1 = box_ops.box_cxcywh_to_xyxy(output_coord)
        boxes2 = box_ops.box_cxcywh_to_xyxy(target_bbox)
        if (boxes1[:, 2:] < boxes1[:, :2]).any() or (boxes2[:, 2:] < boxes2[:, :2]).any():
            # early check of degenerated boxes
            print("### (boxes1[:, 2:] < boxes1[:, :2]).any() or (boxes2[:, 2:] < boxes2[:, :2]).any()")
            loss_giou = torch.zeros(output_coord.size(0), device=output_coord.device)
        else:
            loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(boxes1, boxes2))  # bsz

        if is_image is None:
            num_boxes = target_bbox.size(0)
        else:
            num_boxes = torch.sum(1 - is_image)
            loss_bbox = loss_bbox * (1 - is_image.view(-1, 1))
            loss_giou = loss_giou * (1 - is_image)

        return loss_bbox.sum() / num_boxes, loss_giou.sum() / num_boxes

    def guassian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        """计算Gram核矩阵
        source: sample_size_1 * feature_size 的数据
        target: sample_size_2 * feature_size 的数据
        kernel_mul: 这个概念不太清楚，感觉也是为了计算每个核的bandwith
        kernel_num: 表示的是多核的数量
        fix_sigma: 表示是否使用固定的标准差
            return: (sample_size_1 + sample_size_2) * (sample_size_1 + sample_size_2)的
                            矩阵，表达形式:
                            [   K_ss K_st
                                K_ts K_tt ]
        """
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)  # 合并在一起

        total0 = total.unsqueeze(0).expand(int(total.size(0)), \
                                           int(total.size(0)), \
                                           int(total.size(1)))
        total1 = total.unsqueeze(1).expand(int(total.size(0)), \
                                           int(total.size(0)), \
                                           int(total.size(1)))
        L2_distance = ((total0 - total1) ** 2).sum(2)  # 计算高斯核中的|x-y|

        # 计算多核中每个核的bandwidth
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]

        # 高斯核的公式，exp(-|x-y|/bandwith)
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for \
                      bandwidth_temp in bandwidth_list]

        return sum(kernel_val)  # 将多个核合并在一起

    def mmd(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        n = int(source.size()[0])
        m = int(target.size()[0])

        kernels = self.guassian_kernel(source, target,
                                  kernel_mul=kernel_mul, kernel_num=kernel_num, fix_sigma=fix_sigma)
        XX = kernels[:n, :n]
        YY = kernels[n:, n:]
        XY = kernels[:n, n:]
        YX = kernels[n:, :n]

        XX = torch.div(XX, n * n).sum(dim=1).view(1, -1)  # K_ss矩阵，Source<->Source
        XY = torch.div(XY, -n * m).sum(dim=1).view(1, -1)  # K_st矩阵，Source<->Target

        YX = torch.div(YX, -m * n).sum(dim=1).view(1, -1)  # K_ts矩阵,Target<->Source
        YY = torch.div(YY, m * m).sum(dim=1).view(1, -1)  # K_tt矩阵,Target<->Target

        loss = (XX + XY).sum() + (YX + YY).sum()
        return loss
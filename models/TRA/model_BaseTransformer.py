from ruamel import yaml
from transformers import BertModel,BertTokenizer, BertConfig
# from .swin_transformer import SwinTransformer
from .BaseTransformer import GALRBase
from .swin_transformer import SwinTransformer
# from ProjectA.models.GALR import GALRBase
# from ProjectA.models.swin_transformer import SwinTransformer

import torch.nn.functional as F
import torch.nn as nn
import torch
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
        _, hidden = self.GRU_layer(x)

        if self.GRU_layer.bidirectional:
            hidden = self.dropout(torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1))
        else:
            hidden = self.dropout(hidden[-1, :, :])
        # x = self.fc(x)
        return self.fc(hidden)


class TextNet(nn.Module):
    def __init__(self, max_length=512):
        super(TextNet, self).__init__()
        self.textExtractor = BertModel.from_pretrained('/data/amax/GALRv2/Bert/bert-base-cased')
        embedding_dim = self.textExtractor.config.hidden_size
        self.GRU = GRU(input_num=embedding_dim,
                       hidden_num=embedding_dim*2,
                       output_num=embedding_dim,
                       layer_num=2,
                       bidirectional=False,
                       dropout=0.1)

        self.GRU = GRU(input_num=embedding_dim,
                       hidden_num=embedding_dim*2,
                       output_num=embedding_dim,
                       layer_num=2,
                       bidirectional=False,
                       dropout=0.1)
        self.fc = nn.Linear(embedding_dim, max_length)
        self.relu = nn.ReLU()
        # self.out = nn.Linear(max_length, max_length)
        # self.relu = nn.ReLU()
        # self.dropout = nn.Dropout(0.1)
        # self.resfc = ResFC(max_length=768, dropout=0.1)
        # self.relu = nn.ReLU()
        # self.norm = nn.LayerNorm(max_length)

    def forward(self, text_input):
        output = self.textExtractor(text_input.input_ids,
                                    token_type_ids=text_input.token_type_ids,
                                    attention_mask=text_input.attention_mask)
        text_cond = dict(text_embed=output[0][:, 0, :])
        text_cond = {**text_cond, 'text_encodings': output[0]}
        with torch.no_grad():
            x = self.diffusion.p_sample_loop(text_cond['text_embed'].shape, text_cond = text_cond, cond_scale = 1.0, timesteps = 10)
            # text_embeds = text_cond['text_embed']
            #
            # text_embeds = rearrange(text_embeds, '(b r) d -> b r d', r=num_samples_per_batch)
            # image_embeds = rearrange(image_embeds, '(b r) d -> b r d', r=num_samples_per_batch)
            #
            # text_image_sims = einsum('b r d, b r d -> b r', l2norm(text_embeds), l2norm(image_embeds))
            # top_sim_indices = text_image_sims.topk(k=1).indices
            #
            # top_sim_indices = repeat(top_sim_indices, 'b 1 -> b 1 d', d=image_embed_dim)
            #
            # top_image_embeds = image_embeds.gather(1, top_sim_indices)
            # return rearrange(top_image_embeds, 'b 1 d -> b d')
        # x = output[0]

        # y = output[1]
        # x = self.GRU(output[0])
        x = self.fc(x)
        x = self.relu(x)
        # x = self.relu(x)
        # x = self.resfc(x)
        # x = self.layer1(x)
        # x = self.layer2(x)
        return F.normalize(x, dim=-1)


class VisionNet(nn.Module):
    def __init__(self, max_length):
        super(VisionNet, self).__init__()
        self.vision_encoder = SwinTransformer(img_size=224,
                                     patch_size=4,
                                     in_chans=3,
                                     embed_dim=128,
                                     depths=[2, 2, 18, 2],
                                     num_heads=[4, 8, 16, 32],
                                     window_size=7,
                                     mlp_ratio=4.,
                                     qkv_bias=True,
                                     drop_rate=0.0,
                                     drop_path_rate=0.1,
                                     ape=False,
                                     patch_norm=True,
                                     use_checkpoint=False)
        # self.resfc = ResFC(max_length=1024, dropout=0.1)
        # self.GRU = GRU(input_num=1024,
        #                hidden_num=1024 * 2,
        #                output_num=1024,
        #                layer_num=1,
        #                bidirectional=False,
        #                dropout=0.1)
        # self.layer1 = nn.Sequential(
        #     nn.Linear(1024, max_length),
        #     nn.BatchNorm1d(max_length),
        #     nn.ReLU())
        # self.layer2 = nn.Sequential(
        #     nn.Linear(max_length, max_length),
        #     nn.BatchNorm1d(max_length),
        #     nn.ReLU())
        self.fc = nn.Linear(1024, max_length)
        self.relu = nn.ReLU()
        state_dict = torch.load('/data/amax/GALRv2/Swin/swin_base_patch4_window7_224_22k.pth', map_location="cpu")['model']
        self.msg = self.vision_encoder.load_state_dict(state_dict, strict=False)
    def forward(self, x):
        x = torch.mean(self.vision_encoder(x),dim=1)
        x = self.fc(x)
        x = self.relu(x)
        return  F.normalize(x, dim=-1)

class BaseTransformer(nn.Module):
    def __init__(self, config):
        super(BaseTransformer, self).__init__()
        # vision feature
        self.vision_feature = VisionNet(max_length=512)

        # text feature
        self.text_feature = TextNet(max_length=512)

        # temperature coefficient
        self.temp = nn.Parameter(torch.tensor([0.07]))
    def forward(self, img, input_text):
        # vision features
        visual_feature = self.vision_feature(img)

        # text features
        text_feature = self.text_feature(input_text)

        # visual_feature = F.normalize(visual_feature, dim=-1)
        # text_feature = F.normalize(text_feature, dim=-1)

        sims = (visual_feature @ text_feature.t()) / self.temp
        return sims
class GALR(GALRBase):
    def __init__(self, config):
        super().__init__(config, load_vision_params=True, load_text_params=True,
                         use_contrastive_loss=True, use_matching_loss=False, use_mlm_loss=False, use_bbox_loss=False,
                         use_triplet_loss=False, fusion_feature=False)

        # self.num_attention_heads = self.text_encoder.config.num_attention_heads
        self.init_params = []

        # self.relu = nn.ReLU()
    def forward(self, image, text_ids, text_atts, idx=None):
        image_embeds, image_atts = self.get_vision_embeds(image)
        text_embeds = self.get_text_embeds(text_ids, text_atts)
        image_feat, text_feat = self.get_features(image_embeds=image_embeds, text_embeds=text_embeds)
        loss_itc = self.get_contrastive_loss(image_feat,text_feat, idx)
        return loss_itc
if __name__=='__main__':
    config = yaml.load(open('/data/amax/AIP/configs/Retrieval_RSICD.yaml', 'r'), Loader=yaml.Loader)
    model = GALR(config=config).cuda()
    image = torch.randn(2,3,224,224).cuda()
    texts = ['I have a good time, thank you.',
             'I have a good time, thank you.']
    BERT_PATH = '/data/amax/GALRv2/Bert/bert-base-cased'
    tokenizer = BertTokenizer.from_pretrained(BERT_PATH,  add_pooling_layer=False)
    text_input = tokenizer(texts, padding='max_length', max_length=config['max_tokens'], return_tensors="pt")
    text_input = text_input.to('cuda')
    L = model(image, text_input.input_ids, text_input.attention_mask)
    # L.backward()
    print("====START====")
    for name, param in model.named_parameters():
        if param.grad is None:
            print(name)
    print("====END====")
    pass
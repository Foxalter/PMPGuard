import torch
from models import XVLMBase, load_pretrained
import torch.nn as nn
import torch.nn.functional as F

class XVLM(XVLMBase):
    def __init__(self, config):
        super().__init__(config, load_vision_params=False, load_text_params=False,
                         use_contrastive_loss=True, use_matching_loss=True, use_mlm_loss=False, use_bbox_loss=False,
                         use_triplet_loss=False, fusion_feature=False)

        self.num_attention_heads = self.text_encoder.config.num_attention_heads
        self.init_params = []
        # self.register_parameter("beta", torch.nn.Parameter(torch.tensor(0.07)))




    def load_pretrained(self, ckpt_rpath, config, is_eval=False):
        state_dict = load_pretrained(ckpt_rpath, config, is_eval=is_eval, load_text=True)
        msg = self.load_state_dict(state_dict, strict=False)
        print('load checkpoint from %s' % ckpt_rpath)
        print("missing_keys: ", [p for p in msg.missing_keys if 'vision_encoder' not in p])
        print("unexpected_keys: ", msg.unexpected_keys)


    def forward(self, image,image_aug, text_ids, text_atts, mask_text_ids, mask_text_atts, idx=None):


        image_embeds, image_atts = self.get_vision_embeds(image)


        text_embeds = self.get_text_embeds(text_ids, text_atts)

        # print(image_embeds.shape)
        # print(text_embeds.shape)
        # print(image_embeds[:,0,:].shape)
        # print(text_embeds[:,0,:].shape)
        image_feat, text_feat = self.get_features(image_embeds, text_embeds)


        with torch.no_grad():
            image_aug_embeds, _ = self.get_vision_embeds(image_aug)
            image_aug_feat = self.get_features(image_embeds=image_aug_embeds)
            mask_text_embeds = self.get_text_embeds(mask_text_ids, mask_text_atts)
            mask_text_feat = self.get_features(text_embeds=mask_text_embeds)
        # print(image_feat.shape)
        # print(text_feat.shape)
        # exit(0)

        # fusion_feat = self.mlm(torch.cat((image_feat,text_feat),dim=-1))
        loss_itc = self.get_triplet_loss(image_feat, image_aug_feat)
        loss_tri = self.get_triplet_loss(image_feat, text_feat - mask_text_feat)

        # loss_itc = self.get_contrastive_loss(image_feat, image_aug_feat)
        # loss_tri = self.get_contrastive_loss(image_feat, text_feat)

        # loss_mlm = self.get_contrastive_loss(image_feat, fusion_feat+text_feat) + self.get_contrastive_loss(text_feat, fusion_feat+image_feat)

        # loss_itc_r2 = self.get_contrastive_loss(image_aug_feat, text_feat, idx=idx)


        # loss_itc = loss_itc_r1+loss_itc_r2-abs(loss_itc_r1-loss_itc_r2)
        # loss_itc = self.get_contrastive_loss(image_feat, text_feat, idx=idx)
        # print("this is image_feat")
        # print(image_feat.shape)
        # print(image_aug_feat.shape)
        # print(torch.cosine_similarity(image_feat,image_aug_feat,dim=1).shape)
        # loss_cl = abs(torch.mean(torch.cosine_similarity(image_feat,image_aug_feat,dim=1)))/self.tau
        # loss_adv = self.get_adversarial_Loss(torch.sigmoid(self.vision_D(image_feat)),torch.sigmoid(self.text_D(text_feat)))

        # loss_cl=0


        loss_itm = self.get_matching_loss(image_embeds, image_atts, image_feat, text_embeds, text_atts, text_feat, idx=idx)
        return loss_tri, loss_itm,loss_itc
        # return loss_itc, loss_itm, loss_cl
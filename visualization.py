import json
import os
import torch
import yaml
from PIL import ImageFont

from models.model_BaseTransformer import GALR
from dataset import create_dataset, create_sampler, create_loader
from models.tokenization_bert import BertTokenizer
import numpy as np
from PIL import Image
from PIL import ImageDraw
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
class visual:
    def __init__(self,config):
        self.config = config
        self.json = json.loads(open(config['test_file']).read())
    def show_result(self,img_idx,txt_idx):
        image = self.show_img(img_idx)
        txt = self.show_txt(txt_idx)

        bg = Image.new('RGB', (600, 255), color=(255, 255, 255))
        bg.paste(image, (0, 0))
        draw = ImageDraw.Draw(bg)
        draw.text((280, 0), txt,
                  fill='black',
                  font=ImageFont.truetype(
                      fm.findfont(fm.FontProperties(family='DejaVu Sans'))
                      , 18))
        # plt.figure(img_file)
        plt.imshow(bg)
        plt.show()

    def show_img(self, idx):
        idx = idx
        img_file = self.json[idx]['image']
        image_path = os.path.join(self.config['image_root'], img_file)
        image = Image.open(image_path).convert('RGB')

        return image

    def show_txt(self, idx):
        x = idx // 5
        y = idx % 5

        txt = self.json[x]['caption'][y]
        # print("="*20)
        # print(txt)
        # print("="*20)
        return txt


if __name__ == '__main__':

    path = 'configs/Retrieval_RSICD.yaml'
    config = yaml.load(open(path, 'r'), Loader = yaml.Loader)
    visual = visual(config=config)

    # visual.show_img(0)
    # visual.show_txt(0)
    # print("x"*20)
    # pass



    model = GALR(config=config)
    # model.load_pretrained('/data/amax/AIP/output/rsitmd_tiny_22k_baseline/checkpoint_best.pth', config, is_eval=True)
    model.load_pretrained('checkpoint_best.pth', config, is_eval=True)
    model.eval()
    train_dataset, val_dataset, test_dataset = create_dataset('re', config)
    train_dataset = None
    val_dataset = None
    # test_dataset = test_dataset.to('cuda:0')
    # test_loader = create_loader([test_dataset], [None], batch_size=[config['batch_size_test']],
    #                             num_workers=[4], is_trains=[False], collate_fns=[None])
    tokenizer = BertTokenizer.from_pretrained(config['text_encoder'])
    texts = test_dataset.text
    num_text = len(texts)
    text_bs = config['batch_size_test_text']  # 256
    text_feats = []
    text_embeds = []
    for i in range(0, num_text, text_bs):
        text = texts[i: min(num_text, i + text_bs)]
        text_input = tokenizer(text, padding='max_length', truncation=True, max_length=config['max_tokens'],
                               return_tensors="pt")
        text_output = model.get_text_embeds(text_input.input_ids, text_input.attention_mask)
        text_feat = model.get_features(text_embeds=text_output)
        # text_feat = model.get_Text_fusion_feature(text_embeds=text_output)
        text_feats.append(text_feat)
        text_embeds.append(text_output)

    text_feats = torch.cat(text_feats, dim=0)
    text_embeds = torch.cat(text_embeds, dim=0)

    image_feats = []
    image_embeds = []
    for image, img_id in test_dataset:
        # print("="*20)
        # print(img_id)
        image = torch.unsqueeze(image, dim=0)
        image_output, _ = model.get_vision_embeds(image)
        image_feat = model.get_features(image_embeds=image_output)
        # image_feat = model.get_Vision_fusion_feature(vision_embeds=image_embeds)
        image_feats.append(image_feat)
        image_embeds.append(image_output)

    image_feats = torch.cat(image_feats, dim=0)
    image_embeds = torch.cat(image_embeds, dim=0)

    score_matrix_i2t = image_feats @ text_feats.t()
    score_matrix_t2i = text_feats @ image_feats.t()
    scores_i2t = score_matrix_i2t.detach().numpy()
    scores_t2i = score_matrix_t2i.detach().numpy()
    img2txt = test_dataset.img2txt
    txt2img = test_dataset.txt2img

    ranks = np.zeros(scores_i2t.shape[0])
    result_img2txt = []
    for index, score in enumerate(scores_i2t):
        inds = np.argsort(score)[::-1]
        dict = {
            'image':index,
            'txt':inds[0:10].tolist()
        }
        result_img2txt.append(dict)
        # for i in range(0,5):
        #     print("===st===")
        #     visual.show_result(img_idx = i, txt_idx = inds[i])
        #     print('===ed===')
        # Score
        rank = 1e20

        for i in img2txt[index]:
            tmp = np.where(inds == i)[0][0]
            if tmp < rank:
                rank = tmp
        ranks[index] = rank
    with open('MM_rsicd_img2txt.json','w') as f:
        f.write(json.dumps(result_img2txt))
    # Compute metrics
    # np.save("coco",ranks)
    tr1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    tr5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    tr10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)
    np.save("tr_best", ranks)
    # Text->Images
    ranks = np.zeros(scores_t2i.shape[0])
    result_txt2img = []
    for index, score in enumerate(scores_t2i):
        inds = np.argsort(score)[::-1]
        dict = {
            'image': index,
            'txt': inds[0:10].tolist()
        }
        result_txt2img.append(dict)
        ranks[index] = np.where(inds == txt2img[index])[0][0]
    with open('MM_rsicd_txt2img.json','w') as f:
        f.write(json.dumps(result_txt2img))
    # Compute metrics
    ir1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    ir5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    ir10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)
    np.save("ir_best", ranks)
    tr_mean = (tr1 + tr5 + tr10) / 3
    ir_mean = (ir1 + ir5 + ir10) / 3
    r_mean = (tr_mean + ir_mean) / 2

    eval_result = {'txt_r1': tr1,
                   'txt_r5': tr5,
                   'txt_r10': tr10,
                   'txt_r_mean': tr_mean,
                   'img_r1': ir1,
                   'img_r5': ir5,
                   'img_r10': ir10,
                   'img_r_mean': ir_mean,
                   'r_mean': r_mean}
    print(eval_result)
    pass


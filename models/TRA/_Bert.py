from transformers import BertModel,BertTokenizer, BertConfig
import torch.nn as nn
import torch
import torch.nn.functional as F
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
                       layer_num=1,
                       bidirectional=False,
                       dropout=0.1)
        #
        # prior_network = DiffusionPriorNetwork(
        #     dim=768,
        #     depth=12,
        #     dim_head=64,
        #     heads=12,
        #     normformer=True,
        #     attn_dropout=5e-2,
        #     ff_dropout=5e-2,
        #     num_time_embeds=1,
        #     num_image_embeds=1,
        #     num_text_embeds=1,
        #     num_timesteps=1000,
        #     ff_mult=4
        # )
        # diffusion_prior = DiffusionPrior(
        #     net=prior_network,
        #     clip=OpenAIClipAdapter("ViT-L/14"),
        #     image_embed_dim=768,
        #     timesteps=1000,
        #     cond_drop_prob=0.1,
        #     loss_type="l2",
        #     condition_on_text_encodings=True,
        #
        # )
        # diffusion_prior.load_state_dict(torch.load('/data/amax/GALRv2/dalle2_pytorch/best.pth', map_location='cpu'),
        #                                 strict=False)
        # self.diffusion = diffusion_prior
        # self.layer1 = nn.Sequential(
        #     nn.Linear(embedding_dim, max_length),
        #     nn.BatchNorm1d(max_length),
        #     nn.ReLU())
        # self.layer2 = nn.Sequential(
        #     nn.Linear(max_length, max_length),
        #     nn.BatchNorm1d(max_length),
        #     nn.ReLU())
        self.fc = nn.Linear(embedding_dim, max_length)
        self.relu = nn.ReLU()
        # self.out = nn.Linear(max_length, max_length)
        # self.relu = nn.ReLU()
        # self.dropout = nn.Dropout(0.1)
        # self.resfc = ResFC(max_length=768, dropout=0.1)
        # self.relu = nn.ReLU()
        # self.norm = nn.LayerNorm(max_length)

    def forward(self, input_ids, attention_mask):
        output = self.textExtractor(input_ids,
                                    # token_type_ids=text_input.token_type_ids,
                                    attention_mask=attention_mask)
        x = self.GRU(output[0])

        x = self.fc(x)
        x = self.relu(x)
        return F.normalize(x, dim=-1)

class BaseModel(nn.Module):
    def __init__(self):
        super(BaseModel, self).__init__()

        self.textfeature = TextNet()
    def forward(self,x):
        return self.textfeature(x)
if __name__ == '__main__':
    # from transformers import BertModel, BertTokenizer
    texts = ['I have a good time, thank you.',
            'I have a good time, thank you.']
    tokens, segments, input_masks = [], [], []
    model = BaseModel()
    BERT_PATH = '/data/amax/GALRv2/Bert/bert-base-cased'
    tokenizer = BertTokenizer.from_pretrained(BERT_PATH)
    text_input = tokenizer(texts, padding='longest', max_length=30, return_tensors="pt")
    fea = model(text_input)
    # print(fea)
    print("===")
    # tokenized_text = tokenizer.tokenize(text)
    # indexed_tokens = tokenizer.convert_tokens_to_ids(tokenized_text)
    #
    # tokens_tensor = torch.tensor(tokens)


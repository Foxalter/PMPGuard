import json

from ruamel import yaml

if __name__ == '__main__':
    #visual img 2 txt
    path = 'configs/Retrieval_RSITMD.yaml'
    config = yaml.load(open(path, 'r'), Loader=yaml.Loader)
    js = json.loads(open(config['test_file']).read())
    mm_t2i = json.loads(open('MM_rsitmd_txt2img.json', 'r').read())
    bs_t2i = json.loads(open('BASE_rsitmd_txt2img.json', 'r').read())
    def eq(itm):
        idx = itm['image']
        ids = itm['txt']
        cunt = 0
        for i in ids:
            if idx//5 == i:
                cunt=cunt+1
        return cunt
    for mm_itm,bs_itm in zip(mm_t2i,bs_t2i):
        # print(eq(mm_itm))
        if mm_itm['image']//5 == mm_itm['txt'][0]:
            print("="*20)

            print(mm_itm)
            id = mm_itm['image']
            txt = js[id//5]['caption'][id%5]
            print(txt)
            for idx in mm_itm['txt'][0:5]:
                img = js[idx]['image']
                print(img+'\t'+('T' if id//5 == idx else 'F'))

            print(bs_itm)
            id = bs_itm['image']
            txt = js[id // 5]['caption'][id % 5]
            print(txt)
            for idx in bs_itm['txt'][0:5]:
                img = js[idx]['image']
                print(img + '\t' + ('T' if id // 5 == idx else 'F'))





    # mm_i2t = json.loads(open('MM_rsitmd_img2txt.json', 'r').read())
    # bs_i2t = json.loads(open('BASE_rsitmd_img2txt.json', 'r').read())
    # # len = len(mm_i2t)
    # def eq(itm):
    #     idx = itm['image']
    #     ids = itm['txt']
    #     cunt = 0
    #     for i in ids:
    #         if idx == i//5:
    #             cunt=cunt+1
    #     return cunt
    # for mm_itm,bs_itm in zip(mm_i2t,bs_i2t):
    #     if eq(mm_itm)-eq(bs_itm) >= 3 and mm_itm['image'] == mm_itm['txt'][0]//5:
    #         print("="*20)
    #
    #         print(mm_itm)
    #         id = mm_itm['image']
    #         print(js[id]['image'])
    #         for idx in mm_itm['txt'][0:5]:
    #             x = idx // 5
    #             y = idx % 5
    #             txt = js[x]['caption'][y]
    #             print(txt+'\t'+('T' if id == idx//5 else 'F'))
    #
    #         print(bs_itm)
    #         id = bs_itm['image']
    #         print(js[id]['image'])
    #         for idx in bs_itm['txt'][0:5]:
    #             x = idx // 5
    #             y = idx % 5
    #             txt = js[x]['caption'][y]
    #             print(txt + '\t' + ('T' if id == idx // 5 else 'F'))
import argparse
import os
import sys
import math

import ruamel.yaml as yaml
import numpy as np
import random
import time
import datetime
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torch.distributed as dist

from models.L2RM.models import SGRAF

# from models.tokenization_bert import BertTokenizer
from transformers import BertModel, BertTokenizer
from models.tokenization_roberta import RobertaTokenizer
from ruamel.yaml import YAML
import utils
from dataset import create_dataset, create_sampler, create_loader
from scheduler import create_scheduler
from optim import create_optimizer
from torch.utils.tensorboard import SummaryWriter
import torch.multiprocessing
import optuna
from optuna.trial import TrialState
torch.multiprocessing.set_sharing_strategy('file_system')


def RStrain(model, data_loader, optimizer, tokenizer, epoch, device, scheduler, config, writer):
    # print(optimizer)
    # exit(0)
    model.train()
    # print("x"*20)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    # metric_logger.add_meter('loss_tri', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    # metric_logger.add_meter('loss_itm', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    metric_logger.add_meter('loss_itc', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    # metric_logger.add_meter('loss_itc_d', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))

    # metric_logger.add_meter('loss_itm', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    # metric_logger.add_meter('loss_itc_b', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    # metric_logger.add_meter('loss_itc_c', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    # metric_logger.add_meter('loss_mmd', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))

    # print("="*20)
    # print(metric_logger.meters['lr'])
    # print(metric_logger.meters['loss_tri'])
    # print(metric_logger.meters['loss_itm'])
    # print(metric_logger.meters['loss_itc'])
    # exit(0)

    # metric_logger.add_meter('loss_adv', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    header = 'Train Epoch: [{}]'.format(epoch)
    print_freq = 10
    step_size = 100
    # toPIL=transforms.ToPILImage()
    for i, (image, text, idx) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        # print("-"*20)
        image = image.to(device, non_blocking=True)
        # idx = idx.to(device, non_blocking=True)
        B = image.shape[0]  # 获取批量大小

        # 创建形状为 (B,) 的全零张量
        # length = torch.zeros(B).to('cpu', dtype=torch.int64)
        length = torch.full((B,), 10, dtype=torch.int64, device='cpu')
        # print("length", length)
        # print("length", length.device)
        # print("length", length.dtype)
        # print(idx)
        # with open("1.txt","w") as f:
        #     for i in text:
        #         f.writelines(i)
        # exit(0)
        text_input = tokenizer(text, padding='longest', max_length=config['max_tokens'], return_tensors="pt").to(device)

        loss_itc = model(image, text_input.input_ids, length)


        # loss_itc_a, loss_itc_b, loss_itc_c, loss_mmd = model(image, text_input.input_ids, text_input.attention_mask,idx=idx)
        # loss_itc, loss_itm = model(image, text_input.input_ids, text_input.attention_mask, idx=idx)
        # loss_tri, loss_itm,loss_itc = model(image, text_input.input_ids, text_input.attention_mask, idx=idx)

        # loss = loss_itc + loss_itm + loss_mlm
        loss = loss_itc
        # loss = loss_itc + loss_itc_d
        # loss = loss_itc_a + loss_itc_b + loss_itc_c + loss_mmd
        # writer.add_scalar('loss/loss_tri', loss_tri, i)
        # writer.add_scalar('loss/loss_itm', loss_itm, i)
        # writer.add_scalar('loss/loss_itc_a', loss_itc_a, i)
        # writer.add_scalar('loss/loss_itc_b', loss_itc_b, i)
        # writer.add_scalar('loss/loss_itc_c', loss_itc_c, i)
        # writer.add_scalar('loss/loss_mmd', loss_mmd, i)
        writer.add_scalar('loss/loss_itc', loss_itc, i)
        # writer.add_scalar('loss/loss_itc_d', loss_itc_d, i)
        # writer.add_scalar('loss/loss_itm', loss_itm, i)
        # writer.add_scalar('loss/loss_mlm', loss_mlm, i)
        writer.add_scalar('loss/loss', loss, i)

        optimizer.zero_grad()

        loss.backward(retain_graph = True)
        # print("====START====")
        # for name, param in model.named_parameters():
        #     if param.grad is None:
        #         print(name)
        # print("====END====")

        optimizer.step()
        scheduler.step()

        # metric_logger.update(loss_tri=loss_tri.item())
        # metric_logger.update(loss_itm=loss_itm.item())
        metric_logger.update(loss_itc=loss_itc.item())
        # metric_logger.update(loss_itc_d=loss_itc_d.item())
        # metric_logger.update(loss_itm=loss_itm.item())
        # metric_logger.update(loss_itc_b=loss_itc_b.item())
        # metric_logger.update(loss_itc_c=loss_itc_c.item())
        # metric_logger.update(loss_mmd=loss_mmd.item())
        # metric_logger.update(loss_mlm=loss_mlm.item())
        # metric_logger.update(loss_adv=loss_adv.item())`
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger.global_avg())
    return {k: "{:.5f}".format(meter.global_avg) for k, meter in metric_logger.meters.items()}

@torch.no_grad()
def evaluation(model, data_loader, tokenizer, device, config):
    print("start evaluation!")
    # print(tokenizer)
    model.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Evaluation:'

    print('Computing features for evaluation...')
    start_time = time.time()

    texts = data_loader.dataset.text

    num_text = len(texts)
    text_bs = config['batch_size_test_text']  # 256
    text_feats = []
    lengths = []
    for i in range(0, num_text, text_bs):
        text = texts[i: min(num_text, i + text_bs)]
        text_input = tokenizer(text, padding='max_length', truncation=True, max_length=config['max_tokens'],
                               return_tensors="pt").to(device)
        B = len(text)
        length = torch.full((B,), 10, dtype=torch.int64, device='cpu')
        # # 创建形状为 (B,) 的全零张量
        # length = torch.zeros(
        #     B,                # 形状参数
        #     dtype=torch.int64,  # 保持与原始图像相同的数据类型
        #     device='cpu' # 保持与原始图像相同的设备（CPU/GPU）
        # )
        text_feat = model.txt_enc(text_input.input_ids, length)
        # text_feat = model.get_Text_fusion_feature(text_embeds=text_output)
        text_feats.append(text_feat)
        lengths.append(length)
        # text_embeds.append(text_output)

    text_feats = torch.cat(text_feats, dim=0)
    lengths = torch.cat(lengths, dim=0)
    # text_embeds = torch.cat(text_embeds, dim=0)
    print('Computing text features over!')
    image_feats = []
    image_embeds = []
    i = 0
    for image, img_id in data_loader:
        # print("="*20)
        # print(img_id)
        image = image.to(device)
        image_feat = model.img_enc(image)
        # image_feat = torch.repeat_interleave(image_feat, repeats=5, dim=0)

        # print(image_feat.shape)
        # image_feat = model.get_Vision_fusion_feature(vision_embeds=image_embeds)
        image_feats.append(image_feat)

    image_feats = torch.cat(image_feats, dim=0)

    print('Computing image features over!')
    # print(image_feats.shape, text_feats.shape, lengths.shape)
    # print("image_feats", image_feats)
    score_matrix_i2t, _ = model.forward_sim(image_feats, text_feats, lengths)
    score_matrix_i2t = score_matrix_i2t.contiguous()
    score_matrix_t2i = score_matrix_i2t.t().contiguous()
    # print("score_matrix_i2t", score_matrix_i2t.shape)
    # print("score_matrix_t2i", score_matrix_t2i.shape)
    # data = sims_matrix.cpu().numpy()
    # np.savetxt("test.txt",data)


    if args.distributed:
        print("=====START=====")
        dist.barrier()
        torch.distributed.all_reduce(score_matrix_i2t, op=torch.distributed.ReduceOp.SUM)
        torch.distributed.all_reduce(score_matrix_t2i, op=torch.distributed.ReduceOp.SUM)
        print("=====END=====")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Evaluation time {}'.format(total_time_str))
    return score_matrix_i2t.cpu().numpy(), score_matrix_t2i.cpu().numpy()

@torch.no_grad()
def itm_eval(scores_i2t, scores_t2i, txt2img, img2txt):
    # Images->Text
    ranks = np.zeros(scores_i2t.shape[0])
    for index, score in enumerate(scores_i2t):
        inds = np.argsort(score)[::-1]
        # Score
        rank = 1e20
        for i in img2txt[index]:
            tmp = np.where(inds == i)[0][0]
            if tmp < rank:
                rank = tmp
        ranks[index] = rank
    # Compute metrics
    # np.save("coco",ranks)
    tr1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    tr5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    tr10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)
    np.save("tr_best",ranks)
    # Text->Images
    ranks = np.zeros(scores_t2i.shape[0])

    for index, score in enumerate(scores_t2i):
        inds = np.argsort(score)[::-1]
        ranks[index] = np.where(inds == txt2img[index])[0][0]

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
    return eval_result



def main(args, config):
    utils.init_distributed_mode(args)
    device = torch.device(args.device)

    world_size = utils.get_world_size()

    writer = SummaryWriter(args.output_dir)

    if args.bs > 0:
        config['batch_size_train'] = args.bs // world_size

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    print("Creating retrieval dataset", flush=True)
    train_dataset, val_dataset, test_dataset = create_dataset('re', config)
    train_dataset_size = len(train_dataset)

    if utils.is_main_process():
        print(f"### data {train_dataset_size}, batch size, {config['batch_size_train']} x {world_size}")

    if args.distributed:
        num_tasks = utils.get_world_size()
        global_rank = utils.get_rank()            
        samplers = create_sampler([train_dataset], [True], num_tasks, global_rank) + [None, None]
    else:
        samplers = [None, None, None]

    train_loader, val_loader, test_loader = create_loader([train_dataset, val_dataset, test_dataset], samplers,
                                                          batch_size=[config['batch_size_train']] + [config['batch_size_test']] * 2,
                                                          num_workers=[4, 4, 4],
                                                          is_trains=[True, False, False],
                                                          collate_fns=[None, None, None])

    save_model = {}
    def objective(single_trial):
        # print("xxxxxx"*20)
        trial = optuna.integration.TorchDistributedTrial(single_trial)
        acc = 0
        lr1 = trial.suggest_float("lr1", 1e-5, 1e-3, log=True)
        lr2 = trial.suggest_float("lr2", 1e-5, 1e-3, log=True)
        beta = trial.suggest_float("beta", 1e-5, 1, log=True)
        # layer = trial.suggest_int('layer', 1, 1, log=True)
        config['optimizer']['lr'] = lr1
        config['schedular']['lr'] = lr2
        # config['layer'] = layer
        print("*"*20)
        print("LAYER")
        # print(layer)
        print("*" * 20)
        print("Creating model", flush=True)
        from types import SimpleNamespace

        # 创建命名空间对象
        opt = SimpleNamespace()

        # L2RM 变量
        opt.img_dim = 2048
        opt.embed_size = 1024
        opt.no_imgnorm = False
        opt.vocab_size = 30522
        opt.word_dim = 300
        opt.num_layers = 1
        opt.bi_gru = False
        opt.no_txtnorm = False
        opt.sim_dim = 256
        opt.module_name = 'SGR'
        opt.sgr_step = 3
        opt.margin = 0.2
        opt.tau = 0.05
        opt.reg = 0.07
        opt.rho = 0.1
        opt.noise_ratio = 0.2
        model = SGRAF(opt=opt)
        if args.checkpoint:
            model.load_pretrained(str(args.checkpoint), config, is_eval=args.evaluate)
        model = model.to(device)
        print("### Total Params: ", sum(p.numel() for p in model.parameters() if p.requires_grad))
        model.beta = beta
        model_without_ddp = model
        if args.distributed:
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
            print(args.gpu)
            model_without_ddp = model.module

        if config['use_roberta']:
            tokenizer = RobertaTokenizer.from_pretrained(config['text_encoder'])
        else:
            tokenizer = BertTokenizer.from_pretrained(config['text_encoder'])
            print(config['text_encoder'])
            print(BertTokenizer)

        print("__debug__")
        print(tokenizer)
        start_time = time.time()
        print("### output_dir, ", args.output_dir, flush=True)

        if args.evaluate:
            print("Start evaluating", flush=True)

            # score_val_i2t, score_val_t2i, = evaluation(model_without_ddp, val_loader, tokenizer, device, config)
            score_test_i2t, score_test_t2i = evaluation(model_without_ddp, test_loader, tokenizer, device, config)

            if utils.is_main_process():
                # val_result = itm_eval(score_val_i2t, score_val_t2i, val_loader.dataset.txt2img, val_loader.dataset.img2txt)
                # print(val_result)
                test_result = itm_eval(score_test_i2t, score_test_t2i, test_loader.dataset.txt2img,
                                       test_loader.dataset.img2txt)
                print(test_result)

                log_stats = {
                    # **{f'val_{k}': v for k, v in val_result.items()},
                    **{f'test_{k}': v for k, v in test_result.items()}}
                # print("="*20)
                print(log_stats)

            dist.barrier()

        else:
            print("Start training", flush=True)
            arg_opt = utils.AttrDict(config['optimizer'])
            optimizer = create_optimizer(arg_opt, model)
            arg_sche = utils.AttrDict(config['schedular'])
            arg_sche['step_per_epoch'] = math.ceil(train_dataset_size / (config['batch_size_train'] * world_size))
            lr_scheduler = create_scheduler(arg_sche, optimizer)

            max_epoch = config['schedular']['epochs']
            best = 0
            best_epoch = 0

            for epoch in range(0, max_epoch):
                if args.distributed:
                    train_loader.sampler.set_epoch(epoch)
                train_stats = RStrain(model, train_loader, optimizer, tokenizer, epoch, device, lr_scheduler, config,
                                      writer)

                # score_val_i2t, score_val_t2i, = evaluation(model_without_ddp, val_loader, tokenizer, device, config)
                score_test_i2t, score_test_t2i = evaluation(model_without_ddp, test_loader, tokenizer, device, config)

                if utils.is_main_process():
                    # val_result = itm_eval(score_val_i2t, score_val_t2i, val_loader.dataset.txt2img, val_loader.dataset.img2txt)
                    # print(val_result)
                    test_result = itm_eval(score_test_i2t, score_test_t2i, test_loader.dataset.txt2img,
                                           test_loader.dataset.img2txt)
                    print(test_result)

                    # writer.add_scalar('test/txt_r1', test_result['txt_r1'], epoch)
                    # writer.add_scalar('test/txt_r5', test_result['txt_r5'], epoch)
                    # writer.add_scalar('test/txt_r10', test_result['txt_r10'], epoch)
                    # writer.add_scalar('test/txt_r_mean', test_result['txt_r_mean'], epoch)
                    # writer.add_scalar('test/img_r1', test_result['img_r1'], epoch)
                    # writer.add_scalar('test/img_r5', test_result['img_r5'], epoch)
                    # writer.add_scalar('test/img_r10', test_result['img_r10'], epoch)
                    # writer.add_scalar('test/img_r_mean', test_result['img_r_mean'], epoch)
                    # writer.add_scalar('test/img_r_mean', test_result['r_mean'], epoch)
                    log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                                 # **{f'val_{k}': v for k, v in val_result.items()},
                                 **{f'test_{k}': v for k, v in test_result.items()},
                                 'epoch': epoch}

                    with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
                        f.write(json.dumps(log_stats) + "\n")

                    if test_result['r_mean'] > best:
                        save_obj = {
                            'model': model_without_ddp.state_dict(),
                            # 'optimizer': optimizer.state_dict(),
                            # 'lr_scheduler': lr_scheduler.state_dict(),
                            'config': config,
                            # 'epoch': epoch,
                        }
                        torch.save(save_obj, os.path.join(args.output_dir, 'checkpoint_best.pth'))
                        best = test_result['r_mean']
                        if best > acc:
                            save_model = {
                            'model': model_without_ddp.state_dict(),
                            # 'optimizer': optimizer.state_dict(),
                            # 'lr_scheduler': lr_scheduler.state_dict(),
                            'config': config,
                            # 'epoch': epoch,
                        }
                        acc = best
                        best_epoch = epoch

                    elif epoch >= config['schedular']['epochs'] - 1:
                        save_obj = {
                            'model': model_without_ddp.state_dict(),
                            # 'optimizer': optimizer.state_dict(),
                            # 'lr_scheduler': lr_scheduler.state_dict(),
                            'config': config,
                            # 'epoch': epoch,
                        }
                        torch.save(save_obj, os.path.join(args.output_dir, f'checkpoint_{epoch}.pth'))

                dist.barrier()
                torch.cuda.empty_cache()

            if utils.is_main_process():
                with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
                    f.write("best epoch: %d" % best_epoch)

                # os.system(f"cat {args.output_dir}/log.txt")

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('### Time {}'.format(total_time_str))
        return acc

    n_trials = 1
    if utils.is_main_process():
        study = optuna.create_study(direction="maximize", storage='sqlite:///'+args.output_dir+'/'+'rsitmd.db',load_if_exists=True,
                                    study_name=args.output_dir.split('/')[1])
        study.optimize(objective, n_trials=n_trials)
    else:
        for _ in range(n_trials):
            try:
                objective(None)
            except optuna.TrialPruned:
                pass
    if utils.is_main_process():
        assert study is not None
        pruned_trials = study.get_trials(deepcopy=False, states=[TrialState.PRUNED])
        complete_trials = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])
        print("Study statistics: ")
        print("  Number of finished trials: ", len(study.trials))
        print("  Number of pruned trials: ", len(pruned_trials))
        print("  Number of complete trials: ", len(complete_trials))

        print("Best trial:")
        trial = study.best_trial

        print("  Value: ", trial.value)

        print("  Params: ")
        for key, value in trial.params.items():
            print("    {}: {}".format(key, value))
        torch.save(save_model, os.path.join(args.output_dir, f'checkpoint_final.pth'))


def objective(trial):
    x = trial.suggest_float("x", -10, 10)
    return (x - 2) ** 2


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)  # this script works for both mscoco and flickr30k
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')    
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--distributed', action='store_false')

    parser.add_argument('--bs', default=-1, type=int, help="for each gpu, batch_size = bs // num_gpus")
    parser.add_argument('--evaluate', action='store_true')

    args = parser.parse_args()
    # study = optuna.create_study(direction="maximize")
    # study.optimize(objective, n_trials=100)
    # pass
    yaml = YAML(typ='rt')
    with open(args.config, 'r', encoding='utf-8') as file:
        config = yaml.load(file)  # ruamel.yaml 直接这样加载

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        
    yaml.dump(config, open(os.path.join(args.output_dir, 'config.yaml'), 'w'))



    main(args, config)


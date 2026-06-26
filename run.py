# Multi-Grained Vision Language Pre-Training: Aligning Texts with Visual Concepts (https://arxiv.org/abs/2111.08276)
# Github: https://github.com/zengyan-97/X-VLM
# Copyright (c) 2022, ByteDance Inc.
# All rights reserved.
# import torch.multiprocessing
# torch.multiprocessing.set_sharing_strategy('file_system')
import os
import sys
import time
import random
import argparse

from utils.hdfs_io import HADOOP_BIN, hexists, hmkdir, hcopy

############ Set it correctly for distributed training across nodes
NNODES = 1  # e.g. 1/2/3/4
NPROC_PER_NODE = 4  # e.g. 8 gpus

MASTER_ADDR = 'SET_IT'
MASTER_PORT = 12350
NODE_RANK = 0  # e.g. 0/1/2
############
os.environ['MKL_THREADING_LAYER']='GNU'
os.environ['CUDA_VISIBLE_DEVICES']='1'
print("NNODES, ", NNODES)
print("NPROC_PER_NODE, ", NPROC_PER_NODE)
print("MASTER_ADDR, ", MASTER_ADDR)
print("MASTER_PORT, ", MASTER_PORT)
print("NODE_RANK, ", NODE_RANK)


def get_nnodes(args):  # when using only part of nodes
    if args.dist == 'all':
        return NNODES
    else:
        return 1


def get_dist_launch(args):  # some examples
    if args.dist == 'all':  # use all nodes
        return "python3 -m torch.distributed.launch --nproc_per_node={:} " \
               "--nnodes={:} --node_rank={:} --master_addr={:} --master_port={:}".format(
            NPROC_PER_NODE, NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT)

    elif args.dist == '1':
        return "python3 -m torch.distributed.launch --nproc_per_node={:} " \
               "--nnodes=1 ".format(NPROC_PER_NODE)

    elif args.dist == 'f4':
        return "CUDA_VISIBLE_DEVICES=0,1,2,3 WORLD_SIZE=4 python3 -m torch.distributed.launch --master_port={:} --nproc_per_node=4 " \
               "--nnodes=1 ".format(MASTER_PORT)
    elif args.dist == 'f2':
        return "CUDA_VISIBLE_DEVICES=0,1 WORLD_SIZE=2 python3 -m torch.distributed.launch --nproc_per_node=2 " \
               "--nnodes=1 "
    elif args.dist == 'l2':
        return "CUDA_VISIBLE_DEVICES=6,7 WORLD_SIZE=2 python3 -m torch.distributed.launch --nproc_per_node=2 " \
               "--nnodes=1 "
    elif args.dist == 'f3':
        return "CUDA_VISIBLE_DEVICES=0,1,2 WORLD_SIZE=3 python3 -m torch.distributed.launch --nproc_per_node=3 " \
               "--nnodes=1 "
    elif args.dist == 'f23':
        return "CUDA_VISIBLE_DEVICES=2,3 WORLD_SIZE=2 python3 -m torch.distributed.launch --nproc_per_node=2 " \
               "--nnodes=1 "
    elif args.dist == 'c013':
        return "CUDA_VISIBLE_DEVICES=0,1,3 WORLD_SIZE=3 python3 -m torch.distributed.launch --nproc_per_node=3 " \
               "--nnodes=1 "
    elif args.dist == 'c123':
        return "CUDA_VISIBLE_DEVICES=1,2,3 WORLD_SIZE=3 python3 -m torch.distributed.launch --nproc_per_node=3 " \
               "--nnodes=1 "
    elif args.dist == 'c13':
        return "CUDA_VISIBLE_DEVICES=1,3 WORLD_SIZE=2 python3 -m torch.distributed.launch --nproc_per_node=2 " \
               "--nnodes=1 "
    elif args.dist.startswith('gpu'):  # use one gpu, --dist "gpu0"
        num = int(args.dist[3:])
        assert 0 <= num <= 8
        return "CUDA_VISIBLE_DEVICES={:} WORLD_SIZE=1 python3 -m torch.distributed.launch --nproc_per_node=1 --master_port={:} " \
               "--nnodes=1 ".format(num, MASTER_PORT)

    else:
        raise ValueError


def get_from_hdfs(file_hdfs):
    """
    compatible to HDFS path or local path
    """
    if file_hdfs.startswith('hdfs'):
        file_local = os.path.split(file_hdfs)[-1]

        if os.path.exists(file_local):
            print(f"rm existing {file_local}")
            os.system(f"rm {file_local}")

        hcopy(file_hdfs, file_local)

    else:
        file_local = file_hdfs
        assert os.path.exists(file_local)

    return file_local

def run_itr_rsicd():
    dist_launch = get_dist_launch(args)

    # assert os.path.exists("/data/oypx/XVLM/images/coco")

    print("### Training Retrieval RSICD", flush=True)
    os.system(f"{dist_launch} "
              "--use_env Retrieval.py --config configs/Retrieval_RSICD.yaml "
              f"--output_dir {args.output_dir} --bs {args.bs} {'--checkpoint ' + str(args.checkpoint) if args.checkpoint else ''} {'--evaluate' if args.evaluate else ''}")

def run_itr_rsicd_L2RM():
    dist_launch = get_dist_launch(args)

    # assert os.path.exists("/data/oypx/XVLM/images/coco")

    print("### Training Retrieval RSICD", flush=True)
    if args.MS == 0:
        os.system(f"{dist_launch} "
                f"--use_env Retrieval_L2RM.py --config configs/Retrieval_RSICD.yaml "
                f"--output_dir {args.output_dir} --bs {args.bs} {'--checkpoint ' + str(args.checkpoint) if args.checkpoint else ''} {'--evaluate' if args.evaluate else ''}")
    else:
        os.system(f"{dist_launch} " 
                f"--use_env Retrieval_L2RM.py --config configs/Retrieval_RSICD_{args.MS}.yaml "
                f"--output_dir {args.output_dir} --bs {args.bs} {'--checkpoint ' + str(args.checkpoint) if args.checkpoint else ''} {'--evaluate' if args.evaluate else ''}")


def run_itr_rsitmd():
    dist_launch = get_dist_launch(args)

    # assert os.path.exists("/data/oypx/XVLM/images/coco")

    print("### Training Retrieval RSITMD", flush=True)
    if args.MS == 0:
        os.system(f"{dist_launch} "
                f"--use_env Retrieval.py --config configs/Retrieval_RSITMD.yaml "
                f"--output_dir {args.output_dir} --bs {args.bs} {'--checkpoint ' + str(args.checkpoint) if args.checkpoint else ''} {'--evaluate' if args.evaluate else ''}")
    else:
        os.system(f"{dist_launch} " 
                f"--use_env Retrieval.py --config configs/Retrieval_RSITMD_{args.MS}.yaml "
                f"--output_dir {args.output_dir} --bs {args.bs} {'--checkpoint ' + str(args.checkpoint) if args.checkpoint else ''} {'--evaluate' if args.evaluate else ''}")

def run_itr_rsitmd_L2RM():
    dist_launch = get_dist_launch(args)

    # assert os.path.exists("/data/oypx/XVLM/images/coco")

    print("### Training Retrieval RSITMD", flush=True)
    if args.MS == 0:
        os.system(f"{dist_launch} "
                f"--use_env Retrieval_L2RM.py --config configs/Retrieval_RSITMD.yaml "
                f"--output_dir {args.output_dir} --bs {args.bs} {'--checkpoint ' + str(args.checkpoint) if args.checkpoint else ''} {'--evaluate' if args.evaluate else ''}")
    else:
        os.system(f"{dist_launch} " 
                f"--use_env Retrieval_L2RM.py --config configs/Retrieval_RSITMD_{args.MS}.yaml "
                f"--output_dir {args.output_dir} --bs {args.bs} {'--checkpoint ' + str(args.checkpoint) if args.checkpoint else ''} {'--evaluate' if args.evaluate else ''}")

def run_itr_nwpu():
    dist_launch = get_dist_launch(args)

    # assert os.path.exists("/data/oypx/XVLM/images/coco")

    print("### Training Retrieval NWPU", flush=True)
    os.system(f"{dist_launch} "
              "--use_env Retrieval.py --config configs/Retrieval_NWPU.yaml "
              f"--output_dir {args.output_dir} --bs {args.bs} {'--checkpoint ' + str(args.checkpoint) if args.checkpoint else ''} {'--evaluate' if args.evaluate else ''}")

def run_itr_UCM():
    dist_launch = get_dist_launch(args)

    # assert os.path.exists("/data/oypx/XVLM/images/coco")

    print("### Training Retrieval UCM", flush=True)
    os.system(f"{dist_launch} "
              "--use_env Retrieval.py --config configs/Retrieval_UCM.yaml "
              f"--output_dir {args.output_dir} --bs {args.bs} {'--checkpoint ' + str(args.checkpoint) if args.checkpoint else ''} {'--evaluate' if args.evaluate else ''}")


def run_itr_Sydney():
    dist_launch = get_dist_launch(args)

    # assert os.path.exists("/data/oypx/XVLM/images/coco")

    print("### Training Retrieval Sydney", flush=True)
    os.system(f"{dist_launch} "
              "--use_env Retrieval.py --config configs/Retrieval_Sydney.yaml "
              f"--output_dir {args.output_dir} --bs {args.bs} {'--checkpoint ' + str(args.checkpoint) if args.checkpoint else ''} {'--evaluate' if args.evaluate else ''}")



def run(args):
    # if args.task not in ['pretrain_4m_base']:
        # assert hexists(args.checkpoint) or hexists(args.load_ckpt_from)

    if args.task == 'itr_rsicd':
        run_itr_rsicd()
    elif args.task == 'itr_rsitmd':
        run_itr_rsitmd()
    elif args.task == 'itr_rsicd_L2RM':
        run_itr_rsicd_L2RM()
    elif args.task == 'itr_rsitmd_L2RM':
        run_itr_rsitmd_L2RM()
    elif args.task == 'itr_nwpu':
        run_itr_nwpu()
    elif args.task == 'itr_UCM':
        run_itr_UCM()
    elif args.task == 'itr_Sydney':
        run_itr_Sydney()
    else:
        raise NotImplementedError(f"task == {args.task}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, required=True)
    parser.add_argument('--dist', type=str, required=True, help="see func get_dist_launch for details")

    parser.add_argument('--config', default='', type=str, help="if not given, use default")
    parser.add_argument('--bs', default=-1, type=int, help="for each gpu, batch_size = bs // num_gpus; "
                                                           "this option only works for fine-tuning scripts.")
    parser.add_argument('--MS', default='0', type=int, help="if not given, use default")
    parser.add_argument('--port', default='12345', type=int, help="if not given, use default")
    parser.add_argument('--checkpoint', default='', type=str, help="for fine-tuning")
    parser.add_argument('--load_ckpt_from', default='', type=str, help="load domain pre-trained params")

    # write path: local or HDFS
    parser.add_argument('--output_dir', type=str, required=True, help='for fine-tuning, local path; '
                                                                      'for pre-training, local and HDFS are both allowed.')
    parser.add_argument('--output_hdfs', type=str, default='', help="HDFS path required by VQA and Refcoco, "
                                                                    "to collect eval results among nodes")

    parser.add_argument('--evaluate', action='store_true', help="evaluation on downstream tasks")

    args = parser.parse_args()
    MASTER_PORT = args.port
    if MASTER_ADDR == 'SET_IT':
        print("### warning: the settings for distributed training is not filled (ignore this if you only use one node)")

    if '/SET/PATH/TO/hadoop/bin/hdfs' in HADOOP_BIN:
        print("### warning: you have not set the path to hadoop_bin (ignore this if you don't use HDFS)")

    assert hexists(os.path.dirname(args.output_dir))
    hmkdir(args.output_dir)

    if len(args.output_hdfs):
        assert hexists(os.path.dirname(args.output_hdfs))

    if len(args.config):
        assert hexists(args.config)

        if args.config.startswith('hdfs://'):
            args.config = get_from_hdfs(args.config)

    if args.checkpoint.startswith('hdfs://'):
        args.checkpoint = get_from_hdfs(args.checkpoint)

    run(args)


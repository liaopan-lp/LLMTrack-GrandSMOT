# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os
import os.path as osp

from mmengine.config import Config, DictAction
from mmengine.registry import RUNNERS
from mmengine.runner import Runner
from mmdet.utils import setup_cache_size_limit_of_dynamo
from mmdet.datasets.smot_dataset import SMOTDataset
from mmdet.evaluation import CustomMOTChallengeMetric


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate a detector (MOT)')  # 1. 修改脚本描述为评估
    parser.add_argument('--config', help='eval config file path',
                        default='./configs/grounding_dino_swin_t_tracking.py')
    parser.add_argument('--work-dir', help='the dir to save eval logs', default='./work_dir')
    # 2. 新增关键参数：指定要评估的权重文件
    parser.add_argument('--checkpoint', default=r'G:\LLMDet\work_dir\iter_20000.pth', help='checkpoint file path to evaluate')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
             'in xxx=yyy format will be merged into config file. If the value to '
             'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
             'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
             'Note that the quotation marks are necessary and that no white space '
             'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='pytorch',
        help='job launcher')
    # 保留分布式相关参数（评估也支持多卡）
    parser.add_argument('--local_rank', '--local-rank', type=int, default='0')
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def main():
    args = parse_args()

    # 保持dynamo缓存优化（不影响评估）
    setup_cache_size_limit_of_dynamo()

    # 加载配置文件
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # 设置工作目录（用于保存评估日志）
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    # 3. 评估核心配置调整
    # 禁用训练相关配置（amp/自动缩放LR）
    cfg.pop('amp', None)
    cfg.pop('auto_scale_lr', None)
    # 指定要评估的权重文件（核心！）
    cfg.load_from = args.checkpoint
    # 关闭resume（评估不需要恢复训练）
    cfg.resume = False
    # 评估时的通用配置
    cfg.find_unused_parameters = True  # 保持兼容
    cfg.test_dataloader['shuffle'] = False  # 评估时关闭数据打乱
    cfg.test_dataloader['persistent_workers'] = False  # 可选：避免多进程问题

    # 4. 构建Runner（和训练逻辑一致，但后续调用评估方法）
    if 'runner_type' not in cfg:
        runner = Runner.from_cfg(cfg)
    else:
        runner = RUNNERS.build(cfg)

    # 5. 执行评估（核心：替换train()为test()）
    # test()：评估测试集（test_dataloader）
    # val()：评估验证集（val_dataloader），根据你的需求选择
    metrics = runner.test()
    # 打印评估结果（可选，Runner会自动记录日志）
    print('Evaluation results:', metrics)


if __name__ == '__main__':
    # 分布式环境变量（单卡评估保持默认即可）
    os.environ['RANK'] = str(0)
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29600'
    os.environ['WORLD_SIZE'] = '1'
    os.environ['nproc_per_node'] = '1'
    os.environ['find_unused_parameters'] = 'True'
    os.environ['TORCH_DISTRIBUTED_DEBUG'] = 'DETAIL'

    main()
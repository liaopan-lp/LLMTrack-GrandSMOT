# Copyright (c) OpenMMLab. All rights reserved.
import torch
# 核心修改：从 mmengine.model 导入并行模块
from mmengine.model import MMDistributedDataParallel
# 工厂字典现在可以直接使用导入的类
dp_factory = {'cuda': MMDistributedDataParallel, 'cpu': MMDistributedDataParallel}
ddp_factory = {'cuda': MMDistributedDataParallel}


def build_dp(model, device='cuda', dim=0, *args, **kwargs):
    """build DataParallel module by device type.

    if device is cuda, return a MMDataParallel model; if device is npu,
    return a NPUDataParallel model.
    Args:
        model (:class:`nn.Module`): model to be parallelized.
        device (str): device type, cuda, cpu or npu. Defaults to cuda.
        dim (int): Dimension used to scatter the data. Defaults to 0.
    Returns:
        nn.Module: the model to be parallelized.
    """
    # MMEngine 的 MMDataParallel 已内置对 NPU 的支持，不再需要导入特定的 NPUDataParallel
    if device == 'npu':
        # dp_factory['npu'] = NPUDataParallel # <-- 不再需要
        torch.npu.set_device(kwargs['device_ids'][0])
        torch.npu.set_compile_mode(jit_compile=False)
        model = model.npu()
    elif device == 'cuda':
        model = model.cuda(kwargs['device_ids'][0])

    # 直接使用 MMEngine 的 MMDistributedDataParallel，它会处理不同设备
    return MMDistributedDataParallel(model, dim=dim, *args, **kwargs)


def build_ddp(model, device='cuda', *args, **kwargs):
    """Build DistributedDataParallel module by device type.
    If device is cuda, return a MMDistributedDataParallel model;
    if device is npu, return a NPUDistributedDataParallel model.
    Args:
        model (:class:`nn.Module`): module to be parallelized.
        device (str): device type, npu or cuda.
    Returns:
        :class:`nn.Module`: the module to be parallelized
    References:
        .. [1] https://pytorch.org/docs/stable/generated/torch.nn.parallel.
                     DistributedDataParallel.html
    """
    assert device in ['cuda', 'npu'], 'Only available for cuda or npu devices.'
    # MMEngine 的 MMDistributedDataParallel 已内置对 NPU 的支持
    if device == 'npu':
        # from mmcv.device.npu import NPUDistributedDataParallel # <-- 不再需要
        torch.npu.set_compile_mode(jit_compile=False)
        # ddp_factory['npu'] = NPUDistributedDataParallel # <-- 不再需要
        model = model.npu()
    elif device == 'cuda':
        # 在 DDP 中，设备分配通常由 find_unused_parameters 等参数和环境自动处理
        # model.cuda() 这一步通常在外部的训练脚本中完成，但保留也无妨
        model = model.cuda()

    # 直接使用 MMEngine 的 MMDistributedDataParallel
    return MMDistributedDataParallel(model, *args, **kwargs)


def is_npu_available():
    """Returns a bool indicating if NPU is currently available."""
    return hasattr(torch, 'npu') and torch.npu.is_available()


def get_device():
    """Returns an available device, cpu, cuda or npu."""
    is_device_available = {
        'npu': is_npu_available(),
        'cuda': torch.cuda.is_available()
    }
    device_list = [k for k, v in is_device_available.items() if v]
    return device_list[0] if len(device_list) >= 1 else 'cpu'
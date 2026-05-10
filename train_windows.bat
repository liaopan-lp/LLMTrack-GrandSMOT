@echo off
set CONFIG=%1
set GPUS=%2
if "%NNODES%"=="" set NNODES=1
if "%NODE_RANK%"=="" set NODE_RANK=0
if "%PORT%"=="" set PORT=29500
if "%MASTER_ADDR%"=="" set MASTER_ADDR=127.0.0.1

set PYTHONPATH=%~dp0..;%PYTHONPATH%
python -m torch.distributed.launch ^
    --nnodes=%NNODES% ^
    --node_rank=%NODE_RANK% ^
    --master_addr=%MASTER_ADDR% ^
    --nproc_per_node=%GPUS% ^
    --master_port=%PORT% ^
    %~dp0mmdet_train.py ^
    %CONFIG% ^
    --launcher pytorch %3 %4 %5 %6 %7 %8 %9
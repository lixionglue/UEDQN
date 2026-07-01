#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan  8 10:53:23 2019

@author: william
"""

import random

import numpy as np
import torch
import subprocess
import re


def set_global_seed(seed, env):
    torch.manual_seed(seed)
    env.seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def quantile_huber_loss(x,y, device, kappa=1):

    batch_size = x.shape[0] 
    num_quant = x.shape[1]

    #Get x and y to repeat here
    x = x.unsqueeze(2).repeat(1,1,num_quant)
    y = y.unsqueeze(2).repeat(1,1,num_quant).transpose(1,2)

    tau_hat = torch.linspace(0.0, 1.0 - 1. / num_quant, num_quant) + 0.5 / num_quant
    tau_hat = tau_hat.to(device)
    tau_hat = tau_hat.unsqueeze(0).unsqueeze(2).repeat(batch_size, 1,num_quant)
    
    diff = y-x

    if kappa == 0:
        huber_loss = diff.abs()
    else:
        huber_loss = 0.5 * diff.abs().clamp(min=0.0, max=kappa).pow(2)
        huber_loss += kappa * (diff.abs() - diff.abs().clamp(min=0.0, max=kappa))

    quantile_loss = (tau_hat - (diff < 0).float()).abs() * huber_loss

    return quantile_loss.mean(2).mean(0).sum()

def get_free_gpu():
    try:
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,nounits,noheader'], encoding='utf-8')
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        return None

    # 使用正则表达式解析输出，提取利用率
    util_pattern = re.compile(r'(\d+)')
    util_values = util_pattern.findall(output)
    
    # 将利用率字符串转换为整数
    util_values = [int(util) for util in util_values]
    
    # 找到利用率最低的GPU索引
    if not util_values:
        return None
    least_util_index = util_values.index(min(util_values))
    
    # 获取该GPU的编号（假设nvidia-smi输出的第一个GPU编号为0）
    least_util_gpu_id = least_util_index
    
    return least_util_gpu_id
    

# -*- coding: utf-8 -*-
# @Time    : ALS
# @Author  : phylosopher
# @File    : 
# @Project : MCR_ALS
# @Software: PyCharm
import datetime
import time

import matplotlib
import numpy as np
import torch
from scipy import sparse
from scipy.linalg import solve
from scipy.sparse.linalg import spsolve


def fun_als_torch(y, lam, p, niter=10, device=None, return_numpy=True):
    '''
    PyTorch版本的ALS基线校正
    :param y: 原始信号数据（一维数组或Tensor）
    :param lam: 平滑度参数
    :param p: 非对称参数 (0 < p < 1)
    :param niter: 迭代次数
    :param device: 指定设备 ('cpu' 或 'cuda')
    :param return_numpy: 是否返回NumPy数组（默认True）
    :return: 基线（NumPy数组或Tensor）
    '''
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 保存原始数据类型
    is_numpy = isinstance(y, np.ndarray)

    # 转换为Tensor
    if is_numpy:
        y_tensor = torch.from_numpy(y).float().to(device)
    else:
        y_tensor = y.float().to(device)

    L = len(y_tensor)

    # 构造二阶差分矩阵
    eye = torch.eye(L, device=device)
    D = torch.diff(eye, n=2, dim=0)
    DTD = D.T @ D

    # 初始化
    w = torch.ones(L, device=device)
    z = torch.zeros(L, device=device)

    for i in range(niter):
        # 构建系数矩阵
        Z = torch.diag(w) + lam * DTD

        # 右侧向量
        b = w * y_tensor

        # 求解线性系统
        try:
            z = torch.linalg.solve(Z, b)
        except RuntimeError:
            # 添加正则化
            Z = Z + 1e-8 * torch.eye(L, device=device)
            z = torch.linalg.solve(Z, b)

        # 更新权重
        residual = y_tensor - z
        w = p * (residual > 0).float() + (1 - p) * (residual < 0).float()
        w = torch.clamp(w, min=1e-8)

    # 根据参数决定返回类型
    if return_numpy:
        return z.cpu().numpy() if device.type == 'cuda' else z.numpy()
    else:
        return z

def fun_als_dense_v1(y, lam, p, niter=10):
    '''
    :param y:   原始信号数据（一维数组）
    :param lam:     平滑度参数，控制基线的平滑程度
    :param p:   非对称参数，控制对正负偏差的惩罚权重
    :param niter:   迭代次数，默认10次
    :return:
    '''
    L = len(y)
    # 修复：构造正确维度的二阶差分矩阵
    D = np.diff(np.eye(L), 2, axis=0)
    w = np.ones(L)
    z = np.zeros(L)
    DTD = D.T @ D
    start = time.time()

    for i in range(niter):
        W = np.diag(w)  # 对角权重矩阵
        # 修复：正确的矩阵运算
        Z = W + lam * DTD  # 注意这里是 D.T @ D 不是 D @ D.T
        # 求解线性系统
        z = solve(Z, w * y, assume_a='sym')
        # 更新权重
        # w = p * (y > z) + (1 - p) * (y < z)
        # w = (1 - p) * (y > z) + p * (y < z)
        w = p * (y > z) + (1 - p) * (y < z)
        # w = (y-z) * (y > z) + (1-p) * (y < z)
        # w = y-z
    print(f'als{lam}, {p}, {niter}用时', time.time() - start, 's')
    return z


def fun_als_dense(y, lam, p, niter=10):
    '''
    :param y:   原始信号数据（一维数组）
    :param lam: 平滑度参数，控制基线的平滑程度
    :param p:   非对称参数，控制对正负偏差的惩罚权重 (0 < p < 1)
    :param niter: 迭代次数，默认10次
    :return: z - 估计的基线
    '''
    L = len(y)

    # 构造二阶差分矩阵 (L-2) x L
    D = np.diff(np.eye(L), 2, axis=0)

    # 初始化权重和基线
    w = np.ones(L)
    z = np.zeros(L)

    # 预计算 D.T @ D 以提高效率
    DTD = D.T @ D

    for i in range(niter):
        # 构建权重对角矩阵
        W = np.diag(w)

        # 构建系数矩阵：W + lam * D.T @ D
        Z = W + lam * DTD

        # 构建右侧向量
        b = w * y

        try:
            # 求解线性系统
            z = solve(Z, b, assume_a='pos', check_finite=False)
        except np.linalg.LinAlgError:
            # 如果矩阵病态，尝试使用正则化
            Z = Z + 1e-8 * np.eye(L)
            z = solve(Z, b, assume_a='pos', check_finite=False)

        # 计算残差
        residual = y - z

        # 更新权重：对正残差和负残差应用不同的权重
        # p 是正残差的权重，(1-p) 是负残差的权重
        w = p * (residual > 0) + (1 - p) * (residual < 0)

        # 添加小的常数避免权重为0（数值稳定性）
        w = np.maximum(w, 1e-8)

    return z


# 色谱分析 - 去除基线漂移
# 光谱处理 - 背景校正
# 生物信号 - ECG/EEG基线去除
# 化学数据 - 拉曼光谱基线校正
def fun_als(y, lam, p, niter=10):
    # 构造二阶差分矩阵
    L = len(y)
    D = sparse.csc_matrix(np.diff(np.eye(L), 2))
    # 初始化权重
    w = np.ones(L)
    z = 0
    for i in range(niter):
        # 构造权重矩阵
        W = sparse.spdiags(w, 0, L, L)
        # 构建线性系统：W + λ·D·Dᵀ
        Z = W + lam * D.dot(D.transpose())
        # 求解加权最小二乘问题
        z = spsolve(Z, w * y)
        # 更新非对称权重
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def smart_als(y, lam, p, niter=10, use_sparse=None):
    L = len(y)

    # 自动选择策略
    if use_sparse is None:
        use_sparse = L > 1000  # 超过1000点用稀疏矩阵

    if use_sparse:
        # 稀疏版本（原函数）
        return fun_als(y, lam, p, niter)
    else:
        # 稠密版本（简化实现）
        return fun_als_dense(y, lam, p, niter)

import matplotlib.pyplot as plt

matplotlib.rcParams['font.sans-serif'] = 'Arial Unicode MS'

# 生成带基线的测试信号
x = np.linspace(0, 10, 1000)
y = np.exp(-(x-5)**2) + 0.1*x + 0.1*np.random.normal(size=1000)

lamS = [100, 1000, 10000]
ps = [0.1, 0.01, 0.001]
iters = [10]

func_als = fun_als_torch

# ALS基线校正
baseline = func_als(y, lam=lamS[0], p=ps[1], niter=10)
baseline1 = func_als(y, lam=lamS[1], p=ps[1], niter=10)
baseline2 = func_als(y, lam=lamS[2], p=ps[1], niter=10)
baseline3 = func_als(y, lam=lamS[2], p=ps[0], niter=10)
baseline4 = func_als(y, lam=lamS[2], p=ps[2], niter=10)
corrected = y - baseline

# 绘图对比
plt.figure(figsize=(20, 12))
plt.plot(y, label='原始信号')
# plt.plot(baseline, label='估计基线')
# plt.plot(baseline1, label='估计基线1')
plt.plot(baseline2, label=f'估计基线:lam={lamS[2]}, p={ps[1]}')
plt.plot(baseline3, label=f'估计基线:lam={lamS[2]}, p={ps[0]}')
plt.plot(baseline4, label=f'估计基线:lam={lamS[2]}, p={ps[2]}')
# plt.plot(corrected, label='校正后信号')
plt.legend()
plt.show()
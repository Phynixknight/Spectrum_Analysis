# -*- coding: utf-8 -*-
# @Time    : mcr_als
# @Author  : phylosopher
# @File    : 
# @Project : MCR_ALS
# @Software: PyCharm

# 查询当前系统所有字体
# from matplotlib.font_manager import FontManager
#
# mpl_fonts = set(f.name for f in FontManager().ttflist)
#
# print('all font list get from matplotlib.font_manager:')
# for f in sorted(mpl_fonts):
#     if 'Unicode' in f:
#         print('\t' + f)
#         matplotlib.rcParams['font.sans-serif'] = f
#         break

import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import nnls
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pandas as pd

matplotlib.rcParams['font.sans-serif'] = 'Arial Unicode MS'

class MCR_ALS:
    """
    多元曲线分辨率-交替最小二乘法
    用于从时间分辨光谱中解析组分浓度和纯光谱
    """

    def __init__(self, n_components=3, max_iter=1000, tol=1e-6):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.convergence = []

    def fit(self, X):
        """
        拟合MCR-ALS模型
        X: 光谱矩阵 (n_times × n_wavenumbers)
        """
        self.X = X.copy()
        n_times, n_wavenumbers = X.shape

        # 1. 初始化 - 使用PCA或随机初始化
        pca = PCA(n_components=self.n_components)
        C_init = np.abs(pca.fit_transform(X))
        S_init = np.abs(pca.components_)

        # 2. 交替最小二乘优化
        C = C_init.copy()
        S = S_init.copy()

        for iteration in range(self.max_iter):
            # 固定S，更新C (浓度轮廓)
            for i in range(n_times):
                # 使用非负最小二乘，确保浓度非负
                C[i, :], _ = nnls(S.T, X[i, :])

            # 固定C，更新S (光谱轮廓)
            for j in range(n_wavenumbers):
                S[:, j], _ = nnls(C, X[:, j])

            # 计算重建误差
            X_reconstructed = C @ S
            error = np.linalg.norm(X - X_reconstructed, 'fro')
            self.convergence.append(error)

            # 检查收敛
            if iteration > 0 and abs(self.convergence[-2] - error) < self.tol:
                print(f"收敛于迭代 {iteration}, 误差: {error:.6f}")
                break

            if iteration % 100 == 0:
                print(f"迭代 {iteration}, 误差: {error:.6f}")

        self.C = C  # 浓度矩阵
        self.S = S  # 光谱矩阵
        self.X_reconstructed = X_reconstructed

        return self

    def plot_results(self, time_axis=None, wavenumber_axis=None):
        """绘制MCR-ALS结果"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 原始数据
        if time_axis is None:
            time_axis = np.arange(self.X.shape[0])
        if wavenumber_axis is None:
            wavenumber_axis = np.arange(self.X.shape[1])

        # 1. 原始光谱热图
        im1 = axes[0, 0].imshow(self.X, aspect='auto',
                                extent=[wavenumber_axis[0], wavenumber_axis[-1],
                                        time_axis[-1], time_axis[0]])
        axes[0, 0].set_title('原始时间分辨光谱')
        axes[0, 0].set_xlabel('拉曼位移 (cm⁻¹)')
        axes[0, 0].set_ylabel('时间')
        plt.colorbar(im1, ax=axes[0, 0])

        # 2. 浓度趋势
        for i in range(self.n_components):
            axes[0, 1].plot(time_axis, self.C[:, i],
                            label=f'组分 {i + 1}', linewidth=2)
        axes[0, 1].set_title('浓度变化趋势')
        axes[0, 1].set_xlabel('时间')
        axes[0, 1].set_ylabel('相对浓度')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 3. 纯组分光谱
        for i in range(self.n_components):
            axes[1, 0].plot(wavenumber_axis, self.S[i, :],
                            label=f'组分 {i + 1}')
        axes[1, 0].set_title('解析的纯组分光谱')
        axes[1, 0].set_xlabel('拉曼位移 (cm⁻¹)')
        axes[1, 0].set_ylabel('强度')
        axes[1, 0].legend()

        # 4. 收敛曲线
        axes[1, 1].plot(self.convergence)
        axes[1, 1].set_title('收敛曲线')
        axes[1, 1].set_xlabel('迭代次数')
        axes[1, 1].set_ylabel('重建误差')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# 辅助函数：数据预处理
def preprocess_spectra(spectra, method='snv'):
    """
    光谱预处理
    methods: 'snv' (标准正态变换), 'norm' (归一化), 'baseline' (基线校正)
    """
    processed = spectra.copy()

    if method == 'snv':
        # 标准正态变换
        for i in range(spectra.shape[0]):
            spectrum = spectra[i, :]
            processed[i, :] = (spectrum - np.mean(spectrum)) / np.std(spectrum)

    elif method == 'norm':
        # 最大最小值归一化
        for i in range(spectra.shape[0]):
            spectrum = spectra[i, :]
            min_val, max_val = np.min(spectrum), np.max(spectrum)
            processed[i, :] = (spectrum - min_val) / (max_val - min_val)

    elif method == 'baseline':
        # 简单的基线校正 (减去最小值)
        for i in range(spectra.shape[0]):
            spectrum = spectra[i, :]
            processed[i, :] = spectrum - np.min(spectrum)

    return processed


# 生成模拟数据函数
def generate_simulated_raman_data(n_times=50, n_wavenumbers=200):
    """
    生成模拟的时间分辨拉曼数据
    模拟反应: A → B → C
    """
    # 生成拉曼位移轴
    wavenumbers = np.linspace(500, 2000, n_wavenumbers)

    # 生成三个组分的纯光谱 (模拟高斯峰)
    S_true = np.zeros((3, n_wavenumbers))

    # 组分A的光谱 (反应物)
    S_true[0, :] = (1.0 * np.exp(-(wavenumbers - 800) ** 2 / (2 * 50 ** 2)) +
                    0.6 * np.exp(-(wavenumbers - 1200) ** 2 / (2 * 40 ** 2)))

    # 组分B的光谱 (中间体)
    S_true[1, :] = (0.8 * np.exp(-(wavenumbers - 1000) ** 2 / (2 * 45 ** 2)) +
                    0.9 * np.exp(-(wavenumbers - 1500) ** 2 / (2 * 35 ** 2)))

    # 组分C的光谱 (产物)
    S_true[2, :] = (1.2 * np.exp(-(wavenumbers - 600) ** 2 / (2 * 55 ** 2)) +
                    0.7 * np.exp(-(wavenumbers - 1700) ** 2 / (2 * 60 ** 2)))

    # 生成浓度趋势
    time_axis = np.linspace(0, 10, n_times)
    C_true = np.zeros((n_times, 3))

    # 反应物A: 指数衰减
    C_true[:, 0] = np.exp(-0.5 * time_axis)

    # 中间体B: 先升后降
    C_true[:, 1] = (time_axis * np.exp(-0.3 * time_axis)) * 2

    # 产物C: 增长然后饱和
    C_true[:, 2] = 1 - np.exp(-0.4 * time_axis)

    # 归一化浓度
    C_true = C_true / np.max(C_true, axis=0)

    # 生成光谱数据 (加入噪声)
    X_true = C_true @ S_true
    noise = 0.02 * np.random.randn(*X_true.shape)  # 2%的噪声
    X_noisy = X_true + noise

    return time_axis, wavenumbers, X_noisy, C_true, S_true


# PCA分析函数
def perform_pca_analysis(X, n_components=3):
    """执行PCA分析用于初步探索"""
    # 标准化数据
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X_scaled)
    loadings = pca.components_

    # 绘制PCA结果
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 得分图 (显示时间趋势)
    time_points = np.arange(scores.shape[0])
    for i in range(min(3, n_components)):
        axes[0].plot(time_points, scores[:, i],
                     label=f'PC{i + 1} ({pca.explained_variance_ratio_[i]:.1%})')
    axes[0].set_title('PCA得分 - 时间趋势')
    axes[0].set_xlabel('时间点')
    axes[0].set_ylabel('得分值')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 载荷图 (显示光谱特征)
    wavenumbers = np.arange(loadings.shape[1])
    for i in range(min(3, n_components)):
        axes[1].plot(wavenumbers, loadings[i, :],
                     label=f'PC{i + 1}')
    axes[1].set_title('PCA载荷 - 光谱特征')
    axes[1].set_xlabel('拉曼位移')
    axes[1].set_ylabel('载荷值')
    axes[1].legend()

    plt.tight_layout()
    plt.show()

    print(f"累计方差解释率: {np.sum(pca.explained_variance_ratio_):.3f}")

    return scores, loadings, pca.explained_variance_ratio_


def process_real_data(csv_file_path):
    """
    处理真实拉曼数据的函数
    csv_file_path: 包含时间分辨光谱的CSV文件路径
    """
    # 读取数据
    data = pd.read_csv(csv_file_path)

    # 假设第一列是时间，其余是光谱数据
    time_axis = data.iloc[:, 0].values
    spectra_data = data.iloc[:, 1:].values
    wavenumbers = np.arange(spectra_data.shape[1])  # 或者从文件读取实际的拉曼位移

    # 预处理
    processed_spectra = preprocess_spectra(spectra_data, method='snv')

    # PCA分析确定组分数
    perform_pca_analysis(processed_spectra)

    # 交互式选择组分数
    n_comp = int(input("根据PCA结果，请输入组分数: "))

    # MCR-ALS分析
    mcr = MCR_ALS(n_components=n_comp, max_iter=1000)
    mcr.fit(processed_spectra)
    mcr.plot_results(time_axis=time_axis, wavenumber_axis=wavenumbers)

    return mcr


# 使用示例
# mcr_results = process_real_data("your_raman_data.csv")

def main():
    """主函数：演示完整的拉曼趋势分析流程"""

    # 1. 生成模拟数据
    print("生成模拟拉曼数据...")
    time_axis, wavenumbers, X, C_true, S_true = generate_simulated_raman_data()

    # 2. 数据预处理
    print("数据预处理...")
    X_processed = preprocess_spectra(X, method='baseline')

    # 3. PCA初步分析
    print("执行PCA分析...")
    scores, loadings, variance_ratio = perform_pca_analysis(X_processed)

    # 4. MCR-ALS分析
    print("执行MCR-ALS分析...")
    mcr = MCR_ALS(n_components=3, max_iter=500, tol=1e-6)
    mcr.fit(X_processed)

    # 5. 绘制结果
    print("绘制分析结果...")
    mcr.plot_results(time_axis=time_axis, wavenumber_axis=wavenumbers)

    # 6. 趋势分析报告
    print("\n=== 趋势分析报告 ===")
    print("检测到3个主要组分：")

    # 分析每个组分的趋势类型
    for i in range(3):
        conc = mcr.C[:, i]
        # 计算趋势特征
        start_to_end = conc[-1] - conc[0]
        max_point = np.argmax(conc)

        if start_to_end < -0.1 and max_point < 5:
            trend = "反应物 (持续下降)"
        elif start_to_end > 0.1 and max_point > len(conc) - 5:
            trend = "产物 (持续上升)"
        else:
            trend = "中间体 (先升后降)"

        print(f"组分 {i + 1}: {trend}")
        print(f"  - 初始浓度: {conc[0]:.3f}")
        print(f"  - 最终浓度: {conc[-1]:.3f}")
        print(f"  - 峰值位置: 时间点 {max_point}")


if __name__ == "__main__":
    main()
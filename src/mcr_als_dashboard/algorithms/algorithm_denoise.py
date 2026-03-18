# -*- coding: utf-8 -*-
# @Time    : algorithm_denoise
# @Author  : phylosopher
# @File    : 
# @Project : MCR_ALS
# @Software: PyCharm
import pandas as pd
from sympy.printing.pretty.pretty_symbology import line_width

# 最佳参数（根据测试）
best_params = {
    'lam': 1e3,      # 中等平滑
    'p': 0.5,        # 对称处理
    'alpha': 0.7,    # 较强的中心化
    'niter': 10
}

# 或者使用分位数版本
best_params_quantile = {
    'lam': 1e3,
    'quantile': 0.5,  # 中位数
    'niter': 10
}
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.sans-serif'] = 'Arial Unicode MS'

def als_central_tendency(y, lam=1e3, p=0.5, niter=10, alpha=0.1, device=None):
    """
    估计曲线中心趋势的ALS算法
    :param y: 原始信号
    :param lam: 平滑参数（比传统ALS小）
    :param p: 非对称参数（设为0.5或接近0.5）
    :param niter: 迭代次数
    :param alpha: 中心化强度参数（0-1）
    :return: 估计的中心趋势曲线
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 转换输入
    if isinstance(y, np.ndarray):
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

    # 计算信号的全局统计量作为参考
    y_median = torch.median(y_tensor)
    y_mean = torch.mean(y_tensor)
    y_std = torch.std(y_tensor)

    for i in range(niter):
        # 构建系数矩阵
        Z = torch.diag(w) + lam * DTD

        # 右侧向量
        b = w * y_tensor

        # 求解
        try:
            z = torch.linalg.solve(Z, b)
        except:
            Z = Z + 1e-8 * torch.eye(L, device=device)
            z = torch.linalg.solve(Z, b)

        # 计算残差
        residual = y_tensor - z

        # 方法1：基于分位数的权重更新
        # 我们希望基线在信号的中位数附近
        residual_median = torch.median(residual)
        residual_std = torch.std(residual)

        # 计算每个点与中位数的距离
        distance_to_median = torch.abs(residual - residual_median)

        # 基于距离的权重：离中位数越近，权重越大
        weights = torch.exp(-distance_to_median / (residual_std + 1e-8))

        # 结合传统的非对称权重
        traditional_weights = p * (residual > 0).float() + (1 - p) * (residual < 0).float()

        # 组合权重：使用alpha控制中心化强度
        w = alpha * weights + (1 - alpha) * traditional_weights

        # 确保权重不为零
        w = torch.clamp(w, min=1e-8, max=1.0)

    return z.cpu().numpy()


def als_adaptive_quantile(y, lam=1e3, quantile=0.5, niter=10, device=None):
    """
    自适应分位数ALS，可以精确控制基线位置
    :param quantile: 分位数 (0-1)，0.5表示中位数
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if isinstance(y, np.ndarray):
        y_tensor = torch.from_numpy(y).float().to(device)
    else:
        y_tensor = y.float().to(device)

    L = len(y_tensor)

    eye = torch.eye(L, device=device)
    D = torch.diff(eye, n=2, dim=0)
    DTD = D.T @ D

    w = torch.ones(L, device=device)
    z = torch.zeros(L, device=device)

    for i in range(niter):
        # 求解
        Z = torch.diag(w) + lam * DTD
        try:
            z = torch.linalg.solve(Z, w * y_tensor)
        except:
            Z = Z + 1e-8 * torch.eye(L, device=device)
            z = torch.linalg.solve(Z, w * y_tensor)

        # 计算残差
        residual = y_tensor - z

        # 计算目标分位数的残差
        target_residual = torch.quantile(residual, quantile)

        # 更新权重：鼓励基线通过目标分位数
        # 对低于目标分位数的点（残差为正）和高于目标分位数的点（残差为负）使用不同的权重
        if quantile < 0.5:
            # 偏向较低的分位数，惩罚正残差更重
            w = (1 - quantile) * (residual > target_residual).float() + \
                quantile * (residual < target_residual).float()
        elif quantile > 0.5:
            # 偏向较高的分位数，惩罚负残差更重
            w = quantile * (residual > target_residual).float() + \
                (1 - quantile) * (residual < target_residual).float()
        else:
            # 中位数：对称处理
            w = 0.5 * (residual > target_residual).float() + \
                0.5 * (residual < target_residual).float()

        w = torch.clamp(w, min=1e-8)

    return z.cpu().numpy()


def als_robust_center(y, lam=1e3, niter=10, device=None):
    """
    鲁棒的中心趋势估计，结合中位数和M估计
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if isinstance(y, np.ndarray):
        y_tensor = torch.from_numpy(y).float().to(device)
    else:
        y_tensor = y.float().to(device)

    L = len(y_tensor)

    eye = torch.eye(L, device=device)
    D = torch.diff(eye, n=2, dim=0)
    DTD = D.T @ D

    w = torch.ones(L, device=device)
    z = torch.zeros(L, device=device)

    for i in range(niter):
        # 求解当前估计
        Z = torch.diag(w) + lam * DTD
        try:
            z = torch.linalg.solve(Z, w * y_tensor)
        except:
            Z = Z + 1e-8 * torch.eye(L, device=device)
            z = torch.linalg.solve(Z, w * y_tensor)

        # 计算残差
        residual = y_tensor - z

        # 鲁棒的权重函数：Huber损失函数
        # 当残差较小时，权重接近1；残差较大时，权重减小
        residual_median = torch.median(residual)
        residual_mad = torch.median(torch.abs(residual - residual_median))

        # Huber阈值
        c = 1.345 * residual_mad  # 常用值

        # Huber权重函数
        abs_residual = torch.abs(residual)
        w = torch.where(abs_residual <= c,
                        torch.ones_like(residual),
                        c / (abs_residual + 1e-8))

        w = torch.clamp(w, min=1e-8)

    return z.cpu().numpy()


def als_windowed_median(y, lam=1e3, window_size=51, niter=10, device=None):
    """
    结合滑动窗口中位数的ALS
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if isinstance(y, np.ndarray):
        y_tensor = torch.from_numpy(y).float().to(device)
    else:
        y_tensor = y.float().to(device)

    L = len(y_tensor)

    eye = torch.eye(L, device=device)
    D = torch.diff(eye, n=2, dim=0)
    DTD = D.T @ D

    # 计算滑动窗口中位数作为初始引导
    y_np = y_tensor.cpu().numpy()
    from scipy.ndimage import median_filter
    median_guide = median_filter(y_np, size=window_size, mode='reflect')
    median_guide = torch.from_numpy(median_guide).float().to(device)

    w = torch.ones(L, device=device)
    z = torch.zeros(L, device=device)

    for i in range(niter):
        # 求解
        Z = torch.diag(w) + lam * DTD
        try:
            z = torch.linalg.solve(Z, w * y_tensor)
        except:
            Z = Z + 1e-8 * torch.eye(L, device=device)
            z = torch.linalg.solve(Z, w * y_tensor)

        # 计算残差
        residual = y_tensor - z

        # 基于中位数引导的权重更新
        # 鼓励基线靠近滑动窗口的中位数
        distance_to_median = torch.abs(z - median_guide)
        median_weight = torch.exp(-distance_to_median / (torch.std(distance_to_median) + 1e-8))

        # 传统的非对称权重
        traditional_weight = 0.5 * (residual > 0).float() + 0.5 * (residual < 0).float()

        # 组合权重：随着迭代，逐渐增加中位数引导的权重
        blend_ratio = min(i / niter, 1.0)
        w = blend_ratio * median_weight + (1 - blend_ratio) * traditional_weight

        w = torch.clamp(w, min=1e-8)

    return z.cpu().numpy()


class CentralTendencyALS:
    """
    综合的中心趋势ALS估计器
    """

    def __init__(self, method='adaptive', lam=1e3, **kwargs):
        """
        :param method: 'adaptive', 'quantile', 'robust', 'windowed'
        """
        self.method = method
        self.lam = lam
        self.kwargs = kwargs

    def fit(self, y):
        if self.method == 'adaptive':
            return als_central_tendency(y, lam=self.lam, **self.kwargs)
        elif self.method == 'quantile':
            return als_adaptive_quantile(y, lam=self.lam, **self.kwargs)
        elif self.method == 'robust':
            return als_robust_center(y, lam=self.lam, **self.kwargs)
        elif self.method == 'windowed':
            return als_windowed_median(y, lam=self.lam, **self.kwargs)
        else:
            raise ValueError(f"Unknown method: {self.method}")


# 测试和可视化
def test_and_visualize(x, y):
    """测试并可视化不同方法的中心趋势估计"""
    # 生成测试信号
    np.random.seed(42)
    # x = np.linspace(0, 10, 1000)
    #
    # # 创建一个更复杂的测试信号
    # y = (np.exp(-(x - 3) ** 2 / 0.2) + 0.5 * np.exp(-(x - 7) ** 2 / 0.3) +  # 两个峰值
    #      0.1 * x + 0.05 * np.sin(2 * np.pi * x / 2) +  # 基线+周期
    #      0.1 * np.random.normal(size=1000))  # 噪声

    # 计算真实的中位数趋势（滑动窗口）
    from scipy.ndimage import median_filter
    window_size = 101
    true_median = median_filter(y, size=window_size, mode='reflect')

    # 传统ALS（作为对比）
    def traditional_als(y, lam=1e6, p=0.01, niter=10):
        y_tensor = torch.from_numpy(y).float()
        L = len(y_tensor)
        eye = torch.eye(L)
        D = torch.diff(eye, n=2, dim=0)
        DTD = D.T @ D
        w = torch.ones(L)
        z = torch.zeros(L)
        for i in range(niter):
            Z = torch.diag(w) + lam * DTD
            z = torch.linalg.solve(Z, w * y_tensor)
            residual = y_tensor - z
            w = p * (residual > 0).float() + (1 - p) * (residual < 0).float()
            w = torch.clamp(w, min=1e-8)
        return z.numpy()

    # 计算不同方法的结果
    methods = [
        ('传统ALS (p=0.01)', lambda y: traditional_als(y, lam=1e6, p=0.01)),
        ('传统ALS (p=0.5)', lambda y: traditional_als(y, lam=1e3, p=0.5)),
        ('中心趋势ALS', lambda y: als_central_tendency(y, lam=1e3, p=0.5, alpha=0.7)),
        ('分位数ALS (q=0.5)', lambda y: als_adaptive_quantile(y, lam=1e3, quantile=0.5)),
        ('分位数ALS (q=0.4)', lambda y: als_adaptive_quantile(y, lam=1e3, quantile=0.4)),
        ('鲁棒中心ALS', lambda y: als_robust_center(y, lam=1e3)),
        ('滑动窗口中值引导', lambda y: als_windowed_median(y, lam=1e3, window_size=101)),
    ]

    # 可视化

    fig, axes = plt.subplots(4, 2, figsize=(40, 24))
    axes = axes.flatten()

    for idx, (name, method_func) in enumerate(methods):
        if idx >= len(axes):
            break

        ax = axes[idx]

        # 计算基线
        baseline = method_func(y)

        # 计算残差统计
        residuals = y - baseline
        rmse = np.sqrt(np.mean(residuals ** 2))
        median_diff = np.median(residuals)

        # 绘图
        ax.plot(x, y, 'b-', alpha=0.3, label='原始信号', linewidth=0.5)
        ax.plot(x, baseline, 'r-', linewidth=2, label=f'估计基线')
        ax.plot(x, true_median, 'g--', alpha=0.7, label='滑动中位数', linewidth=1.5)

        ax.fill_between(x, baseline, true_median, alpha=0.2, color='orange')

        ax.set_title(f'{name}\nRMSE: {rmse:.3f}, 中位数差: {median_diff:.3f}')
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # 残差分析
    print("残差统计分析:")
    print("=" * 50)

    for name, method_func in methods:
        baseline = method_func(y)
        residuals = y - baseline

        print(f"{name:25s}: RMSE={np.std(residuals):.4f}, "
              f"中位数={np.median(residuals):.4f}, "
              f"偏度={np.mean(residuals ** 3) / np.std(residuals) ** 3:.4f}")


# 测试和可视化
def test_and_visualize_v2(x, y):
    """测试并可视化不同方法的中心趋势估计"""

    # 计算真实的中位数趋势（滑动窗口）
    from scipy.ndimage import median_filter
    window_size = 101
    true_median = median_filter(y, size=window_size, mode='reflect')

    # 传统ALS（作为对比）
    def traditional_als(y, lam=1e6, p=0.01, niter=10):
        y_tensor = torch.from_numpy(y).float()
        L = len(y_tensor)
        eye = torch.eye(L)
        D = torch.diff(eye, n=2, dim=0)
        DTD = D.T @ D
        w = torch.ones(L)
        z = torch.zeros(L)
        for i in range(niter):
            Z = torch.diag(w) + lam * DTD
            z = torch.linalg.solve(Z, w * y_tensor)
            residual = y_tensor - z
            w = p * (residual > 0).float() + (1 - p) * (residual < 0).float()
            w = torch.clamp(w, min=1e-8)
        return z.numpy()

    colors = ['blue', 'black', 'gray', 'red', 'orange', 'green','purple', 'magenta', 'brown', 'cyan']

    # 计算不同方法的结果
    methods = [
        ('传统ALS (p=0.01)', lambda y: traditional_als(y, lam=1e6, p=0.01)),
        ('传统ALS (p=0.5)', lambda y: traditional_als(y, lam=1e3, p=0.5)),
        ('中心趋势ALS', lambda y: als_central_tendency(y, lam=1e3, p=0.5, alpha=0.7)),
        ('分位数ALS (q=0.5)', lambda y: als_adaptive_quantile(y, lam=1e3, quantile=0.5)),
        ('分位数ALS (q=0.4)', lambda y: als_adaptive_quantile(y, lam=1e3, quantile=0.4)),
        ('鲁棒中心ALS', lambda y: als_robust_center(y, lam=1e3)),
        ('滑动窗口中值引导', lambda y: als_windowed_median(y, lam=1e3, window_size=101)),
    ]

    # 可视化

    # fig, axes = plt.subplots(4, 2, figsize=(40, 24))
    plt.figure(figsize=(40, 24))
    # axes = axes.flatten()

    # ax = plt.subplots(1, 1)
    plt.plot(x, true_median, 'g--', alpha=0.7, label='滑动中位数', linewidth=1.5)

    for idx, (name, method_func) in enumerate(methods):
        # if idx >= len(axes):
        #     break
        #
        # ax = axes[idx]

        # 计算基线
        baseline = method_func(y)

        # 计算残差统计
        residuals = y - baseline
        rmse = np.sqrt(np.mean(residuals ** 2))
        median_diff = np.median(residuals)

        # 绘图
        plt.plot(x, y, 'b-', linewidth=0.5, color='grey', alpha=0.3,
                 label='原始信号')
        plt.plot(x, baseline, 'r-', linewidth=1, color=colors[idx%len(colors)], alpha=1,
                 label=f'{name}\nRMSE: {rmse:.3f}, 中位数差: {median_diff:.3f}')
        # ax.fill_between(x, baseline, true_median, alpha=0.2, color='orange')

        # ax.set_title(f'{name}\nRMSE: {rmse:.3f}, 中位数差: {median_diff:.3f}')
        plt.legend(loc='upper left', fontsize=16)
        # ax.grid(True, alpha=0.3)
    plt.fill_between(x, baseline, true_median, alpha=0.2, color='orange')

    plt.tight_layout()
    plt.savefig('assets/images/figure.png', dpi=600, bbox_inches='tight', transparent=False)
    # plt.show()

    # 残差分析
    print("残差统计分析:")
    print("=" * 50)

    for name, method_func in methods:
        baseline = method_func(y)
        residuals = y - baseline

        print(f"{name:25s}: RMSE={np.std(residuals):.4f}, "
              f"中位数={np.median(residuals):.4f}, "
              f"偏度={np.mean(residuals ** 3) / np.std(residuals) ** 3:.4f}")


def interactive_parameter_exploration(y):
    """
    交互式参数探索
    """
    import ipywidgets as widgets
    from IPython.display import display

    x = np.linspace(0, 10, len(y))

    # 创建控件
    lam_slider = widgets.FloatLogSlider(
        value=1e3, min=2, max=6, step=0.1,
        description='lam:', readout_format='.1e'
    )

    p_slider = widgets.FloatSlider(
        value=0.5, min=0.01, max=0.99, step=0.01,
        description='p:'
    )

    alpha_slider = widgets.FloatSlider(
        value=0.5, min=0.0, max=1.0, step=0.05,
        description='alpha:'
    )

    quantile_slider = widgets.FloatSlider(
        value=0.5, min=0.1, max=0.9, step=0.05,
        description='quantile:'
    )

    method_dropdown = widgets.Dropdown(
        options=['adaptive', 'quantile', 'robust', 'windowed'],
        value='adaptive',
        description='Method:'
    )

    def update_plot(lam, p, alpha, quantile, method):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # 根据方法选择参数
        if method == 'adaptive':
            baseline = als_central_tendency(y, lam=lam, p=p, alpha=alpha)
        elif method == 'quantile':
            baseline = als_adaptive_quantile(y, lam=lam, quantile=quantile)
        elif method == 'robust':
            baseline = als_robust_center(y, lam=lam)
        elif method == 'windowed':
            baseline = als_windowed_median(y, lam=lam, window_size=101)

        # 原始信号和基线
        ax1.plot(x, y, 'b-', alpha=0.5, label='原始信号', linewidth=0.5)
        ax1.plot(x, baseline, 'r-', linewidth=2, label='估计基线')
        ax1.fill_between(x, y.min(), baseline, alpha=0.1, color='red')
        ax1.set_title(f'信号与基线估计 (Method: {method})')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 残差分析
        residuals = y - baseline
        ax2.hist(residuals, bins=50, alpha=0.7, density=True, label='残差分布')

        # 拟合正态分布
        from scipy.stats import norm
        mu, std = norm.fit(residuals)
        x_norm = np.linspace(residuals.min(), residuals.max(), 100)
        ax2.plot(x_norm, norm.pdf(x_norm, mu, std), 'r-', label=f'正态拟合\nμ={mu:.3f}, σ={std:.3f}')

        ax2.axvline(x=0, color='k', linestyle='--', alpha=0.5, label='零线')
        ax2.axvline(x=np.median(residuals), color='g', linestyle='--', alpha=0.8,
                    label=f'中位数={np.median(residuals):.3f}')

        ax2.set_title(
            f'残差分布 (RMSE={np.std(residuals):.3f}, 偏度={np.mean(residuals ** 3) / np.std(residuals) ** 3:.3f})')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    # 创建交互界面
    ui = widgets.VBox([method_dropdown, lam_slider, p_slider, alpha_slider, quantile_slider])
    out = widgets.interactive_output(update_plot, {
        'lam': lam_slider,
        'p': p_slider,
        'alpha': alpha_slider,
        'quantile': quantile_slider,
        'method': method_dropdown
    })

    display(ui, out)


if __name__ == "__main__":
    # 生成测试信号
    np.random.seed(42)
    x = np.linspace(0, 10, 1000)
    y = np.exp(-(x - 5) ** 2) + 0.1 * x + 0.1 * np.random.normal(size=1000)
    data = pd.read_csv('./datasets/raw/滴定实验1027.csv')
    x = data.columns[5:].astype(float).astype(int).to_numpy(dtype=int)
    y = data.iloc[100, 5:].to_numpy(dtype=np.float64)

    print("测试信号信息:")
    print(f"长度: {len(x)=}, {len(y)=}")
    print(f"最小值: {x.min()} {y.min():.3f}, 最大值: {x.max()} {y.max():.3f}")
    print(f"均值: {y.mean():.3f}, 中位数: {np.median(y):.3f}")
    print(f"标准差: {y.std():.3f}")
    print("=" * 50)

    # 运行测试
    # test_and_visualize(x, y)
    test_and_visualize_v2(x, y)

    # 如果是在Jupyter环境中，可以取消下面的注释来进行交互式探索
    # interactive_parameter_exploration(y)

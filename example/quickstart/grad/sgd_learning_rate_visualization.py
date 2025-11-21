"""
使用 ipywidgets 可视化学习率对 SGD 优化过程的影响
需要在 Jupyter Notebook 中运行
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
import ipywidgets as widgets
from IPython.display import display, clear_output
import torch
import torch.nn as nn
from torch.optim import SGD

# 创建一个简单的二次损失函数用于演示
def create_loss_function():
    """创建一个简单的二次损失函数: f(x, y) = (x-2)^2 + (y-1)^2 + 1"""
    def loss_func(x, y):
        return (x - 2)**2 + (y - 1)**2 + 1
    return loss_func

# 生成损失函数曲面数据
def generate_loss_surface():
    """生成损失函数曲面的网格数据"""
    x = np.linspace(-2, 5, 100)
    y = np.linspace(-2, 4, 100)
    X, Y = np.meshgrid(x, y)
    Z = (X - 2)**2 + (Y - 1)**2 + 1
    return X, Y, Z

# SGD 优化过程
def sgd_optimization(lr, num_steps=50, start_point=(-1, 3), print_gradients=False):
    """
    使用 SGD 优化损失函数
    
    Args:
        lr: 学习率
        num_steps: 优化步数
        start_point: 起始点 (x, y)
        print_gradients: 是否打印梯度变化过程
    
    Returns:
        path: 优化路径 [(x1, y1), (x2, y2), ...]
        losses: 每一步的损失值
        gradients: 每一步的梯度值（如果 print_gradients=True）
    """
    # 使用 PyTorch 实现 SGD
    x = torch.tensor([start_point[0]], requires_grad=True, dtype=torch.float32)
    y = torch.tensor([start_point[1]], requires_grad=True, dtype=torch.float32)
    
    optimizer = SGD([x, y], lr=lr)
    
    path = [(x.item(), y.item())]
    losses = []
    gradients = []
    
    if print_gradients:
        print("=" * 80)
        print(f"SGD 优化过程 - 学习率: {lr:.4f}, 起始点: ({start_point[0]}, {start_point[1]})")
        print("=" * 80)
        print(f"{'Step':<6} {'x':<10} {'y':<10} {'Loss':<12} {'∂L/∂x':<12} {'∂L/∂y':<12} {'更新量(Δx)':<15} {'更新量(Δy)':<15}")
        print("-" * 80)
    
    for step in range(num_steps):
        # 计算损失
        loss = (x - 2)**2 + (y - 1)**2 + 1
        losses.append(loss.item())
        
        # 反向传播
        loss.backward()
        
        # 记录梯度（在更新前）
        grad_x = x.grad.item() if x.grad is not None else 0.0
        grad_y = y.grad.item() if y.grad is not None else 0.0
        gradients.append((grad_x, grad_y))
        
        # 计算更新量
        delta_x = -lr * grad_x
        delta_y = -lr * grad_y
        
        if print_gradients:
            print(f"{step+1:<6} {x.item():<10.6f} {y.item():<10.6f} {loss.item():<12.6f} "
                  f"{grad_x:<12.6f} {grad_y:<12.6f} {delta_x:<15.6f} {delta_y:<15.6f}")
        
        # 更新参数
        optimizer.step()
        
        # 清零梯度
        optimizer.zero_grad()
        
        # 记录路径
        path.append((x.item(), y.item()))
    
    if print_gradients:
        print("-" * 80)
        print(f"最终点: ({path[-1][0]:.6f}, {path[-1][1]:.6f}), 最终损失: {losses[-1]:.6f}")
        print(f"最优解: (2.000000, 1.000000), 最优损失: 1.000000")
        print("=" * 80)
    
    if print_gradients:
        return path, losses, gradients
    else:
        return path, losses



# 打印梯度变化过程的函数
def print_gradient_details(lr=0.1, num_steps=20, start_point=(-1, 3)):
    """
    打印 SGD 优化过程中梯度的详细变化
    
    Args:
        lr: 学习率
        num_steps: 优化步数（建议不要太大，便于观察）
        start_point: 起始点 (x, y)
    """
    path, losses, gradients = sgd_optimization(lr, num_steps, start_point, print_gradients=True)
    
    # 额外分析：梯度大小和方向的变化
    print("\n" + "=" * 80)
    print("梯度分析:")
    print("=" * 80)
    
    grad_magnitudes = [np.sqrt(gx**2 + gy**2) for gx, gy in gradients]
    
    print(f"\n梯度大小变化:")
    print(f"  初始梯度大小: {grad_magnitudes[0]:.6f}")
    print(f"  最终梯度大小: {grad_magnitudes[-1]:.6f}")
    print(f"  梯度衰减率: {(grad_magnitudes[-1] / grad_magnitudes[0] * 100):.2f}%")
    
    print(f"\n梯度方向变化 (前5步):")
    for i in range(min(5, len(gradients))):
        gx, gy = gradients[i]
        angle = np.arctan2(gy, gx) * 180 / np.pi
        print(f"  步 {i+1}: 梯度方向角 = {angle:.2f}° (指向最优解方向)")
    
    print(f"\n参数更新统计:")
    print(f"  总更新步数: {num_steps}")
    print(f"  起始位置: ({path[0][0]:.6f}, {path[0][1]:.6f})")
    print(f"  结束位置: ({path[-1][0]:.6f}, {path[-1][1]:.6f})")
    print(f"  距离最优解: 起始 = {np.sqrt((path[0][0]-2)**2 + (path[0][1]-1)**2):.6f}, "
          f"结束 = {np.sqrt((path[-1][0]-2)**2 + (path[-1][1]-1)**2):.6f}")
    
    return path, losses, gradients

# 可视化函数
def visualize_sgd(lr=0.1, num_steps=50, show_animation=True):
    """
    可视化 SGD 优化过程
    
    Args:
        lr: 学习率
        num_steps: 优化步数
        show_animation: 是否显示动画
    """
    # 生成损失函数曲面
    X, Y, Z = generate_loss_surface()
    
    # 运行 SGD 优化
    path, losses = sgd_optimization(lr, num_steps)
    
    # 创建图形
    fig = plt.figure(figsize=(16, 6))
    
    # 子图1: 损失函数曲面和优化路径
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot_surface(X, Y, Z, alpha=0.3, cmap='viridis')
    ax1.contour(X, Y, Z, levels=20, alpha=0.5, offset=0)
    
    # 绘制优化路径
    path_x = [p[0] for p in path]
    path_y = [p[1] for p in path]
    path_z = [(p[0]-2)**2 + (p[1]-1)**2 + 1 for p in path]
    
    ax1.plot(path_x, path_y, path_z, 'r-o', markersize=4, linewidth=2, label='SGD Path')
    ax1.scatter([path_x[0]], [path_y[0]], [path_z[0]], color='green', s=100, label='Start', zorder=5)
    ax1.scatter([path_x[-1]], [path_y[-1]], [path_z[-1]], color='red', s=100, label='End', zorder=5)
    ax1.scatter([2], [1], [1], color='blue', s=100, marker='*', label='Optimum', zorder=5)
    
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Loss')
    ax1.set_title(f'SGD Optimization Path (LR={lr:.3f})')
    ax1.legend()
    
    # 子图2: 损失曲线
    ax2 = fig.add_subplot(122)
    ax2.plot(losses, 'b-', linewidth=2, label=f'Loss (LR={lr:.3f})')
    ax2.axhline(y=1.0, color='r', linestyle='--', label='Optimal Loss')
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Loss')
    ax2.set_title('Loss Convergence')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 打印统计信息
    print(f"\n学习率: {lr:.4f}")
    print(f"起始点: ({path[0][0]:.4f}, {path[0][1]:.4f}), 损失: {losses[0]:.4f}")
    print(f"结束点: ({path[-1][0]:.4f}, {path[-1][1]:.4f}), 损失: {losses[-1]:.4f}")
    print(f"最优解: (2.0000, 1.0000), 损失: 1.0000")
    print(f"收敛情况: {'✓ 已收敛' if losses[-1] < 1.1 else '✗ 未收敛'}")

# 创建交互式 widget
def create_interactive_widget():
    """创建交互式 widget 来控制学习率"""
    
    # 创建滑块
    lr_slider = widgets.FloatLogSlider(
        value=0.1,
        base=10,
        min=-3,  # 0.001
        max=0,   # 1.0
        step=0.1,
        description='学习率 (LR):',
        style={'description_width': 'initial'},
        layout=widgets.Layout(width='500px')
    )
    
    steps_slider = widgets.IntSlider(
        value=50,
        min=10,
        max=200,
        step=10,
        description='优化步数:',
        style={'description_width': 'initial'},
        layout=widgets.Layout(width='500px')
    )
    
    # 创建按钮
    update_button = widgets.Button(
        description='更新可视化',
        button_style='info',
        layout=widgets.Layout(width='200px')
    )
    
    # 输出区域
    output = widgets.Output()
    
    def on_button_click(b):
        with output:
            clear_output(wait=True)
            visualize_sgd(lr_slider.value, steps_slider.value)
    
    def on_slider_change(change):
        with output:
            clear_output(wait=True)
            visualize_sgd(lr_slider.value, steps_slider.value)
    
    # 绑定事件
    update_button.on_click(on_button_click)
    lr_slider.observe(on_slider_change, names='value')
    steps_slider.observe(on_slider_change, names='value')
    
    # 初始可视化
    with output:
        visualize_sgd(lr_slider.value, steps_slider.value)
    
    # 布局
    controls = widgets.VBox([
        widgets.HTML("<h3>学习率对 SGD 的影响 - 交互式可视化</h3>"),
        lr_slider,
        steps_slider,
        update_button,
        output
    ])
    
    return controls

# 对比不同学习率的效果
def compare_learning_rates(learning_rates=[0.001, 0.01, 0.1, 0.5, 1.0], num_steps=50):
    """
    对比不同学习率的效果
    
    Args:
        learning_rates: 要对比的学习率列表
        num_steps: 优化步数
    """
    fig = plt.figure(figsize=(5*len(learning_rates), 10))
    
    X, Y, Z = generate_loss_surface()
    
    for idx, lr in enumerate(learning_rates):
        path, losses = sgd_optimization(lr, num_steps)
        
        path_x = [p[0] for p in path]
        path_y = [p[1] for p in path]
        path_z = [(p[0]-2)**2 + (p[1]-1)**2 + 1 for p in path]
        
        # 上排：3D 路径图
        ax1 = fig.add_subplot(2, len(learning_rates), idx + 1, projection='3d')
        ax1.plot_surface(X, Y, Z, alpha=0.2, cmap='viridis')
        ax1.plot(path_x, path_y, path_z, 'r-o', markersize=3, linewidth=1.5)
        ax1.scatter([2], [1], [1], color='blue', s=100, marker='*')
        ax1.set_title(f'LR={lr:.3f}\n终点: ({path_x[-1]:.2f}, {path_y[-1]:.2f})')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Loss')
        
        # 下排：损失曲线
        ax2 = fig.add_subplot(2, len(learning_rates), len(learning_rates) + idx + 1)
        ax2.plot(losses, 'b-', linewidth=2)
        ax2.axhline(y=1.0, color='r', linestyle='--', alpha=0.5)
        ax2.set_title(f'Loss Convergence')
        ax2.set_xlabel('Step')
        ax2.set_ylabel('Loss')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, max(losses) * 1.1])
    
    plt.tight_layout()
    plt.show()
    
    # 打印对比结果
    print("\n" + "="*60)
    print("不同学习率对比结果:")
    print("="*60)
    for lr in learning_rates:
        path, losses = sgd_optimization(lr, num_steps)
        final_loss = losses[-1]
        distance = np.sqrt((path[-1][0] - 2)**2 + (path[-1][1] - 1)**2)
        status = "✓ 收敛" if final_loss < 1.1 else "✗ 未收敛"
        print(f"LR={lr:.4f}: 最终损失={final_loss:.4f}, 距离最优解={distance:.4f}, {status}")

# 主函数：在 Jupyter Notebook 中使用
if __name__ == "__main__":
    print("""
    ============================================================
    学习率对 SGD 的影响 - 交互式可视化工具
    ============================================================
    
    使用方法（在 Jupyter Notebook 中）:
    
    1. 交互式可视化（推荐）:
       from sgd_learning_rate_visualization import create_interactive_widget
       widget = create_interactive_widget()
       display(widget)
    
    2. 对比不同学习率:
       from sgd_learning_rate_visualization import compare_learning_rates
       compare_learning_rates(learning_rates=[0.001, 0.01, 0.1, 0.5, 1.0])
    
    3. 单个学习率可视化:
       from sgd_learning_rate_visualization import visualize_sgd
       visualize_sgd(lr=0.1, num_steps=50)
    
    ============================================================
    """)
    
    # 如果不在 Jupyter 中，直接运行对比示例
    try:
        from IPython import get_ipython
        if get_ipython() is None:
            # 不在 Jupyter 中，运行对比示例
            compare_learning_rates(learning_rates=[0.001, 0.01, 0.1, 0.5, 1.0], num_steps=50)
    except ImportError:
        # 没有 IPython，运行对比示例
        compare_learning_rates(learning_rates=[0.001, 0.01, 0.1, 0.5, 1.0], num_steps=50)


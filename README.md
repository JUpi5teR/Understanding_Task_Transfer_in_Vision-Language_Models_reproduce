# Task Transfer in Vision Models

基于论文 *Understanding Task Transfer in Vision-Language Models* (arXiv: 2511.18787) 
的视觉任务迁移学习实验项目。

## 环境要求

- Python 3.9+
- PyTorch
- TorchVision
- OpenCV (cv2)
- NumPy
- Pillow

## 项目结构

task_transfer/
├── data.py          # 合成数据生成(3个视觉任务)
├── models.py        # 模型定义
├── train.py         # 训练与评估
├── visualize.py     # OpenCV可视化
├── experiment.py    # 迁移学习实验
├── main.py          # 主入口
└── output/          # 输出目录

## 运行

python main.py

## 论文核心思路

该论文研究 VLM 在不同视觉任务间 finetune 时的迁移效果。
本项目用简化方式模拟：用 3 个合成视觉任务(形状分类/纹理分类/模式分类)，
训练小型 CNN，测量任务间的迁移效果，输出可视化结果。

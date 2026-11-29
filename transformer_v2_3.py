"""兼容原入口：缺少参数时训练，然后加载参数进行预测。

模型定义、训练和推理代码已拆分至 Transformer_Project 目录。
"""

from Transformer_Project.inference import main
from Transformer_Project.train import train


if __name__ == "__main__":
    train()
    main()

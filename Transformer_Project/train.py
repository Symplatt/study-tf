"""训练程序：仅在参数文件不存在时训练并保存。"""

from pathlib import Path

import torch
import torch.nn as nn

if __package__:
    from .model import BOS_ID, EOS_ID, MODEL_CONFIG, V, WEIGHTS_PATH, Transformer
else:
    from model import BOS_ID, EOS_ID, MODEL_CONFIG, V, WEIGHTS_PATH, Transformer


def train(num_epochs=100, weights_path=WEIGHTS_PATH):

    weights_path = Path(weights_path)

    if weights_path.is_file():
        print(f"参数文件已存在，跳过训练：{weights_path}")
        return weights_path

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA 不可用，请检查 NVIDIA 显卡驱动及 CUDA 版 PyTorch 是否已正确安装。"
        )

    torch.manual_seed(42)

    device = torch.device("cuda")
    print(f"current device:{device} ({torch.cuda.get_device_name(device)})")

    model = Transformer(**MODEL_CONFIG).to(device)

    # Encoder 输入 [B, N]
    source_token_ids = torch.tensor(
        [
            [1, 2, 3, 4],
            [4, 3, 2, 1],
            [1, 3, 5, 7],
            [2, 4, 6, 8],
            [9, 8, 7, 6],
            [3, 6, 9, 2],
            [5, 1, 4, 8],
            [7, 2, 5, 9],
        ],
        dtype=torch.long,
        device=device,
    )

    # 目标内容：将输入序列逆序
    target_content_ids = torch.flip(source_token_ids, dims=[1])

    B = source_token_ids.shape[0]

    bos = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)
    eos = torch.full((B, 1), EOS_ID, dtype=torch.long, device=device)

    # Decoder 输入 [B,M]
    decoder_input_ids = torch.cat([bos, target_content_ids], dim=-1)

    # 训练标签 [B, M]
    target_token_ids = torch.cat([target_content_ids, eos], dim=-1)

    # Loss Function
    loss_fn = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Training Loop
    # num_epochs 由调用参数指定

    # 训练
    model.train()

    for epoch in range(num_epochs):

        # 清空梯度
        optimizer.zero_grad()

        # 前向传播
        logits = model(source_token_ids, decoder_input_ids)

        # Loss
        loss = loss_fn(logits.reshape(-1, V), target_token_ids.reshape(-1))

        # 反向传播
        loss.backward()

        # 更新参数
        optimizer.step()

        # 打印 Loss
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1:3d} | " f"Loss: {loss.item():.4f}")

    # 保存参数
    torch.save(model.state_dict(), weights_path)
    return weights_path


if __name__ == "__main__":
    train()

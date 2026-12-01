"""训练程序：仅在参数文件不存在时训练并保存。"""

from pathlib import Path
from time import perf_counter

# 直接运行脚本时，将 PyTorch 导入和 CUDA 初始化的等待也计入总耗时。
PROGRAM_START_TIME = perf_counter()

import torch
import torch.nn as nn

if __package__:
    from .model import BOS_ID, EOS_ID, MODEL_CONFIG, V, WEIGHTS_PATH, Transformer
else:
    from model import BOS_ID, EOS_ID, MODEL_CONFIG, V, WEIGHTS_PATH, Transformer

NUM_SAMPLES = 5000
SEQUENCE_LENGTH = 4
BATCH_SIZE = 64


def train(num_epochs=100, weights_path=WEIGHTS_PATH, *, start_time=None):
    run_start_time = perf_counter() if start_time is None else start_time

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
    print(f"训练设备：{device} ({torch.cuda.get_device_name(device)})")

    # 生成 Encoder 输入序列
    source_token_ids = torch.randint(
        1, V - 2, (NUM_SAMPLES, SEQUENCE_LENGTH), dtype=torch.long, device=device
    )

    # 生成倒序目标
    target_content_ids = torch.flip(source_token_ids, dims=[1])
    num_samples = source_token_ids.size(0)

    # 为每条序列生成起始和结束标记
    bos_token_ids = torch.full(
        (num_samples, 1), BOS_ID, dtype=torch.long, device=device
    )
    eos_token_ids = torch.full(
        (num_samples, 1), EOS_ID, dtype=torch.long, device=device
    )

    # Decoder 输入
    decoder_input_ids = torch.cat((bos_token_ids, target_content_ids), dim=-1)

    # 训练标签
    target_token_ids = torch.cat((target_content_ids, eos_token_ids), dim=-1)

    # 初始化模型、损失函数和优化器
    model = Transformer(**MODEL_CONFIG).to(device)

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型总参数量：{total_params:,}")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 将模型切换到训练模式
    model.train()

    torch.cuda.synchronize(device)
    training_start_time = perf_counter()
    interval_start_time = training_end_time = training_start_time
    interval_first_epoch = 1

    for epoch in range(1, num_epochs + 1):
        # 打乱样本
        permutation = torch.randperm(num_samples, device=device)
        total_loss = 0.0

        # 按小批次训练，包含最后一个不足 BATCH_SIZE 的批次
        for start in range(0, num_samples, BATCH_SIZE):
            batch_indices = permutation[start : start + BATCH_SIZE]
            source_batch = source_token_ids[batch_indices]
            decoder_batch = decoder_input_ids[batch_indices]
            target_batch = target_token_ids[batch_indices]

            # 清空梯度
            optimizer.zero_grad()

            # 前向传播
            logits = model(source_batch, decoder_batch)

            # 计算损失
            loss = loss_fn(logits.reshape(-1, V), target_batch.reshape(-1))

            # 反向传播
            loss.backward()

            # 更新参数
            optimizer.step()

            total_loss += loss.item() * source_batch.size(0)

        if epoch % 10 == 0 or epoch == num_epochs:
            average_loss = total_loss / num_samples
            torch.cuda.synchronize(device)
            training_end_time = perf_counter()

            print(
                f"Epoch {epoch:3d} | Loss: {average_loss:.4f} | "
                f"第 {interval_first_epoch}～{epoch} 轮耗时："
                f"{training_end_time - interval_start_time:.2f} 秒",
                flush=True,
            )

            interval_start_time = training_end_time
            interval_first_epoch = epoch + 1

    # 保存参数
    torch.save(model.state_dict(), weights_path)

    torch.cuda.synchronize(device)
    run_elapsed_seconds = perf_counter() - run_start_time

    print(f"训练总耗时：{training_end_time - training_start_time:.2f} 秒")
    print(f"运行总耗时：{run_elapsed_seconds:.2f} 秒")

    return weights_path


if __name__ == "__main__":
    train(start_time=PROGRAM_START_TIME)

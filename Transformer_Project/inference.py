"""加载已训练参数并进行推理。"""

from pathlib import Path

import torch

if __package__:
    from .model import BOS_ID, EOS_ID, MODEL_CONFIG, WEIGHTS_PATH, Transformer
else:
    from model import BOS_ID, EOS_ID, MODEL_CONFIG, WEIGHTS_PATH, Transformer


def load_model(weights_path=WEIGHTS_PATH, device=None):
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"参数文件不存在：{weights_path}，请先运行 train.py")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = Transformer(**MODEL_CONFIG).to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict(model, source_ids):
    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():  # 实际预测时不计算梯度

        # 构造 Encoder 的输入，sorce_ids本身有一个中括号，这里又有一个，所以shape是 [1, N]
        source = torch.tensor([source_ids], dtype=torch.long, device=device)

        # Decoder 初始输入只有 BOS [1, 1]
        decoder_input = torch.tensor([[BOS_ID]], dtype=torch.long, device=device)

        # 自回归生成
        for _ in range(len(source_ids) + 1):
            logits = model(source, decoder_input)
            next_token = logits[:, -1, :].argmax(
                dim=-1, keepdim=True
            )  # [B,M,D] → [B,D] → [B,1]
            if (next_token).item() == EOS_ID:
                break
            decoder_input = torch.cat([decoder_input, next_token], dim=-1)

        return decoder_input[0, 1:].tolist()


def main():
    model = load_model()
    test_input = [1, 2, 4, 5]
    result = predict(model, test_input)
    print("输入:", test_input)
    print("期望:", test_input[::-1])
    print("预测:", result)


if __name__ == "__main__":
    main()

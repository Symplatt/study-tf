"""加载已训练参数并进行推理。"""

from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch

if __package__:
    from .model import BOS_ID, EOS_ID, MODEL_CONFIG, V, WEIGHTS_PATH, Transformer
else:
    from model import BOS_ID, EOS_ID, MODEL_CONFIG, V, WEIGHTS_PATH, Transformer

NUM_TEST_SAMPLES = 1000
SEQUENCE_LENGTH = 4
BATCH_SIZE = 64
RESULTS_PATH = Path(__file__).resolve().with_name("test_results.txt")


def load_model(weights_path=WEIGHTS_PATH, device=None):
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"参数文件不存在：{weights_path}，请先运行 train.py")

    # 优先使用指定设备；未指定时，有 CUDA 则使用 GPU，否则使用 CPU。
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = Transformer(**MODEL_CONFIG).to(device)

    # 将保存的参数加载到模型
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    # 切换到评估模式
    model.eval()

    return model


@torch.inference_mode()
def predict_batch(model, source_ids):
    """对一批等长序列做贪心解码，每条预测在自己的 EOS 处结束。"""
    device = next(model.parameters()).device
    model.eval()

    source = torch.as_tensor(source_ids, dtype=torch.long, device=device)
    batch_size, length = source.shape
    decoder_input = source.new_full((batch_size, 1), BOS_ID)

    # 额外生成一步，以检查模型能否在倒序序列末尾输出 EOS。
    for _ in range(length + 1):
        logits = model(source, decoder_input)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        decoder_input = torch.cat([decoder_input, next_token], dim=1)

    predictions = []
    for tokens in decoder_input[:, 1:].tolist():
        if EOS_ID in tokens:
            tokens = tokens[:tokens.index(EOS_ID)]
        predictions.append(tokens)

    return predictions


def predict(model, source_ids):
    return predict_batch(model, torch.as_tensor(source_ids).unsqueeze(0))[0]


def main(weights_path=WEIGHTS_PATH):
    model = load_model(weights_path)

    started_at = datetime.now().astimezone()
    start_time = perf_counter()

    generator = torch.Generator()
    seed = generator.seed()
    inputs = torch.randint(1, V - 2, (NUM_TEST_SAMPLES, SEQUENCE_LENGTH), generator=generator)

    correct = 0
    for batch in inputs.split(BATCH_SIZE):
        predictions = predict_batch(model, batch)
        expected = batch.flip(1).tolist()
        correct += sum(pred == target for pred, target in zip(predictions, expected))

    elapsed = perf_counter() - start_time

    report = (
        f"测试时间：{started_at.isoformat(sep=' ', timespec='seconds')}\n"
        f"整条序列准确率：{correct / NUM_TEST_SAMPLES:.2%}（{correct}/{NUM_TEST_SAMPLES}）\n"
        f"测试耗时：{elapsed:.2f} 秒\n"
        f"序列长度：{SEQUENCE_LENGTH}，取值范围：1～{V - 3}，随机种子：{seed}\n"
        f"设备：{next(model.parameters()).device}，模型参数：{Path(weights_path).name}\n"
    )

    with RESULTS_PATH.open("a", encoding="utf-8") as log:
        log.write(report + "\n")
    print(report, end="")


if __name__ == "__main__":
    main()

# diffRenderTest

PyTorchだけで実装した微分可能レンダラーです。三角形1枚のレンダリングを微分可能にして、目標画像に合うようにカメラパラメータを勾配降下で最適化します。

![最適化過程](visualize_outputs/optimization.gif)

## 必要なもの

- Python 3.14+
- [uv](https://docs.astral.sh/uv/)

## セットアップ

```bash
uv sync
```

## 実行

```bash
# 最適化の実行
uv run main.py

# 最適化過程の可視化（Lossカーブ・GIFアニメーション生成）
uv run main_visualize.py
```

`main_visualize.py` を実行すると `visualize_outputs/` 以下にLossカーブ（`loss.png`）と最適化アニメーション（`optimization.gif`）が出力されます。

## 仕組み

通常のラスタライズでは「ピクセルが三角形の内側か外側か」を0/1で判定しますが、これは不連続なので微分できません。この判定をsigmoid関数で滑らかに近似することで、レンダリングパイプライン全体を微分可能にしています。

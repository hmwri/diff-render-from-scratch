# PyTorchで微分可能レンダリングをフルスクラッチで書いてみた

## 微分可能レンダリングって何

NeRFや3D Gaussian Splattingが流行って「微分可能レンダリング」という言葉をよく見るようになりましたが、実際のところ何をどう微分しているのかはライブラリを使っているだけだとわかりにくいです。自分で書いてみるのが一番早いだろうということで、**PyTorchだけで200行以下の微分可能レンダラーをフルスクラッチで実装**してみました。PyTorch3DもnvdiffrastもMitsuba 3も使いません。

普通のレンダリングパイプラインは「シーン → 画像」の一方通行で、カメラや頂点を微小に動かしたとき画像がどう変わるか（＝勾配）は取れません。微分可能レンダリングはこのパイプラインを微分可能な関数として組み、出力画像からシーンパラメータへ勾配を逆伝播できるようにします。

```mermaid
graph TD
    subgraph 普通のレンダリング
        A1[シーンパラメータ] -->|順伝播| B1[レンダラー] --> C1[画像]
    end

    subgraph 微分可能レンダリング
        A2[シーンパラメータ] -->|順伝播| B2[レンダラー] --> C2[画像]
        A2 ~~~ C2
        C2 -.->|"∂Loss/∂θ（逆伝播）"| A2
    end
```

これができると、目標画像に合うようにカメラの位置や向きを最適化したり、メッシュの頂点位置を復元したり、テクスチャを推定したり、ニューラルネットワークと組み合わせた3D表現の学習（NeRFとか）ができるようになります。

## やること

今回やるのは一番シンプルなケースです。

1. 3D空間に三角形を1つ置く
2. カメラで透視投影してレンダリングする
3. あらかじめ用意した目標画像との差分をロスにして、カメラの向きを勾配降下で最適化する

目標画像はこれです。黒背景に白い三角形が描かれた500×500のグレースケール画像になっています。

![目標画像](objective.jpg)

初期状態ではカメラの向きがずれているので三角形の見え方が違いますが、最適化を回すことで目標に近づいていきます。実際に回した結果がこちらです。

![最適化過程のアニメーション](visualize_outputs/optimization.gif)

## カメラの定義

まず3Dシーンを2D画像に射影するカメラを作ります。

```python
class Camera:
    def __init__(self, pos, vec, up) -> None:
        self.pos = pos
        self.vec = vec
        self.up = up

        # カメラ座標系の基底ベクトルを計算
        f = F.normalize(self.vec, dim=-1)           # 前方向（正規化）
        r = torch.cross(f, self.up, dim=-1)         # 右方向
        r = F.normalize(r, dim=-1)
        u = torch.cross(r, f, dim=0)                # 上方向
        u = F.normalize(u, dim=0)

        self.R = torch.stack([r, u, f])              # 回転行列
```

カメラは位置（pos）、視線方向（vec）、上方向（up）の3ベクトルで定義します。外積で右方向・上方向を求めて正規直交基底を作り、回転行列 `R` にまとめています。

射影処理は以下のようになっています。

```python
def project(self, points, f=0.8):
    camera_cord = (self.R @ (points - self.pos).T).T
    projected = camera_cord / camera_cord[:, 2:3]
    return projected * f
```

ワールド座標をカメラ座標系に変換して、z座標で割って透視投影し、焦点距離 `f` でスケーリングしています。`F.normalize` も `torch.cross` もPyTorchの演算なので、`vec` や `up` に `requires_grad=True` をつけておけば勾配は自動で流れます。

## レンダラーの定義

次に、射影した三角形をラスタライズするレンダラーを実装します。

```python
class Renderer:
    def render(self, diff=False):
        triangle = self.camera.project(self.points)

        xs = (torch.arange(width) - width / 2) / width
        ys = (torch.arange(height) - height / 2) / height
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        samples = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)

        pixels = self.is_in(samples, triangle[0:1], triangle[1:2], triangle[2:3], diff)
        return pixels
```

やっていることは単純で、三角形の頂点をカメラで射影して2D座標にし、画像の各ピクセルに対応するサンプル点を生成して、それが三角形の内側にあるかを判定しています。

## sigmoidで内外判定を微分可能にする

ここが今回の実装の核心になります。

普通のラスタライズでは「ピクセルが三角形の内側か外側か」は0/1のハード判定ですが、これは不連続なので微分できません。

```python
# ハード判定（微分不可）
if not diff:
    return (s1 >= 0) & (s2 >= 0) & (s3 >= 0)
```

微分可能にするために、この判定をsigmoid関数で滑らかに近似します。

```python
# sigmoid で境界をぼかす
prob1 = torch.sigmoid(sharpness * s1)
prob2 = torch.sigmoid(sharpness * s2)
prob3 = torch.sigmoid(sharpness * s3)
return prob1 * prob2 * prob3
```

`s1`, `s2`, `s3` は三角形の各辺からの符号付き距離で、各辺のベクトルとサンプル点へのベクトルの2D外積から求めています。

```python
def cross2d(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

s1 = orientation * cross2d(ab, ap) / ab.norm(dim=-1).clamp_min(1e-8)
```

- 三角形の内側 → `s1, s2, s3` が全部正 → sigmoid出力 ≈ 1 → 白になる
- 三角形の外側 → どれかが負 → sigmoid出力 ≈ 0 → 黒になる
- 辺の近く → sigmoidの滑らかな遷移で連続的に値が変わる

`sharpness`（今回は100）は境界の鋭さを制御しています。大きくするとハード判定に近づきますが勾配が消えやすくなり、小さくするとぼやけますが勾配が広い範囲で伝わります。このトレードオフは微分可能レンダリング全般に共通する話です。

## 最適化ループ

レンダリング結果と目標画像を比較して、勾配降下でカメラパラメータを更新していきます。

```python
camera_vec = torch.tensor([0.3, 0, 1], dtype=torch.float, requires_grad=True)
camera_up = torch.tensor([0, 1, 0], dtype=torch.float, requires_grad=True)

for i in range(5000):
    if camera_vec.grad is not None:
        camera_vec.grad.zero_()
        camera_up.grad.zero_()

    camera = Camera(camera_pos, camera_vec, camera_up)
    renderer = Renderer(camera, points, width, height)
    img = renderer.render(diff=True).reshape(height, width)

    loss = torch.mean((target_img - img) ** 2)
    loss.backward()

    with torch.no_grad():
        camera_vec -= lr * camera_vec.grad
        camera_up -= lr * camera_up.grad
```

毎イテレーション、現在のカメラパラメータでレンダリングして、目標画像とのMSEを計算して、`loss.backward()` で勾配を逆伝播して、勾配方向にパラメータを更新する、というループです。

ポイントは、以下の一連の計算が全部PyTorchのテンソル演算で書かれているので、`loss.backward()` 一発でカメラパラメータの勾配まで届くということです。

```mermaid
graph LR
    A[camera_vec] --> B[回転行列 R]
    B --> C[頂点の射影]
    C --> D[sigmoid 内外判定]
    D --> E[ピクセル値]
    E --> F[MSE Loss]
    F -->|"backward()"| A
```

オプティマイザは素の勾配降下法ですが、ちゃんと収束します。

## 実行結果

5000イテレーション回したLossカーブがこちらです。

![Lossカーブ](visualize_outputs/loss.png)

最初の数百イテレーションはLossがほぼ横ばいになっています。カメラの向きが大きくずれていて三角形がほとんど重なっていないので、勾配が弱いためです。300イテレーションあたりから急激に下がり始めて、1000前後でほぼ収束しています。重なり始めると勾配が強く効いて一気にフィットしていく、という挙動が見て取れます。

## まとめ

微分可能にするためにやったことは突き詰めると一つだけで、**三角形の内外判定を、ステップ関数からsigmoidに置き換えた**ということです。ステップ関数の微分はほぼ全域で0なので勾配降下が使えませんが、sigmoidなら滑らかに0から1に遷移するので「辺を少し動かしたらピクセル値がどう変わるか」が勾配として取れます。あとはPyTorchの自動微分に任せるだけです。

ここから発展させるなら、三角形の頂点位置も最適化対象にする（形状復元）、複数三角形を扱う（メッシュ）、カラーやテクスチャの対応、あたりが自然な方向です。既存ライブラリはこのへんを高速かつ堅牢にやってくれますが、一回ゼロから書いてみると「何を微分可能にしているのか」「なぜsigmoidなのか」がわかるようになります。

全コード200行以下、PyTorchだけで動くので、興味があれば手元で動かしてみてください。

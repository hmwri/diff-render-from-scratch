from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import torch
import torch.nn.functional as F


class Camera:
    def __init__(self, pos, vec, up) -> None:
        self.pos = pos
        self.vec = vec
        self.up = up

        # カメラ座標系の基底ベクトルを計算
        camera_vec = self.vec
        f = F.normalize(camera_vec, dim=-1)
        world_up = self.up
        r = torch.cross(f, world_up, dim=-1)
        r = F.normalize(r, dim=-1)

        u = torch.cross(r, f, dim=0)
        u = F.normalize(u, dim=0)

        self.R = torch.stack([r, u, f])

    def project(self, points, f=0.8):
        # 3D座標をカメラ座標系へ変換
        camera_cord = (self.R @ (points - self.pos).T).T
        # zで割って透視投影
        projected = camera_cord / camera_cord[:, 2:3]
        return projected * f


class Renderer:
    def __init__(self, camera: Camera, points: torch.Tensor, width, height) -> None:
        self.camera = camera
        self.width = width
        self.height = height
        self.points = points

    def render(self, diff=False):
        # 三角形の頂点を画像平面へ投影
        triangle = self.camera.project(self.points)
        width = 500
        height = 500
        # 画像平面上のサンプル点を作成
        xs = (torch.arange(width) - width / 2) / width
        ys = (torch.arange(height) - height / 2) / height

        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        zz = torch.zeros([height, width])
        samples = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)

        # 各サンプル点が三角形の内側か判定
        pixels = self.is_in(samples, triangle[0:1], triangle[1:2], triangle[2:3], diff)
        return pixels

    def is_in(self, p, a, b, c, diff=True, sharpness=100):
        # 三角形の各辺ベクトルを計算
        ab = b - a
        bc = c - b
        ca = a - c

        # 各頂点からサンプル点へのベクトルを計算
        ap = p - a
        bp = p - b
        cp = p - c

        # 辺からの符号付き距離を計算
        orientation = torch.sign(cross2d(ab, c - a)).clamp_min(0) * 2 - 1
        s1 = orientation * cross2d(ab, ap) / ab.norm(dim=-1).clamp_min(1e-8)
        s2 = orientation * cross2d(bc, bp) / bc.norm(dim=-1).clamp_min(1e-8)
        s3 = orientation * cross2d(ca, cp) / ca.norm(dim=-1).clamp_min(1e-8)

        # 微分しない場合はハードな内外判定
        if not diff:
            return (s1 >= 0) & (s2 >= 0) & (s3 >= 0)

        # sigmoidで境界を滑らかにする
        prob1 = torch.sigmoid(sharpness * s1)
        prob2 = torch.sigmoid(sharpness * s2)
        prob3 = torch.sigmoid(sharpness * s3)
        return prob1 * prob2 * prob3


def cross2d(a, b):
    # 2次元ベクトルの外積
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def main():

    target_img = plt.imread("objective.jpg")
    gray = np.dot(target_img[..., :3], [0.2989, 0.5870, 0.1140])  # 輝度変換

    # 0 ~ 1 に正規化
    target_img = torch.tensor(gray / 255, dtype=torch.float)

    width = target_img.shape[1]
    height = target_img.shape[0]
    # 三角形の各頂点を定義
    points = torch.tensor(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
        ],
        dtype=torch.float,
    )

    # カメラの位置を定義
    camera_pos = torch.tensor([0, 1, -3], dtype=torch.float)

    # カメラの向きベクトルと上方向を定義（どちらも勾配計算を有効にする）
    camera_vec = torch.tensor([0.3, 0, 1], dtype=torch.float, requires_grad=True)
    camera_up = torch.tensor([0, 1, 0], dtype=torch.float, requires_grad=True)

    # イテレーション数を定義
    N = 5000

    # 学習率を定義
    lr = 0.1

    # 可視化用の履歴を保存
    frame_interval = 100
    losses = []
    loss_steps = []
    frames = []
    frame_steps = []

    for i in range(N):
        # 勾配をゼロに
        if camera_vec.grad is not None:
            camera_vec.grad.zero_()
            camera_up.grad.zero_()

        # カメラを定義
        camera = Camera(camera_pos, camera_vec, camera_up)
        renderer = Renderer(camera, points, width, height)
        pixels = renderer.render(diff=True)
        # 1次元のピクセル列を画像の形に戻す
        img = pixels.reshape(height, width)

        # 損失計算
        loss = torch.mean((target_img - img) ** 2)
        losses.append(loss.item())
        loss_steps.append(i)

        if i % frame_interval == 0:
            # 書き出し用はハードな内外判定でレンダリング
            hard_pixels = renderer.render(diff=False)
            hard_img = hard_pixels.reshape(height, width)
            frames.append(hard_img.detach().numpy().copy())
            frame_steps.append(i)

        # 誤差逆伝搬
        loss.backward()

        # 勾配に基づきパラメータを更新
        with torch.no_grad():
            camera_vec -= lr * camera_vec.grad
            camera_up -= lr * camera_up.grad

        if i % 100 == 0:
            # 学習状況を表示
            vec = camera_vec.detach().tolist()
            grad = camera_vec.grad.detach().tolist()
            print(
                f"[{i:04d}/{N}] "
                f"loss={loss.item():.8f} "
                f"camera_vec=({vec[0]:+.6f}, {vec[1]:+.6f}, {vec[2]:+.6f}) "
                f"grad=({grad[0]:+.6e}, {grad[1]:+.6e}, {grad[2]:+.6e})"
            )

    output_dir = Path("visualize_outputs")
    output_dir.mkdir(exist_ok=True)

    # lossグラフを保存
    loss_path = output_dir / "loss.png"
    fig_loss, ax_loss = plt.subplots()
    ax_loss.plot(loss_steps, losses)
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("iteration")
    ax_loss.set_ylabel("MSE")
    ax_loss.grid(True)
    fig_loss.tight_layout()
    fig_loss.savefig(loss_path, dpi=150)

    # 最適化過程のアニメーションを保存
    animation_path = output_dir / "optimization.gif"
    fig_anim, ax_anim = plt.subplots()
    image_view = ax_anim.imshow(frames[0], cmap="gray", origin="lower", vmin=0, vmax=1)
    ax_anim.set_title(f"iteration {frame_steps[0]}")
    fig_anim.colorbar(image_view, ax=ax_anim)

    def update_frame(frame_index):
        image_view.set_data(frames[frame_index])
        ax_anim.set_title(f"iteration {frame_steps[frame_index]}")
        return (image_view,)

    anim = FuncAnimation(
        fig_anim,
        update_frame,
        frames=len(frames),
        interval=100,
        blit=False,
    )
    anim.save(animation_path, writer=PillowWriter(fps=10))

    print(f"loss graph: {loss_path}")
    print(f"animation: {animation_path}")

    # lossグラフを表示
    plt.figure(fig_loss.number)
    plt.show()

    # 最適化過程のアニメーションを表示
    plt.figure(fig_anim.number)
    plt.show()

    # 最終的なレンダリング結果を表示
    plt.imshow(img.detach().numpy(), cmap="gray", origin="lower")
    plt.colorbar()
    plt.show()

    # 目標画像を表示
    plt.imshow(target_img, cmap="gray", origin="lower")
    plt.colorbar()
    plt.show()


if __name__ == "__main__":
    main()

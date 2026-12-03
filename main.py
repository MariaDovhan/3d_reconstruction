"""
3D-реконструкція об'єктів за стереопарою та дослідження впливу параметрів стереопари (база, ракурс) на якість результату
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


PLY_HEADER = '''ply
format ascii 1.0
element vertex %(vert_num)d
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
'''


def write_ply(fn: str, verts: np.ndarray, colors: np.ndarray) -> None:
    """Зберігає 3D-хмару точок у форматі PLY"""
    verts = verts.reshape(-1, 3)
    colors = colors.reshape(-1, 3)
    verts = np.hstack([verts, colors])
    with open(fn, 'wb') as f:
        f.write((PLY_HEADER % dict(vert_num=len(verts))).encode('utf-8'))
        np.savetxt(f, verts, fmt='%f %f %f %d %d %d ')


def build_q_matrix(width: int, height: int, focal_length: float, baseline: float) -> np.ndarray:
    """Формує матрицю перспективної репроекції Q: X вправо, Y вгору, Z вперед"""
    return np.float32([
        [-1, 0, 0, 0.5 * width],
        [0, 1, 0, -0.5 * height],
        [0, 0, 0, -focal_length],
        [0, 0, -1.0 / baseline, 0],
    ])


def rectify_stereo_pair(img_l: np.ndarray, img_r: np.ndarray):
    """Виконує епіполярну ректифікацію невідкаліброваної стереопари через SIFT + RANSAC"""
    h, w = img_l.shape[:2]
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray_l, None)
    kp2, des2 = sift.detectAndCompute(gray_r, None)
    if des1 is None or des2 is None or len(kp1) < 15 or len(kp2) < 15:
        return img_l, img_r

    matches = cv2.BFMatcher().knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.7 * n.distance]
    if len(good) < 15:
        return img_l, img_r

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.5, 0.99)
    if F is None or mask is None or int(mask.sum()) < 12:
        return img_l, img_r

    inliers = mask.ravel() == 1
    ok, H1, H2 = cv2.stereoRectifyUncalibrated(pts1[inliers], pts2[inliers], F, (w, h))
    if not ok:
        return img_l, img_r

    rect_l = cv2.warpPerspective(img_l, H1, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    rect_r = cv2.warpPerspective(img_r, H2, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return rect_l, rect_r


def compute_disparity(img_l: np.ndarray, img_r: np.ndarray, num_disp: int = 96) -> np.ndarray:
    """Обчислює карту диспаритету за допомогою StereoSGBM"""
    window_size = 5
    min_disp = -32
    stereo = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=9,
        P1=8 * 3 * window_size ** 2,
        P2=32 * 3 * window_size ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
    )
    disp = stereo.compute(img_l, img_r).astype(np.float32) / 16.0
    return disp


def reconstruct_3d(img_l: np.ndarray, disp: np.ndarray, focal_length: float, baseline: float):
    """Виконує репроекцію карти диспаритету в 3D-точки та повертає валідні точки, кольори та метрики"""
    h, w = img_l.shape[:2]
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    valid_raw = (disp > disp.min()) & (gray_l > 5)

    # Зсуваємо диспаритет у строго додатний діапазон
    if np.any(valid_raw):
        d_low = float(np.percentile(disp[valid_raw], 2))
        disp_pos = disp - d_low + 40.0
    else:
        disp_pos = disp

    Q = build_q_matrix(w, h, focal_length, baseline)
    points = cv2.reprojectImageTo3D(disp_pos, Q)
    colors = cv2.cvtColor(img_l, cv2.COLOR_BGR2RGB)

    mask = valid_raw & (disp_pos > 10.0) & np.isfinite(points[:, :, 2])
    out_points = points[mask]
    out_colors = colors[mask]

    valid_ratio = float(np.sum(mask)) / float(h * w) * 100.0
    valid_disp = disp[mask]
    mean_disp = float(np.mean(valid_disp)) if len(valid_disp) > 0 else 0.0
    z_vals = np.abs(out_points[:, 2])
    z_std = float(np.std(z_vals)) if len(z_vals) > 0 else 0.0
    z_mean = float(np.mean(z_vals)) if len(z_vals) > 0 else 0.0

    metrics = {
        'valid_points': int(np.sum(mask)),
        'valid_ratio_pct': valid_ratio,
        'mean_disp_px': mean_disp,
        'z_mean': z_mean,
        'z_std': z_std,
    }
    return out_points, out_colors, metrics


def simulate_angle_warp(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Моделює зміну кутового ракурсу правого каналу за допомогою перспективного перетворення"""
    if abs(angle_deg) < 1e-6:
        return img.copy()
    h, w = img.shape[:2]
    rad = np.deg2rad(angle_deg)
    # Проективний зсув по горизонталі для імітації повороту камери навколо вертикальної осі
    shift = np.sin(rad) * w * 0.15
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [shift * 0.3, shift * 0.15],
        [w - shift * 0.3, -shift * 0.15],
        [w - shift * 0.3, h + shift * 0.15],
        [shift * 0.3, h - shift * 0.15],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def main():
    os.makedirs('output', exist_ok=True)

    img_l_raw = cv2.imread(os.path.join('data', 'cone1.jpg'))
    img_r_raw = cv2.imread(os.path.join('data', 'cone2.jpg'))
    if img_l_raw is None or img_r_raw is None:
        raise FileNotFoundError('Не знайдено data/cone1.jpg або data/cone2.jpg')

    # Приведення до однакового розміру та епіполярна ректифікація
    if img_l_raw.shape != img_r_raw.shape:
        img_r_raw = cv2.resize(img_r_raw, (img_l_raw.shape[1], img_l_raw.shape[0]))

    img_l_rect, img_r_rect = rectify_stereo_pair(img_l_raw, img_r_raw)
    img_l = cv2.pyrDown(img_l_rect)
    img_r = cv2.pyrDown(img_r_rect)
    h, w = img_l.shape[:2]
    focal_length = 0.8 * w
    nominal_baseline = 0.1  # умовні одиниці

    print(f'Розмір зображень: {w}x{h}, f={focal_length:.1f} px')

    # Базова 3D-реконструкція
    disp_base = compute_disparity(img_l, img_r)
    pts_base, cols_base, m_base = reconstruct_3d(img_l, disp_base, focal_length, nominal_baseline)
    write_ply(os.path.join('output', 'reconstruction.ply'), pts_base, cols_base)

    # Збереження карти диспаритету
    disp_vis = cv2.normalize(disp_base, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join('output', 'disparity_base.jpg'), disp_color)

    # Дослідження впливу бази стереопари
    baselines = [0.05, 0.10, 0.15, 0.20, 0.30]
    baseline_results = []
    print('\n--- Дослідження впливу бази стереопари (B) ---')
    for b in baselines:
        _, _, m = reconstruct_3d(img_l, disp_base, focal_length, b)
        baseline_results.append((b, m))
        print(
            f"B={b:.2f} м | Точок: {m['valid_points']} ({m['valid_ratio_pct']:.1f}%) | "
            f"Z_mean={m['z_mean']:.2f} | Z_std={m['z_std']:.2f}"
        )

    # Дослідження впливу кутового ракурсу
    angles = [0, 5, 10, 15, 20]
    angle_results = []
    print('\n--- Дослідження впливу кутового ракурсу (theta) ---')
    for ang in angles:
        img_r_warped = simulate_angle_warp(img_r, ang)
        disp_ang = compute_disparity(img_l, img_r_warped)
        _, _, m = reconstruct_3d(img_l, disp_ang, focal_length, nominal_baseline)
        angle_results.append((ang, m))
        print(
            f"Кут={ang:2d}° | Точок: {m['valid_points']} ({m['valid_ratio_pct']:.1f}%) | "
            f"Mean disp={m['mean_disp_px']:.2f} px | Z_std={m['z_std']:.2f}"
        )

    # Графік результатів дослідження
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    b_vals = [r[0] for r in baseline_results]
    z_means = [r[1]['z_mean'] for r in baseline_results]
    z_stds = [r[1]['z_std'] for r in baseline_results]
    axes[0].plot(b_vals, z_means, marker='o', label='Середня глибина |Z|')
    axes[0].plot(b_vals, z_stds, marker='s', label='Розкид глибини (std Z)')
    axes[0].set_title('Вплив бази стереопари (B) на глибину')
    axes[0].set_xlabel('База B (умов. м)')
    axes[0].set_ylabel('Значення глибини')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    ang_vals = [r[0] for r in angle_results]
    valid_pcts = [r[1]['valid_ratio_pct'] for r in angle_results]
    axes[1].plot(ang_vals, valid_pcts, marker='o', color='tab:orange')
    axes[1].set_title('Вплив кутового ракурсу на повноту реконструкції')
    axes[1].set_xlabel('Додатковий кут ракурсу (°)')
    axes[1].set_ylabel('Валідні 3D-точки (%)')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join('output', 'parameter_study.jpg'), dpi=150)
    plt.close()

    show_3d_model(pts_base, cols_base)


def show_3d_model(points: np.ndarray, colors: np.ndarray, max_points: int = 40000) -> None:
    """Відкриває інтерактивне 3D-вікно з білим фоном, масштабуванням колесиком та центруванням на об'єкті."""
    if len(points) == 0:
        print('Немає валідних 3D-точок для відображення.')
        return

    # Відкидаємо викиди по глибині, щоб об'єкт не здавався занадто далеким
    z_low, z_high = np.percentile(points[:, 2], [5, 95])
    inliers = (points[:, 2] >= z_low) & (points[:, 2] <= z_high)
    pts = points[inliers]
    cols = colors[inliers]

    if len(pts) > max_points:
        idx = np.random.choice(len(pts), size=max_points, replace=False)
        pts = pts[idx]
        cols = cols[idx]
    cols = cols / 255.0

    fig = plt.figure(figsize=(9, 7), facecolor='white')
    ax = fig.add_subplot(111, projection='3d', facecolor='white')
    # Відображаємо (X, Z, Y), щоб об'єкт був орієнтований вертикально перед камерою
    ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1], c=cols, s=2.0, edgecolors='none', depthshade=False)
    ax.set_axis_off()

    # Центруємо камеру на об'єкті зі збереженням пропорцій
    x_min, x_max = np.percentile(pts[:, 0], [1, 99])
    y_min, y_max = np.percentile(pts[:, 2], [1, 99])
    z_min, z_max = np.percentile(pts[:, 1], [1, 99])
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_min, z_max)
    ax.set_box_aspect([
        max(x_max - x_min, 1e-3),
        max(y_max - y_min, 1e-3),
        max(z_max - z_min, 1e-3),
    ])
    ax.view_init(elev=10, azim=-90)

    def on_scroll(event):
        scale = 0.85 if event.button == 'up' else 1.15
        for getter, setter in [
            (ax.get_xlim, ax.set_xlim),
            (ax.get_ylim, ax.set_ylim),
            (ax.get_zlim, ax.set_zlim),
        ]:
            lo, hi = getter()
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * scale
            setter(mid - half, mid + half)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('scroll_event', on_scroll)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.show()


if __name__ == '__main__':
    main()

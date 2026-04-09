import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from datetime import datetime
from ultralytics.models.sam import SAM3SemanticPredictor
from io import BytesIO


# Parametros HSV otimizados (resultado do otimizar_hsv.py)
HSV_OPT = np.array([31, 71, 98, 82, 254, 254])


def parse_datetime(filename: str) -> datetime:
    stem = Path(filename).stem
    return datetime.strptime(stem, "%Y-%m-%d_%H-%M-%S")


def get_hsv_opt_mask(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array([HSV_OPT[0], HSV_OPT[1], HSV_OPT[2]]),
        np.array([HSV_OPT[3], HSV_OPT[4], HSV_OPT[5]]),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def get_sam3_mask(predictor: SAM3SemanticPredictor, image_path: str, img_shape: tuple[int, int]) -> np.ndarray:
    predictor.set_image(image_path)
    results = predictor(text=["lettuce"])
    r = results[0]
    if r.masks is None:
        return np.zeros(img_shape, dtype=np.uint8)
    masks = r.masks.data.cpu().numpy()
    combined = np.zeros(masks[0].shape, dtype=np.uint8)
    for m in masks:
        combined = np.maximum(combined, m.astype(np.uint8))
    if combined.shape != img_shape:
        combined = cv2.resize(combined, (img_shape[1], img_shape[0]), interpolation=cv2.INTER_NEAREST)
    return combined


def compute_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a > 0
    b = mask_b > 0
    intersection = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    if union == 0:
        return 0.0
    return intersection / union


def render_graph(dates: list[datetime], hsv_pixels: list[int], sam_pixels: list[int],
                 ious: list[float], frame_w: int, graph_h: int) -> np.ndarray:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(frame_w / 100, graph_h / 100), dpi=100)

    # Grafico esquerdo: pixels
    ax1.plot(dates, hsv_pixels, color="#27ae60", linewidth=1.5, label="HSV otimizado")
    ax1.plot(dates, sam_pixels, color="#c0392b", linewidth=1.5, label="SAM3")
    ax1.scatter([dates[-1]], [hsv_pixels[-1]], color="#27ae60", s=30, zorder=5)
    ax1.scatter([dates[-1]], [sam_pixels[-1]], color="#c0392b", s=30, zorder=5)
    ax1.set_xlim(dates[0], dates[0] + (dates[-1] - dates[0]) * 1.02) if len(dates) > 1 else None
    ax1.set_ylim(0, 800_000)
    ax1.set_ylabel("Pixels")
    ax1.set_title("Contagem de Pixels", fontsize=10)
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax1.xaxis.set_major_locator(mdates.DayLocator())

    # Grafico direito: IoU
    ax2.plot(dates, ious, color="#3498db", linewidth=1.5)
    ax2.scatter([dates[-1]], [ious[-1]], color="#3498db", s=30, zorder=5)
    if len(dates) > 1:
        ax2.set_xlim(dates[0], dates[0] + (dates[-1] - dates[0]) * 1.02)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("IoU")
    ax2.set_title(f"IoU com SAM3: {ious[-1]:.3f}", fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax2.xaxis.set_major_locator(mdates.DayLocator())

    plt.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="raw", dpi=100)
    plt.close(fig)
    buf.seek(0)
    img_arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    img_arr = img_arr.reshape(int(fig.bbox.bounds[3]), int(fig.bbox.bounds[2]), -1)
    img_bgr = cv2.cvtColor(img_arr, cv2.COLOR_RGBA2BGR)
    return cv2.resize(img_bgr, (frame_w, graph_h))


def main():
    img_dir = Path("Crescimento_1")
    files = sorted(img_dir.glob("*.jpg"))
    print(f"Total de imagens: {len(files)}")

    print("Carregando SAM3...")
    overrides = dict(
        conf=0.25, task="segment", mode="predict",
        model="sam3.pt", half=True, save=False, verbose=False,
    )
    predictor = SAM3SemanticPredictor(overrides=overrides)
    print("SAM3 carregado.")

    # Dimensoes
    sample = cv2.imread(str(files[0]))
    img_h, img_w = sample.shape[:2]
    thumb_w = 640
    scale = thumb_w / img_w
    thumb_h = int(img_h * scale)

    # Layout: [Original | HSV otim overlay | SAM3 overlay | Diff] (topo)
    #         [      Grafico pixels     |    Grafico IoU     ] (baixo)
    panel_w = thumb_w * 4
    graph_h = 280
    frame_h = thumb_h + graph_h
    frame_w = panel_w

    print(f"Video: {frame_w}x{frame_h} @ 10fps")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter("crescimento_hsv_otim_vs_sam3.mp4", fourcc, 10, (frame_w, frame_h))

    all_dates: list[datetime] = []
    all_hsv: list[int] = []
    all_sam: list[int] = []
    all_ious: list[float] = []

    for i, filepath in enumerate(files):
        dt = parse_datetime(filepath.name)
        image = cv2.imread(str(filepath))
        if image is None:
            continue

        hsv_mask = get_hsv_opt_mask(image)
        hsv_count = int(np.count_nonzero(hsv_mask))

        sam_mask = get_sam3_mask(predictor, str(filepath), image.shape[:2])
        sam_count = int(np.count_nonzero(sam_mask))

        iou = compute_iou(hsv_mask, sam_mask)

        all_dates.append(dt)
        all_hsv.append(hsv_count)
        all_sam.append(sam_count)
        all_ious.append(iou)

        # Thumbnails
        thumb_orig = cv2.resize(image, (thumb_w, thumb_h))
        hsv_mask_s = cv2.resize(hsv_mask, (thumb_w, thumb_h))
        sam_mask_s = cv2.resize(sam_mask, (thumb_w, thumb_h), interpolation=cv2.INTER_NEAREST)

        # HSV overlay verde
        hsv_vis = cv2.resize(image, (thumb_w, thumb_h))
        green = np.zeros_like(hsv_vis)
        green[:, :, 1] = 255
        hsv_vis[hsv_mask_s > 0] = cv2.addWeighted(hsv_vis, 0.4, green, 0.6, 0)[hsv_mask_s > 0]

        # SAM3 overlay vermelho
        sam_vis = cv2.resize(image, (thumb_w, thumb_h))
        red = np.zeros_like(sam_vis)
        red[:, :, 2] = 255
        sam_vis[sam_mask_s > 0] = cv2.addWeighted(sam_vis, 0.4, red, 0.6, 0)[sam_mask_s > 0]

        # Diff: verde=so HSV, vermelho=so SAM3, amarelo=ambos
        diff_vis = cv2.resize(image, (thumb_w, thumb_h))
        both = (hsv_mask_s > 0) & (sam_mask_s > 0)
        only_hsv = (hsv_mask_s > 0) & ~(sam_mask_s > 0)
        only_sam = ~(hsv_mask_s > 0) & (sam_mask_s > 0)

        overlay = np.zeros_like(diff_vis)
        overlay[both] = [0, 255, 255]       # amarelo (BGR) = concordam
        overlay[only_hsv] = [0, 255, 0]     # verde = so HSV
        overlay[only_sam] = [0, 0, 255]     # vermelho = so SAM3

        has_color = both | only_hsv | only_sam
        diff_vis[has_color] = cv2.addWeighted(diff_vis, 0.3, overlay, 0.7, 0)[has_color]

        # Textos
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(thumb_orig, f"Original - {dt.strftime('%d/%m %H:%M')}", (10, 30), font, 0.6, (255, 255, 255), 2)
        cv2.putText(hsv_vis, f"HSV otim - {hsv_count:,} px", (10, 30), font, 0.6, (255, 255, 255), 2)
        cv2.putText(sam_vis, f"SAM3 - {sam_count:,} px", (10, 30), font, 0.6, (255, 255, 255), 2)
        cv2.putText(diff_vis, f"Diff (IoU: {iou:.3f})", (10, 30), font, 0.6, (255, 255, 255), 2)
        # Legenda do diff
        cv2.putText(diff_vis, "amarelo=ambos  verde=so HSV  verm=so SAM3", (10, thumb_h - 15), font, 0.45, (255, 255, 255), 1)

        top_panel = np.hstack([thumb_orig, hsv_vis, sam_vis, diff_vis])

        graph_img = render_graph(all_dates, all_hsv, all_sam, all_ious, frame_w, graph_h)

        frame = np.vstack([top_panel, graph_img])
        out.write(frame)

        if (i + 1) % 50 == 0 or i == 0:
            print(f"  [{i+1}/{len(files)}] {filepath.name} -> HSV: {hsv_count:,}  SAM3: {sam_count:,}  IoU: {iou:.3f}")

    out.release()
    print(f"\nVideo salvo: crescimento_hsv_otim_vs_sam3.mp4 ({len(files)} frames)")

    # Converter para H.264
    try:
        import imageio_ffmpeg
        import subprocess
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ff, "-y", "-i", "crescimento_hsv_otim_vs_sam3.mp4",
             "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
             "crescimento_hsv_otim_vs_sam3_h264.mp4"],
            check=True, capture_output=True,
        )
        import os
        size_mb = os.path.getsize("crescimento_hsv_otim_vs_sam3_h264.mp4") / 1024 / 1024
        print(f"Video H.264: crescimento_hsv_otim_vs_sam3_h264.mp4 ({size_mb:.1f} MB)")
    except Exception as e:
        print(f"Conversao H.264 falhou: {e}")

    # Estatisticas
    print(f"\n--- Estatisticas ---")
    print(f"IoU medio: {np.mean(all_ious):.4f}")
    print(f"IoU min: {np.min(all_ious):.4f}  max: {np.max(all_ious):.4f}")
    print(f"Correlacao: {np.corrcoef(all_hsv, all_sam)[0,1]:.4f}")


if __name__ == "__main__":
    main()

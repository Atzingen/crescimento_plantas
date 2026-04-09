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


def parse_datetime(filename: str) -> datetime:
    stem = Path(filename).stem
    return datetime.strptime(stem, "%Y-%m-%d_%H-%M-%S")


def get_hsv_mask(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([20, 30, 60]), np.array([85, 255, 255]))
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


def render_graph(dates: list[datetime], hsv_pixels: list[int], sam_pixels: list[int],
                 current_idx: int, width: int, height: int) -> np.ndarray:
    """Renderiza o grafico de pixels acumulado ate o frame atual."""
    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)

    d = dates[:current_idx + 1]
    h = hsv_pixels[:current_idx + 1]
    s = sam_pixels[:current_idx + 1]

    ax.plot(d, h, color="#27ae60", linewidth=2, label="HSV Filter")
    ax.plot(d, s, color="#c0392b", linewidth=2, label="SAM3")

    # Ponto atual
    ax.scatter([d[-1]], [h[-1]], color="#27ae60", s=40, zorder=5)
    ax.scatter([d[-1]], [s[-1]], color="#c0392b", s=40, zorder=5)

    # Eixos fixos para nao pular
    all_vals = hsv_pixels + sam_pixels
    ax.set_xlim(dates[0], dates[-1])
    ax.set_ylim(0, max(all_vals) * 1.1)

    ax.set_ylabel("Pixels da planta")
    ax.set_title("Contagem de Pixels ao Longo do Tempo")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.xaxis.set_major_locator(mdates.DayLocator())

    plt.tight_layout()

    # Renderizar para numpy array
    buf = BytesIO()
    fig.savefig(buf, format="raw", dpi=100)
    plt.close(fig)
    buf.seek(0)
    img_arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    img_arr = img_arr.reshape(int(fig.bbox.bounds[3]), int(fig.bbox.bounds[2]), -1)
    # RGBA -> BGR
    img_bgr = cv2.cvtColor(img_arr, cv2.COLOR_RGBA2BGR)
    img_bgr = cv2.resize(img_bgr, (width, height))
    return img_bgr


def main():
    img_dir = Path("Crescimento_1")
    files = sorted(img_dir.glob("*.jpg"))
    print(f"Total de imagens: {len(files)}")

    # Carregar SAM3
    print("Carregando SAM3...")
    overrides = dict(
        conf=0.25, task="segment", mode="predict",
        model="sam3.pt", half=True, save=False, verbose=False,
    )
    predictor = SAM3SemanticPredictor(overrides=overrides)
    print("SAM3 carregado.")

    # Dimensoes do video
    # Layout: [Original | HSV mask | SAM3 mask] (topo)
    #         [         Grafico            ] (baixo)
    sample = cv2.imread(str(files[0]))
    img_h, img_w = sample.shape[:2]

    # Reduzir para caber no video
    scale = 640 / img_w
    thumb_w = 640
    thumb_h = int(img_h * scale)
    panel_w = thumb_w * 3  # 3 paineis lado a lado
    graph_h = 300
    frame_h = thumb_h + graph_h
    frame_w = panel_w

    print(f"Video: {frame_w}x{frame_h} @ 10fps")

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter("crescimento_alface.mp4", fourcc, 10, (frame_w, frame_h))

    # Processar todas as imagens
    all_dates: list[datetime] = []
    all_hsv: list[int] = []
    all_sam: list[int] = []

    for i, filepath in enumerate(files):
        dt = parse_datetime(filepath.name)
        image = cv2.imread(str(filepath))
        if image is None:
            continue

        # HSV
        hsv_mask = get_hsv_mask(image)
        hsv_count = int(np.count_nonzero(hsv_mask))

        # SAM3
        sam_mask = get_sam3_mask(predictor, str(filepath), image.shape[:2])
        sam_count = int(np.count_nonzero(sam_mask))

        all_dates.append(dt)
        all_hsv.append(hsv_count)
        all_sam.append(sam_count)

        # Criar thumbnails
        thumb_orig = cv2.resize(image, (thumb_w, thumb_h))

        # HSV colorido: verde onde detectou
        hsv_vis = cv2.resize(image, (thumb_w, thumb_h))
        hsv_mask_small = cv2.resize(hsv_mask, (thumb_w, thumb_h))
        green_overlay = np.zeros_like(hsv_vis)
        green_overlay[:, :, 1] = 255  # verde
        hsv_vis[hsv_mask_small > 0] = cv2.addWeighted(
            hsv_vis, 0.4, green_overlay, 0.6, 0
        )[hsv_mask_small > 0]

        # SAM3 colorido: vermelho onde detectou
        sam_vis = cv2.resize(image, (thumb_w, thumb_h))
        sam_mask_small = cv2.resize(sam_mask, (thumb_w, thumb_h), interpolation=cv2.INTER_NEAREST)
        red_overlay = np.zeros_like(sam_vis)
        red_overlay[:, :, 2] = 255  # vermelho
        sam_vis[sam_mask_small > 0] = cv2.addWeighted(
            sam_vis, 0.4, red_overlay, 0.6, 0
        )[sam_mask_small > 0]

        # Textos
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(thumb_orig, f"Original - {dt.strftime('%d/%m %H:%M')}", (10, 30), font, 0.7, (255, 255, 255), 2)
        cv2.putText(hsv_vis, f"HSV - {hsv_count:,} px", (10, 30), font, 0.7, (255, 255, 255), 2)
        cv2.putText(sam_vis, f"SAM3 - {sam_count:,} px", (10, 30), font, 0.7, (255, 255, 255), 2)

        # Montar painel superior
        top_panel = np.hstack([thumb_orig, hsv_vis, sam_vis])

        # Grafico inferior
        graph_img = render_graph(all_dates, all_hsv, all_sam, len(all_dates) - 1, frame_w, graph_h)

        # Frame final
        frame = np.vstack([top_panel, graph_img])
        out.write(frame)

        if (i + 1) % 50 == 0 or i == 0:
            print(f"  [{i+1}/{len(files)}] {filepath.name} -> HSV: {hsv_count:,}  SAM3: {sam_count:,}")

    out.release()
    print(f"\nVideo salvo: crescimento_alface.mp4 ({len(files)} frames)")


if __name__ == "__main__":
    main()

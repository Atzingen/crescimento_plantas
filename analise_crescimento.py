import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from datetime import datetime
from ultralytics.models.sam import SAM3SemanticPredictor


def parse_datetime(filename: str) -> datetime:
    """Extrai datetime do nome do arquivo: 2026-02-26_10-56-10.jpg"""
    stem = Path(filename).stem
    return datetime.strptime(stem, "%Y-%m-%d_%H-%M-%S")


def count_pixels_hsv(image: np.ndarray) -> int:
    """Metodo 1: Filtro HSV para detectar pixels verdes da alface."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_green = np.array([20, 30, 60])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return int(np.count_nonzero(mask))


def count_pixels_sam3(predictor: SAM3SemanticPredictor, image_path: str) -> tuple[int, np.ndarray | None]:
    """Metodo 2: SAM3 com text prompt 'lettuce' para segmentar a alface.
    Une todas as mascaras retornadas (SAM3 pode retornar multiplas instancias/folhas).
    Retorna (contagem_pixels, mascara_unificada)."""
    predictor.set_image(image_path)
    results = predictor(text=["lettuce"])

    r = results[0]
    if r.masks is None:
        return 0, None

    masks = r.masks.data.cpu().numpy()  # (N, H, W)
    if len(masks) == 0:
        return 0, None

    # Unir todas as mascaras (OR logico)
    combined = np.zeros(masks[0].shape, dtype=np.uint8)
    for m in masks:
        combined = np.maximum(combined, m.astype(np.uint8))

    pixel_count = int(np.count_nonzero(combined))
    return pixel_count, combined


def main():
    img_dir = Path("Crescimento_1")
    files = sorted(img_dir.glob("*.jpg"))
    print(f"Total de imagens: {len(files)}")

    # 1 imagem por hora
    seen_hours: set[str] = set()
    filtered_files: list[Path] = []
    for f in files:
        hour_key = f.stem[:13]
        if hour_key not in seen_hours:
            seen_hours.add(hour_key)
            filtered_files.append(f)

    print(f"Imagens selecionadas (1 por hora): {len(filtered_files)}")

    # Carregar SAM3
    print("Carregando SAM3...")
    overrides = dict(
        conf=0.25,
        task="segment",
        mode="predict",
        model="sam3.pt",
        half=True,
        save=False,
        verbose=False,
    )
    predictor = SAM3SemanticPredictor(overrides=overrides)
    print("SAM3 carregado.")

    dates: list[datetime] = []
    pixels_hsv: list[int] = []
    pixels_sam: list[int] = []

    for i, filepath in enumerate(filtered_files):
        dt = parse_datetime(filepath.name)
        image = cv2.imread(str(filepath))
        if image is None:
            continue

        hsv_count = count_pixels_hsv(image)
        sam_count, _ = count_pixels_sam3(predictor, str(filepath))

        dates.append(dt)
        pixels_hsv.append(hsv_count)
        pixels_sam.append(sam_count)

        if (i + 1) % 20 == 0 or i == 0:
            print(f"  [{i+1}/{len(filtered_files)}] {filepath.name} -> HSV: {hsv_count:,}  SAM3: {sam_count:,}")

    print(f"\nProcessamento concluido: {len(dates)} imagens")

    # --- Media movel ---
    def moving_average(data: list[int], window: int = 6) -> list[float]:
        arr = np.array(data, dtype=float)
        k = np.ones(window) / window
        return np.convolve(arr, k, mode="same").tolist()

    hsv_smooth = moving_average(pixels_hsv)
    sam_smooth = moving_average(pixels_sam)

    # --- Graficos ---
    fig, axes = plt.subplots(3, 1, figsize=(14, 13), gridspec_kw={"height_ratios": [3, 3, 2]})

    # Grafico 1: Dados brutos + media movel
    axes[0].scatter(dates, pixels_hsv, s=3, color="#2ecc71", alpha=0.3)
    axes[0].scatter(dates, pixels_sam, s=3, color="#e74c3c", alpha=0.3)
    axes[0].plot(dates, hsv_smooth, label="HSV Filter (media movel)", color="#27ae60", linewidth=2)
    axes[0].plot(dates, sam_smooth, label="SAM3 (media movel)", color="#c0392b", linewidth=2)
    axes[0].set_ylabel("Pixels da planta")
    axes[0].set_title("Crescimento da Alface - Contagem de Pixels ao Longo do Tempo")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, alpha=0.3)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))

    # Grafico 2: Apenas diurno (8h-18h)
    day_dates, day_hsv, day_sam = [], [], []
    for d, h, s in zip(dates, pixels_hsv, pixels_sam):
        if 8 <= d.hour <= 18:
            day_dates.append(d)
            day_hsv.append(h)
            day_sam.append(s)

    day_hsv_smooth = moving_average(day_hsv)
    day_sam_smooth = moving_average(day_sam)

    axes[1].plot(day_dates, day_hsv_smooth, label="HSV Filter (diurno)", color="#27ae60", linewidth=2)
    axes[1].plot(day_dates, day_sam_smooth, label="SAM3 (diurno)", color="#c0392b", linewidth=2)
    axes[1].set_ylabel("Pixels da planta")
    axes[1].set_title("Apenas Imagens Diurnas (8h-18h)")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, alpha=0.3)
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))

    # Grafico 3: Diferenca relativa
    diff_pct = []
    for h, s in zip(pixels_hsv, pixels_sam):
        avg = (h + s) / 2
        if avg > 0:
            diff_pct.append(abs(h - s) / avg * 100)
        else:
            diff_pct.append(0)

    axes[2].fill_between(dates, diff_pct, color="#3498db", alpha=0.3)
    axes[2].plot(dates, diff_pct, color="#3498db", linewidth=1)
    axes[2].set_ylabel("Diferenca relativa (%)")
    axes[2].set_xlabel("Data / Hora")
    axes[2].set_title("Diferenca Relativa entre HSV e SAM3")
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim(0, 200)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%Hh"))
        ax.xaxis.set_major_locator(mdates.DayLocator())

    plt.tight_layout()
    plt.savefig("crescimento_alface.png", dpi=150, bbox_inches="tight")
    print("Grafico salvo: crescimento_alface.png")

    # --- Estatisticas ---
    hsv_arr = np.array(pixels_hsv)
    sam_arr = np.array(pixels_sam)
    print("\n--- Estatisticas ---")
    print(f"HSV  -> media: {hsv_arr.mean():,.0f}  std: {hsv_arr.std():,.0f}  min: {hsv_arr.min():,}  max: {hsv_arr.max():,}")
    print(f"SAM3 -> media: {sam_arr.mean():,.0f}  std: {sam_arr.std():,.0f}  min: {sam_arr.min():,}  max: {sam_arr.max():,}")
    print(f"SAM3 zeros: {int(np.count_nonzero(sam_arr == 0))} de {len(sam_arr)} imagens")
    corr = np.corrcoef(hsv_arr, sam_arr)[0, 1]
    print(f"Correlacao HSV vs SAM3: {corr:.3f}")

    # --- Mascaras lado a lado ---
    sample_indices = [0, len(filtered_files) // 2, len(filtered_files) - 1]
    fig2, axes2 = plt.subplots(3, 3, figsize=(15, 12))

    for row, idx in enumerate(sample_indices):
        filepath = filtered_files[idx]
        image = cv2.imread(str(filepath))
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # HSV mask
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask_hsv = cv2.inRange(hsv, np.array([20, 30, 60]), np.array([85, 255, 255]))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_hsv = cv2.morphologyEx(mask_hsv, cv2.MORPH_OPEN, kernel)
        mask_hsv = cv2.morphologyEx(mask_hsv, cv2.MORPH_CLOSE, kernel)

        # SAM3 mask
        _, sam_mask = count_pixels_sam3(predictor, str(filepath))
        if sam_mask is None:
            sam_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        elif sam_mask.shape != image.shape[:2]:
            sam_mask = cv2.resize(sam_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

        dt = parse_datetime(filepath.name)
        label = dt.strftime("%d/%m %Hh")

        axes2[row, 0].imshow(rgb)
        axes2[row, 0].set_title(f"Original - {label}")
        axes2[row, 0].axis("off")

        axes2[row, 1].imshow(mask_hsv, cmap="Greens")
        axes2[row, 1].set_title(f"HSV - {pixels_hsv[idx]:,} px")
        axes2[row, 1].axis("off")

        axes2[row, 2].imshow(sam_mask, cmap="Reds")
        axes2[row, 2].set_title(f"SAM3 - {pixels_sam[idx]:,} px")
        axes2[row, 2].axis("off")

    plt.suptitle("Comparacao das Mascaras de Segmentacao", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("mascaras_comparacao.png", dpi=150, bbox_inches="tight")
    print("Grafico salvo: mascaras_comparacao.png")


if __name__ == "__main__":
    main()

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from datetime import datetime
from scipy.optimize import differential_evolution
from ultralytics.models.sam import SAM3SemanticPredictor


def parse_datetime(filename: str) -> datetime:
    stem = Path(filename).stem
    return datetime.strptime(stem, "%Y-%m-%d_%H-%M-%S")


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


def hsv_mask_from_params(image: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Gera mascara HSV a partir de 6 parametros [H_min, S_min, V_min, H_max, S_max, V_max]."""
    h_min, s_min, v_min, h_max, s_max, v_max = [int(p) for p in params]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([h_min, s_min, v_min]), np.array([h_max, s_max, v_max]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def compute_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Intersection over Union entre duas mascaras binarias."""
    a = mask_a > 0
    b = mask_b > 0
    intersection = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    if union == 0:
        return 0.0
    return intersection / union


def main():
    img_dir = Path("Crescimento_1")
    files = sorted(img_dir.glob("*.jpg"))

    # Amostrar ~30 imagens uniformemente (dia e noite, planta pequena e grande)
    n_samples = 30
    step = max(1, len(files) // n_samples)
    sample_files = files[::step][:n_samples]
    print(f"Amostras para otimizacao: {len(sample_files)} imagens")

    # Gerar ground truth SAM3
    print("Carregando SAM3 e gerando ground truth...")
    overrides = dict(
        conf=0.25, task="segment", mode="predict",
        model="sam3.pt", half=True, save=False, verbose=False,
    )
    predictor = SAM3SemanticPredictor(overrides=overrides)

    sample_images: list[np.ndarray] = []
    sam3_masks: list[np.ndarray] = []

    for i, f in enumerate(sample_files):
        img = cv2.imread(str(f))
        # Trabalhar em escala reduzida para acelerar otimizacao
        scale = 0.25
        img_small = cv2.resize(img, None, fx=scale, fy=scale)
        sample_images.append(img_small)

        sam_mask = get_sam3_mask(predictor, str(f), img.shape[:2])
        sam_mask_small = cv2.resize(sam_mask, (img_small.shape[1], img_small.shape[0]), interpolation=cv2.INTER_NEAREST)
        sam3_masks.append(sam_mask_small)

        if (i + 1) % 10 == 0:
            px = int(np.count_nonzero(sam_mask_small))
            print(f"  [{i+1}/{len(sample_files)}] {f.name} -> SAM3: {px:,} px")

    print("Ground truth pronto.\n")

    # Funcao objetivo: media do IoU negativo (minimizar = maximizar IoU)
    call_count = [0]

    def objective(params: np.ndarray) -> float:
        total_iou = 0.0
        for img, gt in zip(sample_images, sam3_masks):
            hsv_m = hsv_mask_from_params(img, params)
            total_iou += compute_iou(hsv_m, gt)
        mean_iou = total_iou / len(sample_images)

        call_count[0] += 1
        if call_count[0] % 200 == 0:
            print(f"  eval #{call_count[0]}: params=[{params[0]:.0f},{params[1]:.0f},{params[2]:.0f},{params[3]:.0f},{params[4]:.0f},{params[5]:.0f}] IoU={mean_iou:.4f}")

        return -mean_iou  # minimizar

    # Limites dos parametros HSV
    bounds = [
        (0, 50),      # H_min (verde comeca ~20-35)
        (0, 100),     # S_min
        (0, 150),     # V_min
        (50, 100),    # H_max (verde vai ate ~85)
        (100, 255),   # S_max
        (100, 255),   # V_max
    ]

    # HSV original para comparacao
    original_params = np.array([20, 30, 60, 85, 255, 255])
    original_iou = -objective(original_params)
    print(f"HSV original [20,30,60,85,255,255]: IoU = {original_iou:.4f}\n")

    # Otimizacao com Differential Evolution
    print("Iniciando otimizacao (Differential Evolution)...")
    result = differential_evolution(
        objective,
        bounds,
        maxiter=50,
        popsize=20,
        tol=1e-4,
        seed=42,
        disp=True,
    )

    best_params = result.x
    best_iou = -result.fun
    best_int = [int(p) for p in best_params]

    print(f"\n--- Resultado ---")
    print(f"HSV original:  [H:{20}-{85}, S:{30}-{255}, V:{60}-{255}]  IoU = {original_iou:.4f}")
    print(f"HSV otimizado: [H:{best_int[0]}-{best_int[3]}, S:{best_int[1]}-{best_int[4]}, V:{best_int[2]}-{best_int[5]}]  IoU = {best_iou:.4f}")
    print(f"Melhora: +{(best_iou - original_iou) * 100:.1f} pontos percentuais de IoU")

    # --- Agora processar TODAS as imagens com os 3 metodos ---
    print("\nProcessando todas as imagens com os 3 metodos...")

    # 1 por hora
    seen_hours: set[str] = set()
    filtered_files: list[Path] = []
    for f in files:
        hour_key = f.stem[:13]
        if hour_key not in seen_hours:
            seen_hours.add(hour_key)
            filtered_files.append(f)

    dates: list[datetime] = []
    px_original: list[int] = []
    px_optimized: list[int] = []
    px_sam3: list[int] = []

    for i, filepath in enumerate(filtered_files):
        dt = parse_datetime(filepath.name)
        image = cv2.imread(str(filepath))
        if image is None:
            continue

        # HSV original
        m_orig = hsv_mask_from_params(image, original_params)
        # HSV otimizado
        m_opt = hsv_mask_from_params(image, best_params)
        # SAM3
        sam_mask = get_sam3_mask(predictor, str(filepath), image.shape[:2])

        dates.append(dt)
        px_original.append(int(np.count_nonzero(m_orig)))
        px_optimized.append(int(np.count_nonzero(m_opt)))
        px_sam3.append(int(np.count_nonzero(sam_mask)))

        if (i + 1) % 20 == 0 or i == 0:
            print(f"  [{i+1}/{len(filtered_files)}] {filepath.name} -> Orig: {px_original[-1]:,}  Otim: {px_optimized[-1]:,}  SAM3: {px_sam3[-1]:,}")

    # --- Media movel ---
    def moving_average(data: list[int], window: int = 6) -> list[float]:
        arr = np.array(data, dtype=float)
        k = np.ones(window) / window
        return np.convolve(arr, k, mode="same").tolist()

    orig_smooth = moving_average(px_original)
    opt_smooth = moving_average(px_optimized)
    sam_smooth = moving_average(px_sam3)

    # --- Grafico comparativo ---
    fig, axes = plt.subplots(3, 1, figsize=(14, 13), gridspec_kw={"height_ratios": [3, 2, 2]})

    # Grafico 1: 3 curvas
    axes[0].plot(dates, orig_smooth, label=f"HSV original [H:{20}-{85}, S:{30}-{255}, V:{60}-{255}]", color="#95a5a6", linewidth=2, linestyle="--")
    axes[0].plot(dates, opt_smooth, label=f"HSV otimizado [H:{best_int[0]}-{best_int[3]}, S:{best_int[1]}-{best_int[4]}, V:{best_int[2]}-{best_int[5]}]", color="#27ae60", linewidth=2)
    axes[0].plot(dates, sam_smooth, label="SAM3 (ground truth)", color="#c0392b", linewidth=2)
    axes[0].set_ylabel("Pixels da planta")
    axes[0].set_title("Comparacao: HSV Original vs HSV Otimizado vs SAM3")
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))

    # Grafico 2: IoU por imagem (otimizado vs SAM3)
    ious_orig = []
    ious_opt = []
    for i, filepath in enumerate(filtered_files):
        image = cv2.imread(str(filepath))
        if image is None:
            continue
        sam_mask = get_sam3_mask(predictor, str(filepath), image.shape[:2])
        m_orig = hsv_mask_from_params(image, original_params)
        m_opt = hsv_mask_from_params(image, best_params)
        ious_orig.append(compute_iou(m_orig, sam_mask))
        ious_opt.append(compute_iou(m_opt, sam_mask))
        if (i + 1) % 40 == 0:
            print(f"  IoU [{i+1}/{len(filtered_files)}]")

    axes[1].plot(dates, ious_orig, label=f"HSV original (media IoU: {np.mean(ious_orig):.3f})", color="#95a5a6", linewidth=1.5, linestyle="--")
    axes[1].plot(dates, ious_opt, label=f"HSV otimizado (media IoU: {np.mean(ious_opt):.3f})", color="#27ae60", linewidth=1.5)
    axes[1].set_ylabel("IoU com SAM3")
    axes[1].set_title("Intersection over Union com Ground Truth (SAM3)")
    axes[1].legend(loc="lower right", fontsize=9)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 1)

    # Grafico 3: Diferenca de pixels (otimizado - SAM3)
    diff_opt = [o - s for o, s in zip(px_optimized, px_sam3)]
    diff_orig = [o - s for o, s in zip(px_original, px_sam3)]
    axes[2].axhline(y=0, color="black", linewidth=0.5)
    axes[2].plot(dates, moving_average(diff_orig), label="HSV original - SAM3", color="#95a5a6", linewidth=1.5, linestyle="--")
    axes[2].plot(dates, moving_average(diff_opt), label="HSV otimizado - SAM3", color="#27ae60", linewidth=1.5)
    axes[2].set_ylabel("Diferenca de pixels")
    axes[2].set_xlabel("Data / Hora")
    axes[2].set_title("Residuo: Pixels HSV - Pixels SAM3")
    axes[2].legend(loc="upper left", fontsize=9)
    axes[2].grid(True, alpha=0.3)
    axes[2].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1000:+.0f}k"))

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%Hh"))
        ax.xaxis.set_major_locator(mdates.DayLocator())

    plt.tight_layout()
    plt.savefig("hsv_otimizado.png", dpi=150, bbox_inches="tight")
    print("\nGrafico salvo: hsv_otimizado.png")

    # --- Mascaras lado a lado (3 amostras) ---
    sample_indices = [0, len(filtered_files) // 2, len(filtered_files) - 1]
    fig2, axes2 = plt.subplots(3, 4, figsize=(20, 12))

    for row, idx in enumerate(sample_indices):
        filepath = filtered_files[idx]
        image = cv2.imread(str(filepath))
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        m_orig = hsv_mask_from_params(image, original_params)
        m_opt = hsv_mask_from_params(image, best_params)
        sam_mask = get_sam3_mask(predictor, str(filepath), image.shape[:2])

        dt = parse_datetime(filepath.name)
        label = dt.strftime("%d/%m %Hh")

        iou_orig = compute_iou(m_orig, sam_mask)
        iou_opt = compute_iou(m_opt, sam_mask)

        axes2[row, 0].imshow(rgb)
        axes2[row, 0].set_title(f"Original - {label}")
        axes2[row, 0].axis("off")

        axes2[row, 1].imshow(m_orig, cmap="Greens")
        axes2[row, 1].set_title(f"HSV original - {np.count_nonzero(m_orig):,} px\nIoU: {iou_orig:.3f}")
        axes2[row, 1].axis("off")

        axes2[row, 2].imshow(m_opt, cmap="Greens")
        axes2[row, 2].set_title(f"HSV otimizado - {np.count_nonzero(m_opt):,} px\nIoU: {iou_opt:.3f}")
        axes2[row, 2].axis("off")

        axes2[row, 3].imshow(sam_mask, cmap="Reds")
        axes2[row, 3].set_title(f"SAM3 (ground truth) - {np.count_nonzero(sam_mask):,} px")
        axes2[row, 3].axis("off")

    plt.suptitle("Comparacao das Mascaras: HSV Original vs Otimizado vs SAM3", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("mascaras_otimizado.png", dpi=150, bbox_inches="tight")
    print("Grafico salvo: mascaras_otimizado.png")

    # --- Estatisticas finais ---
    print("\n=== RESULTADO FINAL ===")
    print(f"HSV original:  [H:{20}-{85}, S:{30}-{255}, V:{60}-{255}]")
    print(f"HSV otimizado: [H:{best_int[0]}-{best_int[3]}, S:{best_int[1]}-{best_int[4]}, V:{best_int[2]}-{best_int[5]}]")
    print(f"IoU medio original:  {np.mean(ious_orig):.4f}")
    print(f"IoU medio otimizado: {np.mean(ious_opt):.4f}")
    print(f"Melhora: +{(np.mean(ious_opt) - np.mean(ious_orig)) * 100:.1f} pontos percentuais")
    print(f"Correlacao HSV orig vs SAM3:  {np.corrcoef(px_original, px_sam3)[0,1]:.3f}")
    print(f"Correlacao HSV otim vs SAM3:  {np.corrcoef(px_optimized, px_sam3)[0,1]:.3f}")


if __name__ == "__main__":
    main()

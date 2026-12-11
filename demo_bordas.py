"""
Demo da detecção de bordas.

    python demo_bordas.py                 # imagem sintética (com métrica)
    python demo_bordas.py imagem.jpg      # imagem real
"""

import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

from bordas_celulas import detectar_bordas, sobrepor_bordas, carregar_cinza
from demo import gerar_imagem_sintetica


def borda_ingenua(cinza, limiar=50):
    """Baseline para comparação: Sobel com limiar fixo e sem suavização."""
    gx = cv2.Sobel(cinza, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(cinza, cv2.CV_64F, 0, 1, ksize=3)
    return (np.hypot(gx, gy) > limiar).astype(np.uint8) * 255


def verdade_sintetica(caminho_ruidoso):
    """Bordas exatas da imagem sintética, regenerada sem ruído."""
    limpa = gerar_imagem_sintetica("_limpa.png", ruido=0)
    cinza = cv2.imread(limpa, cv2.IMREAD_GRAYSCALE)
    mascara = (cinza < 145).astype(np.uint8) * 255
    k = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(mascara, cv2.MORPH_GRADIENT, k)


def f1_borda(previsto, verdade, tolerancia=2):
    """Precisão, revocação e F1 aceitando erro de até `tolerancia` pixels."""
    k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * tolerancia + 1, 2 * tolerancia + 1))
    p, v = previsto > 0, verdade > 0
    v_perto = cv2.dilate(v.astype(np.uint8), k) > 0
    p_perto = cv2.dilate(p.astype(np.uint8), k) > 0
    precisao = (p & v_perto).sum() / max(p.sum(), 1)
    revocacao = (v & p_perto).sum() / max(v.sum(), 1)
    f1 = 2 * precisao * revocacao / max(precisao + revocacao, 1e-9)
    return precisao, revocacao, f1


def main():
    sintetica = len(sys.argv) < 2
    caminho = gerar_imagem_sintetica() if sintetica else sys.argv[1]

    r = detectar_bordas(caminho)
    print(f"Limiares automáticos: baixo={r['limiar_baixo']:.1f}  alto={r['limiar_alto']:.1f}")

    ingenua = borda_ingenua(r["cinza"])

    if sintetica:
        verdade = verdade_sintetica(caminho)
        for nome, b in [("Sobel ingênuo (limiar 50)", ingenua),
                        ("Canny com limiares automáticos", r["bordas"])]:
            p, rv, f1 = f1_borda(b, verdade)
            print(f"{nome}: precisão={p:.2f}  revocação={rv:.2f}  F1={f1:.2f}")

    cv2.imwrite("bordas_resultado.png", sobrepor_bordas(r["original"], r["bordas"]))

    fig, ax = plt.subplots(1, 4, figsize=(18, 5))
    ax[0].imshow(r["cinza"], cmap="gray");              ax[0].set_title("1. Original (cinza)")
    ax[1].imshow(r["magnitude"], cmap="magma");         ax[1].set_title("2. Magnitude do gradiente ‖∇f‖")
    ax[2].imshow(ingenua, cmap="gray");                 ax[2].set_title("3. Sobel ingênuo")
    ax[3].imshow(r["bordas"], cmap="gray");             ax[3].set_title("4. Canny automático")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig("bordas_comparacao.png", dpi=150)
    print("Salvos: bordas_resultado.png e bordas_comparacao.png")


if __name__ == "__main__":
    main()

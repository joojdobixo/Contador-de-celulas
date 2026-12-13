"""
Detecção de bordas de células — versão focada só em bordas.
Projeto de Extensão - Cálculo III (DIN00018) | UNIR/DACC 2026.2

Removidos: threshold de Otsu na imagem, morfologia, distance transform
e watershed. Sobrou apenas: escala de cinza -> gradiente -> bordas.

Como o gradiente é uma derivada, ele amplifica ruído. Por isso o suavizador
gaussiano (sigma) fica DENTRO do detector, como parte da definição clássica
do Canny. Com sigma=0 ele é desligado.

Os limiares do Canny são calculados automaticamente a partir da própria
imagem, então não precisam de ajuste manual a cada foto.
"""

import cv2
import numpy as np


def carregar_cinza(entrada):
    """Aceita um caminho de arquivo OU uma imagem já carregada (array BGR).

    A leitura via np.fromfile funciona com acentos no caminho do Windows
    (ex.: "Área de Trabalho"), onde cv2.imread falha.
    """
    if isinstance(entrada, np.ndarray):
        img = entrada
    else:
        dados = np.fromfile(entrada, dtype=np.uint8)
        img = cv2.imdecode(dados, cv2.IMREAD_COLOR) if dados.size else None
        if img is None:
            raise FileNotFoundError(f"Não foi possível abrir a imagem: {entrada}")
    return img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _suavizar(cinza, sigma):
    if sigma <= 0:
        return cinza
    return cv2.GaussianBlur(cinza, (0, 0), sigmaX=sigma, sigmaY=sigma)


def magnitude_gradiente(cinza, sigma=1.4):
    """Vetor gradiente ∇f = (∂f/∂x, ∂f/∂y) e sua magnitude ‖∇f‖.

    Usa o mesmo operador (Sobel 3x3) que o Canny usa por dentro, para que
    os limiares calculados aqui valham exatamente na etapa seguinte.
    """
    suave = _suavizar(cinza, sigma)
    gx = cv2.Sobel(suave, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(suave, cv2.CV_64F, 0, 1, ksize=3)
    return np.hypot(gx, gy), suave


def limiares_automaticos(magnitude, razao_baixo=0.4):
    """Escolhe os dois limiares do Canny a partir da magnitude do gradiente.

    O limiar alto é o ponto de Otsu na distribuição das magnitudes: separa
    "gradiente de borda" de "gradiente de fundo/ruído". O baixo é uma
    fração dele (histerese: bordas fracas só valem se ligadas a fortes).
    """
    topo = np.percentile(magnitude, 99.5)  # ignora picos isolados
    if topo <= 0:
        return 0.0, 0.0
    mag8 = np.uint8(np.clip(magnitude / topo, 0, 1) * 255)
    otsu, _ = cv2.threshold(mag8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    alto = float(otsu) / 255.0 * topo
    return razao_baixo * alto, alto


def detectar_bordas(caminho_imagem, sigma=1.4, razao_baixo=0.4):  # caminho OU array
    """Pipeline completo de bordas. Retorna dict com os resultados."""
    img, cinza = carregar_cinza(caminho_imagem)
    magnitude, suave = magnitude_gradiente(cinza, sigma)
    baixo, alto = limiares_automaticos(magnitude, razao_baixo)

    # L2gradient=True usa sqrt(gx²+gy²) (a norma de verdade), não |gx|+|gy|
    bordas = cv2.Canny(suave, baixo, alto, apertureSize=3, L2gradient=True)

    return {
        "original": img,
        "cinza": cinza,
        "magnitude": magnitude,
        "bordas": bordas,
        "limiar_baixo": baixo,
        "limiar_alto": alto,
    }


def sobrepor_bordas(img_original, bordas, cor=(0, 0, 255)):
    saida = img_original.copy()
    saida[bordas > 0] = cor
    return saida

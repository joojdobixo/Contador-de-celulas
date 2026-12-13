"""
Contador de Células — aplicativo com janela (sem terminal).
Projeto de Extensão - Cálculo III (DIN00018) | UNIR/DACC 2026.2

Abra com duplo clique em iniciar_app.bat, ou gere o .exe com criar_exe.bat.
Precisa de: bordas_celulas.py, contador_celulas.py, celulas_watershed.py.
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from contador_celulas import contar_celulas

LADO_MAX = 1600   # imagens maiores são reduzidas (deixa o app rápido)
PAINEL = (560, 460)


def ler_imagem(caminho):
    dados = np.fromfile(caminho, dtype=np.uint8)
    img = cv2.imdecode(dados, cv2.IMREAD_COLOR) if dados.size else None
    if img is None:
        raise ValueError("Arquivo não é uma imagem válida.")
    maior = max(img.shape[:2])
    if maior > LADO_MAX:
        f = LADO_MAX / maior
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return img


def impar(v):
    v = int(round(v))
    return v if v % 2 else v + 1


def para_tk(img_bgr, caixa=PAINEL):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    pil.thumbnail(caixa)
    return ImageTk.PhotoImage(pil)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Contador de Células — UNIR/DACC")
        self.geometry("1320x740")
        self.img = None
        self.resultado = None

        topo = ttk.Frame(self, padding=8)
        topo.pack(fill="x")
        ttk.Button(topo, text="Abrir imagem…", command=self.abrir).pack(side="left")
        ttk.Button(topo, text="Contar células", command=self.contar).pack(side="left", padx=6)
        ttk.Button(topo, text="Salvar resultado…", command=self.salvar).pack(side="left")
        self.status = ttk.Label(topo, text="Abra uma imagem para começar.")
        self.status.pack(side="left", padx=16)

        ctrl = ttk.LabelFrame(self, text="Ajustes (mexa e clique em Contar células). Contorno com falhas? Aumente o fechamento.", padding=8)
        ctrl.pack(fill="x", padx=8)
        self.sigma = self._slider(ctrl, "Suavização (sigma)", 0.0, 4.0, 1.4, 0.1, 0)
        self.janela = self._slider(ctrl, "Janela do centro", 5, 41, 15, 2, 1)
        self.dist_min = self._slider(ctrl, "Distância mínima da borda", 1, 15, 4, 1, 2)
        self.area_min = self._slider(ctrl, "Área mínima (px²)", 10, 1000, 50, 10, 3)
        self.fechamento = self._slider(ctrl, "Fechamento do contorno", 3, 21, 5, 2, 4)

        paineis = ttk.Frame(self, padding=8)
        paineis.pack(fill="both", expand=True)
        self.lbl_orig = ttk.Label(paineis, text="Original", anchor="center")
        self.lbl_orig.pack(side="left", expand=True, fill="both")
        self.lbl_res = ttk.Label(paineis, text="Resultado", anchor="center")
        self.lbl_res.pack(side="left", expand=True, fill="both")

        self.info = ttk.Label(self, text="", font=("Segoe UI", 11), padding=8)
        self.info.pack(fill="x")

    def _slider(self, pai, texto, ini, fim, padrao, passo, col):
        var = tk.DoubleVar(value=padrao)
        quadro = ttk.Frame(pai)
        quadro.grid(row=0, column=col, padx=10, sticky="w")
        ttk.Label(quadro, text=texto).pack(anchor="w")
        val = ttk.Label(quadro, text=f"{padrao:g}", width=6)

        def atualiza(_=None):
            v = round(var.get() / passo) * passo
            var.set(v)
            val.config(text=f"{v:g}")

        ttk.Scale(quadro, from_=ini, to=fim, variable=var, length=200,
                  command=atualiza).pack(side="left")
        val.pack(side="left")
        return var

    def abrir(self):
        caminho = filedialog.askopenfilename(
            title="Escolha uma imagem",
            filetypes=[("Imagens", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("Todos", "*.*")])
        if not caminho:
            return
        try:
            self.img = ler_imagem(caminho)
        except Exception as e:
            messagebox.showerror("Erro", f"Não foi possível abrir a imagem.\n{e}")
            return
        self.resultado = None
        self._foto_orig = para_tk(self.img)
        self.lbl_orig.config(image=self._foto_orig, text="")
        self.lbl_res.config(image="", text="Resultado")
        self.info.config(text="")
        self.status.config(text="Imagem carregada. Clique em Contar células.")

    def contar(self):
        if self.img is None:
            messagebox.showinfo("Aviso", "Abra uma imagem primeiro.")
            return
        janela = int(self.janela.get())
        janela += 1 - janela % 2  # sempre ímpar
        self.status.config(text="Processando…")
        self.update_idletasks()
        try:
            r = contar_celulas(self.img, sigma=float(self.sigma.get()), janela=janela,
                               dist_min=float(self.dist_min.get()),
                               area_minima=int(self.area_min.get()),
                               fechamento=impar(self.fechamento.get()))
        except Exception as e:
            messagebox.showerror("Erro", f"Falha ao processar.\n{e}")
            self.status.config(text="Erro.")
            return
        self.resultado = r["saida"]
        self._foto_res = para_tk(self.resultado)
        self.lbl_res.config(image=self._foto_res, text="")
        e = r["estatisticas"]
        self.status.config(text=f"{e['num_celulas']} células contadas")
        self.info.config(text=(
            f"Células: {e['num_celulas']}   |   Área média: {e['area_media_px2']:.0f} px²   |   "
            f"Mín/Máx: {e['area_min_px2']:.0f} / {e['area_max_px2']:.0f} px²"))

    def salvar(self):
        if self.resultado is None:
            messagebox.showinfo("Aviso", "Conte as células antes de salvar.")
            return
        caminho = filedialog.asksaveasfilename(
            defaultextension=".png", initialfile="resultado_contagem.png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if not caminho:
            return
        ok, buf = cv2.imencode(".png" if caminho.lower().endswith(".png") else ".jpg", self.resultado)
        if ok:
            buf.tofile(caminho)
            self.status.config(text="Resultado salvo.")


if __name__ == "__main__":
    App().mainloop()

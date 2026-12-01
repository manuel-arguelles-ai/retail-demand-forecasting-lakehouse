"""Tapa zonas de una captura (correo de la cuenta, avisos de crédito) con el color de su entorno.
    python tools/ocultar.py entrada.png salida.png x0,y0,x1,y1[:x_muestra,y_muestra] ...
Sin dependencias fuera de Pillow."""
import sys

from PIL import Image

img = Image.open(sys.argv[1]).convert("RGB")
for z in sys.argv[3:]:
    caja, _, m = z.partition(":")
    x0, y0, x1, y1 = map(int, caja.split(","))
    mx, my = map(int, m.split(",")) if m else (max(x0 - 6, 0), (y0 + y1) // 2)
    img.paste(img.getpixel((mx, my)), (x0, y0, x1, y1))
img.save(sys.argv[2])

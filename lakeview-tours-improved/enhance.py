# Brighten dark 360 panoramas naturally: lift shadows/midtones on luminance only,
# protect highlights (windows), light sharpening, re-encode as optimized progressive JPEG.
import sys, os, numpy as np
from PIL import Image, ImageFilter
src, dst = sys.argv[1], sys.argv[2]
im = Image.open(src).convert("RGB")
w, h = im.size
up = w < 4096 and os.path.basename(src).startswith("pano-")
if up:  # the one low-resolution pano: bring it to the same size as the others
    im = im.resize((4096, 2048), Image.LANCZOS)
a = np.asarray(im, dtype=np.float32) / 255.0
lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
Y = 0.2126*lin[...,0] + 0.7152*lin[...,1] + 0.0722*lin[...,2]
L = np.where(Y <= 0.0031308, Y*12.92, 1.055*np.power(Y, 1/2.4) - 0.055)  # perceptual lightness 0..1
med = float(np.median(L[::4, ::4]))
target = 0.60
g = np.clip(np.log(target) / np.log(max(med, 1e-3)), 0.62, 1.0)   # gamma < 1 lifts darks
# shadow-weighted lift: strong in shadows, fades out towards highlights
Lg = np.power(np.clip(L, 0, 1), g)
wgt = np.clip(1.0 - L, 0, 1) ** 0.6
L2 = L + (Lg - L) * wgt
# keep the very deepest blacks from turning grey/noisy
L2 = np.where(L < 0.03, L + (L2 - L) * (L / 0.03), L2)
ratio = np.where(L > 1e-4, L2 / np.maximum(L, 1e-4), 1.0)[..., None]
out = a * ratio
# lifted shadows go grey: give back the colour they had (more where the lift was bigger)
lum = (0.2126*out[...,0] + 0.7152*out[...,1] + 0.0722*out[...,2])[..., None]
sat = 1.0 + np.clip(ratio - 1.0, 0, 1.2) * 0.22
out = lum + (out - lum) * sat
# soft shoulder so lifted colours never clip hard
out = np.where(out > 0.92, 0.92 + (1 - np.exp(-(out - 0.92) / 0.08)) * 0.08, out)
img = Image.fromarray(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8))
img = img.filter(ImageFilter.UnsharpMask(radius=40, percent=14, threshold=0))   # 'clarity': local contrast, removes the flat look
img = img.filter(ImageFilter.UnsharpMask(radius=1.6 if up else 1.1, percent=70 if up else 45, threshold=3))  # fine detail
img.save(dst, "JPEG", quality=84, optimize=True, progressive=True, subsampling="4:2:0")
print(f"{src} med={med:.2f} gamma={g:.2f} {os.path.getsize(src)//1024}KB -> {os.path.getsize(dst)//1024}KB{' upscaled' if up else ''}")

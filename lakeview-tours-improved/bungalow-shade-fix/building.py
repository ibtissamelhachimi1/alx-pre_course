# Brighten only the bungalow building (boxes given on a 1600x800 preview), not the garden.
# Inside the boxes: lift darker, non-green pixels (roof underside, walls, wood, doors). Green plants and sky untouched.
import sys, json, numpy as np
from PIL import Image, ImageFilter
src, dst, boxes, strength = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), float(sys.argv[4])
im = Image.open(src).convert("RGB"); W, H = im.size; s = W/1600
a = np.asarray(im, dtype=np.float32)/255.0
# feathered box mask
m = Image.new("L", (W, H), 0)
from PIL import ImageDraw
d = ImageDraw.Draw(m)
for x0,y0,x1,y1 in boxes: d.rectangle([x0*s,y0*s,x1*s,y1*s], fill=255)
m = m.filter(ImageFilter.GaussianBlur(12*s))
M = np.asarray(m, dtype=np.float32)/255.0
r,g,b = a[...,0],a[...,1],a[...,2]
L = 0.2126*r+0.7152*g+0.0722*b
# vegetation: green clearly above red and blue
hsv = np.asarray(im.convert('HSV'), dtype=np.float32)/255.0
hue, sv = hsv[...,0]*360, hsv[...,1]
green = np.clip((sv-0.05)/0.08,0,1) * np.clip(1-np.abs(hue-105)/65, 0, 1).clip(0,0.3)/0.3   # yellow-green to blue-green leaves
veg = np.asarray(Image.fromarray((green*255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(2*s)), dtype=np.float32)/255.0
wgt = M * (1.0 - veg)
# lift: exposure-style gain (keeps contrast, no grey haze); strongest on darker pixels, eases off in brights
k = 1.0 + strength*1.6
gainL = 1.0 + (k-1.0)*wgt*np.clip(1.0-L,0,1)**1.2
L2 = L*gainL
L2 = np.where(L2 > 0.85, 0.85 + (1-np.exp(-(L2-0.85)/0.15))*0.15, L2)
ratio = (L2/np.maximum(L,1e-4))[...,None]
out = a*ratio
# shade under roofs is lit by blue sky: neutralise that cast, in proportion to the lift
lift = np.clip((ratio[...,0]-1.0)/0.8, 0, 1)
gain = np.array([1.07,1.0,0.86],dtype=np.float32)
out = out*(1.0 + (gain-1.0)*lift[...,None])
lum = (0.2126*out[...,0]+0.7152*out[...,1]+0.0722*out[...,2])[...,None]
sat = 1.0/(1.0+np.clip(ratio-1.0,0,2.0)*0.6)   # no colour cast in lifted shade
out = lum + (out-lum)*sat
out = np.where(out > 0.92, 0.92 + (1-np.exp(-(out-0.92)/0.08))*0.08, out)
Image.fromarray(np.clip(out*255+0.5,0,255).astype(np.uint8)).save(dst,"JPEG",quality=86,optimize=True,progressive=True,subsampling="4:2:0")
np.save(dst+".mask.npy", (wgt[::8,::8]*255).astype(np.uint8))

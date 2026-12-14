import sys, math
from PIL import Image, ImageDraw, ImageFilter
S = 4096  # supersample, downscale to 1024
img = Image.new("RGB", (S, S))
d = ImageDraw.Draw(img)
# sky gradient: deep indigo top -> teal near horizon
top, mid = (12, 18, 48), (22, 110, 140)
H = int(S * 0.56)  # horizon
for y in range(S):
    if y < H:
        t = (y / H) ** 1.4
        c = tuple(int(top[i] + (mid[i] - top[i]) * t) for i in range(3))
    else:
        t = (y - H) / (S - H)
        g0, g1 = (20, 30, 44), (10, 14, 22)
        c = tuple(int(g0[i] + (g1[i] - g0[i]) * t) for i in range(3))
    d.line([(0, y), (S, y)], fill=c)
# mountain range: twin peaks, main one snow-capped
cx = S // 2
back = [(0, H), (int(S*.18), int(S*.40)), (int(S*.30), int(S*.46)), (int(S*.50), int(S*.24)),
        (int(S*.66), int(S*.42)), (int(S*.80), int(S*.34)), (S, H)]
d.polygon(back, fill=(36, 58, 92))
peak = (int(S*.50), int(S*.24))
d.polygon([(int(S*.30), H), peak, (int(S*.72), H)], fill=(58, 86, 128))
snow = [peak, (int(S*.56), int(S*.32)), (int(S*.535), int(S*.31)), (int(S*.515), int(S*.345)),
        (int(S*.49), int(S*.315)), (int(S*.465), int(S*.335)), (int(S*.44), int(S*.31))]
d.polygon(snow, fill=(236, 244, 252))
# road: trapezoid to vanishing point
vp = (cx, H)
d.polygon([(int(S*.47), H), (int(S*.53), H), (int(S*1.02), S), (int(-S*.02), S)], fill=(44, 50, 62))
# edge lines
def lerp(a, b, t): return (a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t)
for (x0, x1) in [(.475, .08), (.525, .92)]:
    a, b = (S*x0, H), (S*x1, S)
    w0, w1 = 6, 70
    d.polygon([(a[0]-w0, a[1]), (a[0]+w0, a[1]), (b[0]+w1, b[1]), (b[0]-w1, b[1])], fill=(230, 236, 244))
# dashed centre line, amber, perspective-spaced
y = H + 10
k = 0
while y < S:
    depth = (y - H) / (S - H)
    seg = 40 + 520 * depth
    gap = 30 + 380 * depth
    y2 = min(S, y + seg)
    def wid(yy): return 4 + 60 * (yy - H) / (S - H)
    d.polygon([(cx - wid(y), y), (cx + wid(y), y), (cx + wid(y2), y2), (cx - wid(y2), y2)], fill=(255, 190, 60))
    y = y2 + gap
# vision reticle: four corner brackets around the scene
m, L, T = int(S*.12), int(S*.13), int(S*.022)
col = (120, 230, 255)
for (x, y0, sx, sy) in [(m, m, 1, 1), (S-m, m, -1, 1), (m, S-m, 1, -1), (S-m, S-m, -1, -1)]:
    d.rectangle(sorted([x, x + sx*L])[0:1] + [y0 - (T if sy<0 else 0)] + sorted([x, x+sx*L])[1:2] + [y0 + (T if sy>0 else 0)], fill=col)
    d.rectangle([x - (T if sx<0 else 0), min(y0, y0+sy*L), x + (T if sx>0 else 0), max(y0, y0+sy*L)], fill=col)
# focus dot on the road ahead
r = int(S*.018)
fy = int(S*.66)
d.ellipse([cx-r*3, fy-r*3, cx+r*3, fy+r*3], outline=col, width=int(T*.6))
out = img.resize((1024, 1024), Image.LANCZOS)
out.save(sys.argv[1])

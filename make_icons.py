import os
from PIL import Image, ImageDraw

os.makedirs("static", exist_ok=True)


def make_icon(size, path):
    s = size * 4  # draw large, then shrink for smooth edges
    img = Image.new("RGB", (s, s))
    px = img.load()

    for y in range(s):
        for x in range(s):
            t = (x + y) / (2 * s)
            px[x, y] = (
                int(98 + (236 - 98) * t),
                int(60 + (72 - 60) * t),
                int(234 + (153 - 234) * t),
            )

    d = ImageDraw.Draw(img)
    cx = cy = s // 2
    R = int(s * 0.30)

    d.ellipse((cx - R, cy - R, cx + R, cy + R), fill="white")

    eye_r = int(R * 0.12)
    ex = int(R * 0.38)
    ey = int(R * 0.22)

    for sx in (-1, 1):
        d.ellipse(
            (cx + sx * ex - eye_r, cy - ey - eye_r,
             cx + sx * ex + eye_r, cy - ey + eye_r),
            fill="#1b1440",
        )

    box = (cx - int(R * 0.55), cy - int(R * 0.35),
           cx + int(R * 0.55), cy + int(R * 0.55))
    d.arc(box, start=20, end=160, fill="#1b1440", width=int(R * 0.10))

    img.resize((size, size), Image.LANCZOS).save(path)


make_icon(192, os.path.join("static", "icon-192.png"))
make_icon(512, os.path.join("static", "icon-512.png"))
print("Icons created in the static folder.")
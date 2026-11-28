"""Turns any image (png/jpg) into refboard.ico with all the sizes Windows wants.
Usage:  python make_icon.py my_icon.png"""
import sys
from PIL import Image

src = sys.argv[1] if len(sys.argv) > 1 else "icon.png"
im = Image.open(src).convert("RGBA")
side = max(im.size)
sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))          # pad to a square, keep transparency
sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
sq.save("refboard.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print("saved refboard.ico")

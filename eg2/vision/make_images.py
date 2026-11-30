"""Generate the test images for the EG2 image path into eg2/vision/data/ (+ manifest.json). No downloads.

usage (from eg2/): ../venv/bin/python vision/make_images.py

The images are not in git; this script makes them. Sources:
  (1) 19 images drawn here with Pillow: charts, rendered text pages, a form, a timetable, a receipt, a slide, shapes,
      synthetic photo-like scenes, and odd sizes and modes (tiny, extreme aspect, grayscale, RGBA, noise).
      Text uses Pillow's bundled default font (ImageFont.load_default); the results in eg2/README.md used Pillow 13.0.0.
  (2) if scikit-learn is installed: its two bundled sample photos, china.jpg and flower.jpg, copied from the installed
      package (sklearn/datasets/images/) as sk_china.jpg and sk_flower.jpg. They are CC BY 2.0 photos (see
      data/THIRD_PARTY.md and that package's images/README.txt); they are not redistributed by this repo. Without
      scikit-learn they are skipped, and the cases that use them are left out (vision/cases.py).
"""
import os, json, math, random
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
MAN = {}


def font(sz):
    return ImageFont.load_default(size=sz)


def save(name, im, desc, kind, src="generated (Pillow)"):
    p = os.path.join(OUT, name)
    im.save(p)
    MAN[name] = {"desc": desc, "kind": kind, "source": src, "size": list(im.size), "mode": im.mode}


def wrap(d, text, f, width):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) > width and cur:
            lines.append(cur); cur = w
        else:
            cur = t
    if cur: lines.append(cur)
    return lines


def page(title, paras, size=(850, 1100), fs=22):
    im = Image.new("RGB", size, "white"); d = ImageDraw.Draw(im)
    d.text((60, 50), title, fill="black", font=font(34))
    y = 120
    for p in paras:
        for ln in wrap(d, p, font(fs), size[0] - 120):
            d.text((60, y), ln, fill=(20, 20, 20), font=font(fs)); y += int(fs * 1.4)
        y += fs
    return im


def main():
    try:
        import sklearn.datasets as skd
    except ImportError:
        skd = None
        print("scikit-learn not installed: skipping sk_china.jpg and sk_flower.jpg")
    if skd is not None:
        imgdir = os.path.join(os.path.dirname(skd.__file__), "images")
        for n, desc in (("china.jpg", "photo of a Chinese temple roof and trees"), ("flower.jpg", "close-up photo of a flower")):
            im = Image.open(os.path.join(imgdir, n)); im.load()
            save("sk_" + n, im, desc, "photo", "scikit-learn bundled sample image, CC BY 2.0 (sklearn/datasets/images/README.txt)")

    # bar chart
    im = Image.new("RGB", (800, 600), "white"); d = ImageDraw.Draw(im)
    d.text((200, 20), "Quarterly revenue 2025 (million EUR)", fill="black", font=font(26))
    vals = [12.5, 15.1, 9.8, 18.3]; cols = [(66, 133, 244), (219, 68, 55), (244, 180, 0), (15, 157, 88)]
    d.line((80, 520, 760, 520), fill="black", width=2); d.line((80, 80, 80, 520), fill="black", width=2)
    for i, (v, c) in enumerate(zip(vals, cols)):
        x = 130 + i * 160; h = v * 22
        d.rectangle((x, 520 - h, x + 100, 520), fill=c)
        d.text((x + 30, 530), f"Q{i+1}", fill="black", font=font(22)); d.text((x + 25, 520 - h - 30), f"{v}", fill="black", font=font(20))
    save("chart_bar.png", im, "bar chart of quarterly revenue 2025, Q4 highest", "chart")

    # line chart
    im = Image.new("RGB", (1000, 500), "white"); d = ImageDraw.Draw(im)
    d.text((280, 15), "Average monthly temperature, London (C)", fill="black", font=font(24))
    t = [5, 6, 8, 11, 14, 17, 19, 19, 16, 12, 8, 6]
    pts = [(80 + i * 75, 440 - v * 18) for i, v in enumerate(t)]
    for y in range(80, 450, 60): d.line((70, y, 940, y), fill=(225, 225, 225))
    d.line(pts, fill=(200, 30, 30), width=4)
    for (x, y), m in zip(pts, "JFMAMJJASOND"):
        d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(200, 30, 30)); d.text((x - 5, 450), m, fill="black", font=font(20))
    save("chart_line.png", im, "line chart of average monthly temperature in London", "chart")

    # pie chart
    im = Image.new("RGB", (700, 700), "white"); d = ImageDraw.Draw(im)
    d.text((170, 20), "Household energy use by source", fill="black", font=font(26))
    sl = [("Heating", 45, (230, 80, 60)), ("Hot water", 20, (60, 120, 220)), ("Appliances", 25, (80, 180, 90)), ("Lighting", 10, (240, 200, 40))]
    a0 = -90
    for n, p, c in sl:
        a1 = a0 + p * 3.6; d.pieslice((100, 100, 600, 600), a0, a1, fill=c)
        am = math.radians((a0 + a1) / 2); d.text((350 + 170 * math.cos(am) - 40, 350 + 170 * math.sin(am)), f"{n} {p}%", fill="black", font=font(20)); a0 = a1
    save("chart_pie.png", im, "pie chart of household energy use, heating largest", "chart")

    # document pages
    save("doc_bike.png", page("How to replace a bicycle chain", [
        "Shift to the smallest sprocket at the back and the smallest chainring at the front. This releases tension and makes the old chain easier to remove.",
        "Use a chain tool to push out one pin, or open the quick link with link pliers. Pull the old chain off and count its links so the new chain can be cut to the same length.",
        "Thread the new chain through the rear derailleur and around the chainring. Join the ends with the quick link and pedal backwards to check that it runs smoothly without skipping.",
        "Finally, apply a drop of lubricant to each roller and wipe off the excess with a clean rag."]), "rendered text page: instructions for replacing a bicycle chain", "document")
    save("doc_bread.png", page("Simple sourdough bread", [
        "Mix 500 g of strong white flour with 350 g of water and 100 g of active sourdough starter. Leave for thirty minutes, then add 10 g of salt.",
        "Over the next three hours, stretch and fold the dough every half hour. It should become smooth, airy and slightly domed.",
        "Shape the dough into a tight ball, place it in a floured basket and leave it in the fridge overnight.",
        "Bake in a preheated cast iron pot at 250 degrees for twenty minutes with the lid on, then twenty more minutes without the lid until deeply browned."]), "rendered text page: sourdough bread recipe", "document")
    save("doc_tax.png", page("Notice of council tax payment", [
        "This letter confirms the council tax charge for the property for the year from April to March. The annual amount is payable in ten monthly instalments by direct debit.",
        "If your circumstances change, for example if you now live alone, you may be entitled to a single person discount of twenty five percent.",
        "Please contact the revenues office if you believe the band assigned to the property is incorrect."]), "rendered text page: council tax payment letter", "document")

    # form
    im = Image.new("RGB", (850, 1100), "white"); d = ImageDraw.Draw(im)
    d.text((220, 50), "Annual leave request form", fill="black", font=font(34))
    fields = ["Employee name", "Department", "Employee number", "First day of leave", "Last day of leave", "Number of working days", "Reason (optional)", "Manager approval"]
    for i, f in enumerate(fields):
        y = 160 + i * 100; d.text((60, y), f + ":", fill="black", font=font(24)); d.rectangle((380, y - 8, 790, y + 40), outline="black", width=2)
    d.rectangle((60, 990, 90, 1020), outline="black", width=2); d.text((105, 990), "I confirm the details above are correct", fill="black", font=font(22))
    save("form_leave.png", im, "blank annual leave request form with fields", "document")

    # table / timetable
    im = Image.new("RGB", (900, 600), "white"); d = ImageDraw.Draw(im)
    d.text((240, 20), "Train timetable: Oxford to London Paddington", fill="black", font=font(24))
    rows = [("Depart", "Arrive", "Platform", "Changes"), ("06:52", "07:51", "2", "0"), ("07:22", "08:14", "1", "0"), ("08:05", "09:12", "3", "1"), ("09:31", "10:29", "2", "0"), ("10:01", "10:58", "1", "0")]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            x, y = 80 + c * 190, 80 + r * 80
            d.rectangle((x, y, x + 190, y + 80), outline="black", width=2); d.text((x + 20, y + 25), cell, fill="black", font=font(26 if r else 24))
    save("table_train.png", im, "train timetable table Oxford to London", "document")

    # receipt (tall)
    im = Image.new("RGB", (320, 1400), (250, 250, 245)); d = ImageDraw.Draw(im)
    items = [("Bananas", "1.20"), ("Whole milk 2L", "1.65"), ("Sourdough loaf", "3.10"), ("Cheddar 400g", "4.25"), ("Tomatoes", "1.80"), ("Coffee beans", "6.50"), ("Olive oil", "7.99"), ("Eggs x12", "3.40")]
    d.text((70, 30), "CORNER GROCERY", fill="black", font=font(26))
    y = 110
    for n, p in items * 2:
        d.text((20, y), n, fill="black", font=font(20)); d.text((240, y), p, fill="black", font=font(20)); y += 60
    d.text((20, y + 20), "TOTAL      59.78", fill="black", font=font(26))
    save("receipt_tall.png", im, "tall grocery receipt", "document")

    # slide
    im = Image.new("RGB", (1280, 720), (24, 48, 96)); d = ImageDraw.Draw(im)
    d.text((80, 80), "Project roadmap 2026", fill="white", font=font(60))
    for i, s in enumerate(["Q1: migrate storage to the new cluster", "Q2: launch the mobile app", "Q3: open the Berlin office", "Q4: security audit"]):
        d.text((120, 240 + i * 90), "- " + s, fill=(230, 230, 230), font=font(36))
    save("slide_roadmap.png", im, "presentation slide: project roadmap 2026", "document")

    # shapes
    im = Image.new("RGB", (512, 512), "white"); d = ImageDraw.Draw(im)
    d.ellipse((40, 40, 220, 220), fill=(220, 30, 30)); d.rectangle((290, 50, 470, 230), fill=(30, 60, 220))
    d.polygon([(256, 280), (130, 480), (382, 480)], fill=(30, 170, 60))
    save("shapes.png", im, "a red circle, a blue square and a green triangle", "shapes")

    # synthetic outdoor scene (photo-like): sky gradient, sun, hills, noise
    random.seed(0)
    W, H = 640, 480; im = Image.new("RGB", (W, H)); px = im.load()
    for y in range(H):
        for x in range(W):
            if y < 300:
                c = (int(90 + 0.3 * y), int(150 + 0.2 * y), 235)
            else:
                g = 120 + int(30 * math.sin(x / 40.0)) + random.randint(-25, 25)
                c = (40 + random.randint(-10, 10), max(0, min(255, g)), 40)
            px[x, y] = c
    d = ImageDraw.Draw(im); d.ellipse((480, 50, 560, 130), fill=(255, 230, 100))
    d.polygon([(0, 320), (150, 240), (320, 310), (470, 230), (640, 300), (640, 340), (0, 340)], fill=(60, 110, 60))
    im = im.filter(ImageFilter.GaussianBlur(1.2))
    save("scene_hills.png", im, "synthetic landscape: green hills, blue sky, yellow sun", "photo-like")

    # synthetic night city (blocks + lit windows)
    random.seed(1)
    im = Image.new("RGB", (900, 600), (10, 12, 35)); d = ImageDraw.Draw(im)
    x = 0
    while x < 900:
        w = random.randint(60, 130); h = random.randint(150, 450)
        d.rectangle((x, 600 - h, x + w, 600), fill=(30, 30, 40))
        for wy in range(600 - h + 10, 590, 22):
            for wx in range(x + 8, x + w - 10, 18):
                if random.random() < 0.45: d.rectangle((wx, wy, wx + 8, wy + 10), fill=(250, 220, 120))
        x += w + random.randint(2, 10)
    d.ellipse((760, 40, 820, 100), fill=(240, 240, 230))
    save("scene_city.png", im, "synthetic city skyline at night with lit windows and a moon", "photo-like")

    # edge cases
    im = Image.new("RGB", (1600, 200), (255, 200, 0)); d = ImageDraw.Draw(im)
    d.text((300, 50), "SUMMER SALE 50% OFF", fill=(180, 0, 0), font=font(90))
    save("banner_wide.png", im, "wide banner: summer sale 50% off", "edge-wide")
    im = Image.new("RGB", (2000, 40), "white"); d = ImageDraw.Draw(im)
    for i in range(0, 2000, 40): d.rectangle((i, 0, i + 20, 40), fill=(0, 0, 0))
    save("strip_2000x40.png", im, "extreme aspect black/white stripe strip", "edge-extreme")
    im = Image.new("RGB", (40, 30)); px = im.load()
    for y in range(30):
        for x in range(40): px[x, y] = (255, 0, 0) if (x // 5 + y // 5) % 2 else (0, 0, 255)
    save("tiny_40x30.png", im, "tiny red/blue checkerboard", "edge-tiny")
    im = Image.new("L", (600, 400)); px = im.load()
    for y in range(400):
        for x in range(600): px[x, y] = int(255 * x / 599)
    save("gray_gradient.png", im, "grayscale horizontal gradient (mode L)", "edge-gray")
    im = Image.new("RGBA", (500, 500), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse((50, 50, 450, 450), fill=(30, 120, 220, 200)); d.text((150, 220), "LOGO", fill=(255, 255, 255, 255), font=font(60))
    save("rgba_logo.png", im, "semi-transparent blue circle logo (RGBA)", "edge-rgba")
    im = Image.new("RGB", (768, 768)); px = im.load()
    random.seed(2)
    for y in range(768):
        for x in range(768): px[x, y] = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    save("noise_768.png", im, "uniform RGB noise 768x768 (exact target size, no resize)", "edge-noise")
    json.dump(MAN, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    print(len(MAN), "images ->", OUT)


if __name__ == "__main__":
    main()

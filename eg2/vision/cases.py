"""Shared test cases for the EG2 image path (no model code; importable from any venv).
Case = (name, parts, prompt) where parts is an ordered list of ("text", str) / ("image", filename in vision/data).
The images come from vision/make_images.py. Cases whose image is missing (the two scikit-learn photos when
scikit-learn is not installed) are left out, so the full 58-case set needs scikit-learn when the images are made."""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
DP = "title: none | text: "
QP = "task: search result | query: "


def images():
    return sorted(json.load(open(os.path.join(DATA, "manifest.json"))))


def cases():
    out = []
    for f in images():
        out.append((f"img:{f}", [("image", f)], None))           # bare image (ST encode(image), no prompt)
        out.append((f"imgdoc:{f}", [("image", f)], DP))          # image as a document (encode_document)
    mixed = [
        ("chart_bar.png", "Revenue by quarter for 2025."),
        ("doc_bike.png", "Bike maintenance notes"),
        ("sk_china.jpg", "Holiday photo, temple roof."),
        ("shapes.png", "Three coloured shapes"),
        ("receipt_tall.png", "Receipt from the corner shop"),
        ("strip_2000x40.png", "A striped strip"),
    ]
    for f, t in mixed:
        out.append((f"mix:text+img:{f}", [("text", t), ("image", f)], DP))
        out.append((f"mix:img+text:{f}", [("image", f), ("text", t)], DP))
    out.append(("mix:text+img+text:scene_hills.png", [("text", "Landscape:"), ("image", "scene_hills.png"), ("text", "taken in spring with a clear sky and a bright sun over the green hills.")], DP))
    out.append(("mix:two-images", [("text", "Compare"), ("image", "chart_bar.png"), ("text", "with"), ("image", "chart_line.png")], DP))
    out.append(("mix:long-text+img:doc_bread.png", [("text", " ".join(["This page is part of a longer cookbook chapter about baking bread at home with natural leaven."] * 30)), ("image", "doc_bread.png")], DP))
    out.append(("mix:query+img:sk_flower.jpg", [("text", "flower"), ("image", "sk_flower.jpg")], QP))
    have = set(images())
    return [c for c in out if all(k != "image" or v in have for k, v in c[1])]


# document-image retrieval first look: text queries -> which document image is relevant
DOC_IMAGES = ["doc_bike.png", "doc_bread.png", "doc_tax.png", "form_leave.png", "table_train.png", "receipt_tall.png",
              "slide_roadmap.png", "chart_bar.png", "chart_line.png", "chart_pie.png"]
DOC_QUERIES = [
    ("how do I fit a new chain on my bike", "doc_bike.png"),
    ("which tool removes a chain pin", "doc_bike.png"),
    ("sourdough recipe with overnight proof in the fridge", "doc_bread.png"),
    ("what oven temperature for baking bread in a cast iron pot", "doc_bread.png"),
    ("single person discount on council tax", "doc_tax.png"),
    ("how many instalments for the council tax", "doc_tax.png"),
    ("form to request holiday from work", "form_leave.png"),
    ("employee annual leave approval", "form_leave.png"),
    ("when is the next train from Oxford to Paddington", "table_train.png"),
    ("train departing 08:05 platform", "table_train.png"),
    ("how much did I spend on groceries", "receipt_tall.png"),
    ("price of coffee beans on my shopping receipt", "receipt_tall.png"),
    ("when will the mobile app launch", "slide_roadmap.png"),
    ("company plans for 2026", "slide_roadmap.png"),
    ("which quarter had the highest revenue in 2025", "chart_bar.png"),
    ("revenue chart Q3", "chart_bar.png"),
    ("how warm is London in July", "chart_line.png"),
    ("monthly temperature graph", "chart_line.png"),
    ("what share of household energy goes to heating", "chart_pie.png"),
    ("energy use breakdown pie chart", "chart_pie.png"),
]

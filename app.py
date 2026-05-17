import cv2
import numpy as np
import gradio as gr
import pandas as pd
import os

# ---------- LOAD COLOR DATA ----------
csv_path = os.path.join(os.path.dirname(__file__), "colors.csv")

# Try to load range columns first; fallback to simple RGB
try:
    columns = ["color_name", "R_min", "G_min", "B_min", "R_max", "G_max", "B_max"]
    df = pd.read_csv(csv_path, names=columns, header=None)
    for col in ["R_min", "R_max", "G_min", "G_max", "B_min", "B_max"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].clip(0, 255)
    df = df.dropna(subset=["R_min","R_max","G_min","G_max","B_min","B_max"])
    use_ranges = True
    if use_ranges:
        df["R_mid"] = (df["R_min"] + df["R_max"]) / 2
        df["G_mid"] = (df["G_min"] + df["G_max"]) / 2
        df["B_mid"] = (df["B_min"] + df["B_max"]) / 2
except Exception:
    columns = ["color_name", "R", "G", "B"]
    df = pd.read_csv(csv_path, names=columns, header=None)

    for col in ["R", "G", "B"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["R", "G", "B"])

    use_ranges = True
   
    df["R_mid"] = (df["R_min"] + df["R_max"]) / 2
    df["G_mid"] = (df["G_min"] + df["G_max"]) / 2
    df["B_mid"] = (df["B_min"] + df["B_max"]) / 2

# ---------- FIND COLOR NAME ----------
def get_color_name(R, G, B):
    min_distance = float("inf")
    closest_color = "Unknown"

    for i in range(len(df)):
        try:
            # Use ranges if available, else single RGB
            if use_ranges:
                r_min = df.loc[i, "R_min"] if not pd.isna(df.loc[i, "R_min"]) else 0
                r_max = df.loc[i, "R_max"] if not pd.isna(df.loc[i, "R_max"]) else 0
                g_min = df.loc[i, "G_min"] if not pd.isna(df.loc[i, "G_min"]) else 0
                g_max = df.loc[i, "G_max"] if not pd.isna(df.loc[i, "G_max"]) else 0
                b_min = df.loc[i, "B_min"] if not pd.isna(df.loc[i, "B_min"]) else 0
                b_max = df.loc[i, "B_max"] if not pd.isna(df.loc[i, "B_max"]) else 0

                # Mid-point for distance
                r = (r_min + r_max) / 2
                g = (g_min + g_max) / 2
                b = (b_min + b_max) / 2
            else:
                r = df.loc[i, "R"]
                g = df.loc[i, "G"]
                b = df.loc[i, "B"]

            if use_ranges:
                if r_min <= R <= r_max and g_min <= G <= g_max and b_min <= B <= b_max:
                    return df.loc[i, "color_name"]

            # Euclidean distance
            distance = ((R - r) ** 2 + (G - g) ** 2 + (B - b) ** 2) ** 0.5

            if distance < min_distance:
                min_distance = distance
                closest_color = df.loc[i, "color_name"]
                print("Closest color:", closest_color, "Distance:", distance)

        except Exception as e:
            # Ignore problematic rows
            continue

    return closest_color

# ---------- COLOR BLIND FILTER ----------
def apply_colorblind_filter(image, mode):
    img = image.astype(np.float32)

    protanopia = np.array([
        [0.56667, 0.43333, 0.0],
        [0.55833, 0.44167, 0.0],
        [0.0,     0.24167, 0.75833]
    ])
    deuteranopia = np.array([
        [0.625, 0.375, 0.0],
        [0.70,  0.30,  0.0],
        [0.0,   0.30,  0.70]
    ])
    tritanopia = np.array([
        [0.95, 0.05, 0.0],
        [0.0,  0.433, 0.567],
        [0.0,  0.475, 0.525]
    ])

    matrices = {
        "Protanopia": protanopia,
        "Deuteranopia": deuteranopia,
        "Tritanopia": tritanopia
    }

    if mode not in matrices:
        return image

    transform = matrices[mode]

    filtered = img @ transform.T
    filtered = np.clip(filtered, 0, 255)

    return filtered.astype(np.uint8)

# ---------- CLICK STORAGE ----------
clicked_pixel = None

def get_pixel(evt: gr.SelectData):
    global clicked_pixel
    clicked_pixel = evt.index

# ---------- PROCESS IMAGE ----------
def process_image(image, mode):
    global clicked_pixel

    if image is None:
        return None, None, "Upload an image first"

    filtered = apply_colorblind_filter(image, mode)

    if clicked_pixel is None:
        return filtered, None, "Click on image first"

    x, y = int(clicked_pixel[0]), int(clicked_pixel[1])
    h, w, _ = filtered.shape

    if not (0 <= x < w and 0 <= y < h):
        return filtered, None, "Invalid click"

    R, G, B = image[y, x]
    print(f"Clicked pixel at ({x},{y}) - RGB: ({R},{G},{B})")
    cname = get_color_name(R, G, B)
    print(f"Identified color: {cname}")
    color_patch = np.zeros((200, 200, 3), dtype=np.uint8)
    color_patch[:] = [R, G, B]

    color_text = f"{cname} | RGB ({R},{G},{B})"

    return filtered, color_patch, color_text

# ---------- UI ----------
with gr.Blocks(theme='waqas700297/vicky') as demo:
    gr.Markdown("<h1 style='color:#FFFFFF'>Color Blindness Simulator</h1>")
# Dark Mode CSS
    gr.HTML("""
    <style>
        body, .gradio-container {
            background-color: #227ab3 !important;
            color: #e0e0e0 !important;
        }
        .gr-button, .gr-dropdown, .gr-textbox, .gr-image {
            background-color: #1e1e1e !important;
            color: #e0e0e0 !important;
            border-color: #333 !important;
        }
        .gr-button:hover {
            background-color: #333 !important;
        }
        .gr-markdown {
            color: #ffffff !important;
        }
    </style>
    """)

    mode = gr.Dropdown(
        ["Protanopia","Deuteranopia","Tritanopia"],
        value="Protanopia",
        label="Color Blindness Type"
    )

    with gr.Row():
        image = gr.Image(
            type="numpy",
            label="Upload Image and Click Pixel",
            interactive=True,
            sources=["upload"]
        )
        output_img = gr.Image(label="Filtered Image")
        image.select(get_pixel)
        color_display = gr.Image(label="Selected Color")
    color_info = gr.Textbox(label="Selected Color Info")

    process_btn = gr.Button("Process Image")
    process_btn.click(
        fn=process_image,
        inputs=[image, mode],
        outputs=[output_img, color_display, color_info]
    )

demo.launch()
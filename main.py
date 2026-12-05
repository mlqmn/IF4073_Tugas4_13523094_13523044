from functools import lru_cache
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
import joblib
from PIL import Image, ImageTk

from recognition import CARD_HOG, CORNER_HOG, GESTURE_HOG, MODELS, TASKS, hog_view, predict, read_image


GESTURES = {"rock": "Batu", "paper": "Kertas", "scissors": "Gunting"}


@lru_cache
def load_model(task):
    return joblib.load(MODELS / f"{task}.joblib")


def show_image(label, image):
    if image is None:
        label.configure(image="", text="Belum ada citra")
        label.photo = None
        return
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    view = Image.fromarray(image)
    view.thumbnail((414, 355))
    label.photo = ImageTk.PhotoImage(view)
    label.configure(image=label.photo, text="")


def main():
    cv2.setNumThreads(1)
    root = tk.Tk()
    root.title("Pengenalan Objek · IF4073")
    root.minsize(900, 580)
    root.configure(background="#eaf0f7")

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TFrame", background="#eaf0f7")
    style.configure("TLabel", background="#eaf0f7", foreground="#1c2c43", font=("Segoe UI", 10))
    style.configure("Title.TLabel", font=("Segoe UI", 23, "bold"))
    style.configure("Result.TLabel", font=("Segoe UI", 14, "bold"))
    style.configure("Image.TLabel", background="#ffffff", anchor="center")
    style.configure("Run.TButton", background="#206aba", foreground="white", padding=(14, 7))
    style.map("Run.TButton", background=[("disabled", "#8296af"), ("active", "#185798")])

    frame = ttk.Frame(root, padding=22)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(4, weight=1)
    ttk.Label(frame, text="Pengenalan objek", style="Title.TLabel").grid(row=0, column=0, sticky="w")

    controls = ttk.Frame(frame)
    controls.grid(row=1, column=0, sticky="ew", pady=(14, 5))
    controls.columnconfigure(4, weight=1)
    ttk.Label(controls, text="Masalah").grid(row=0, column=0, sticky="w")
    ttk.Label(controls, text="Metode").grid(row=0, column=2, sticky="w", padx=(14, 0))
    task_list = ttk.Combobox(controls, values=list(TASKS.values()), state="readonly", width=26)
    task_list.grid(row=1, column=0, sticky="w", pady=4)
    task_list.current(0)
    method_list = ttk.Combobox(controls, values=["Klasik · HOG + SVM"], state="readonly", width=22)
    method_list.grid(row=1, column=2, sticky="w", padx=(14, 0))
    method_list.current(0)

    file_name = tk.StringVar(value="Pilih sebuah citra untuk memulai.")
    ttk.Label(frame, textvariable=file_name).grid(row=2, column=0, sticky="w")
    result = tk.StringVar(value="Hasil pengenalan")
    ttk.Label(frame, textvariable=result, style="Result.TLabel").grid(row=3, column=0, sticky="w", pady=(12, 8))

    previews = ttk.Frame(frame)
    previews.grid(row=4, column=0, sticky="nsew")
    previews.columnconfigure((0, 1), weight=1, uniform="preview")
    previews.rowconfigure(1, weight=1)
    ttk.Label(previews, text="Citra masukan").grid(row=0, column=0, sticky="w", pady=(0, 6))
    stage_controls = ttk.Frame(previews)
    stage_controls.grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=(0, 6))
    stage_controls.columnconfigure(0, weight=1)
    stage = ttk.Combobox(stage_controls, state="disabled")
    stage.set("Pemrosesan antara")
    stage.grid(row=0, column=0, sticky="ew")
    original = ttk.Label(previews, style="Image.TLabel")
    original.grid(row=1, column=0, sticky="nsew")
    processed = ttk.Label(previews, style="Image.TLabel")
    processed.grid(row=1, column=1, sticky="nsew", padx=(10, 0))
    show_image(original, None)
    show_image(processed, None)
    image = None
    stages = {}

    def show_stage(_event=None):
        show_image(processed, stages.get(stage.get()))

    def save_stage():
        selected = stages.get(stage.get())
        if selected is None:
            return
        filename = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG", "*.png")],
            initialfile=f"{Path(file_name.get()).stem} - {stage.get()}.png",
        )
        if filename:
            try:
                _, encoded = cv2.imencode(".png", selected)
                Path(filename).write_bytes(encoded.tobytes())
            except (OSError, cv2.error) as error:
                from tkinter import messagebox
                messagebox.showerror("Gagal menyimpan citra", str(error))

    save_button = ttk.Button(stage_controls, text="Simpan PNG", command=save_stage, state="disabled")
    save_button.grid(row=0, column=1, padx=(6, 0))
    stage.bind("<<ComboboxSelected>>", show_stage)

    def clear_result(_event=None):
        result.set("Hasil pengenalan")
        stages.clear()
        stage.configure(values=(), state="disabled")
        stage.set("Pemrosesan antara")
        save_button.configure(state="disabled")
        show_image(processed, None)

    def choose_image():
        filename = filedialog.askopenfilename(filetypes=[
            ("Citra", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"), ("Semua berkas", "*.*")
        ])
        if not filename:
            return
        nonlocal image
        path = Path(filename)
        clear_result()
        try:
            image = read_image(path)
            file_name.set(path.name)
        except (OSError, ValueError) as error:
            image = None
            file_name.set(str(error))
        show_image(original, image)
        run_button.configure(state="normal" if image is not None else "disabled")

    def recognize():
        clear_result()
        task = list(TASKS)[task_list.current()]
        try:
            model = load_model(task)
            prediction = predict(task, model, image)
        except FileNotFoundError:
            result.set("Artefak model tidak ditemukan.")
            return
        except (OSError, ValueError, cv2.error) as error:
            result.set(f"Gagal memproses citra. {error}")
            return
        stages[prediction.caption] = prediction.preview
        for name, view in prediction.stages.items():
            stages[name] = view
            if name.startswith("Masukan HOG"):
                descriptor = {(64, 64): GESTURE_HOG, (96, 64): CARD_HOG, (48, 32): CORNER_HOG}[view.shape]
                stages[name.replace("Masukan", "Visualisasi", 1)] = hog_view(view, descriptor)
        stage.configure(values=list(stages), state="readonly")
        stage.current(0)
        save_button.configure(state="normal")
        show_stage()
        label = GESTURES.get(prediction.label, prediction.label) or "Pengenalan gagal"
        result.set(f"{label}  ·  {prediction.milliseconds:.2f} ms")

    ttk.Button(controls, text="Pilih citra", command=choose_image).grid(row=1, column=5, padx=6)
    run_button = ttk.Button(controls, text="Kenali", style="Run.TButton", command=recognize, state="disabled")
    run_button.grid(row=1, column=6)
    task_list.bind("<<ComboboxSelected>>", clear_result)
    root.mainloop()


if __name__ == "__main__":
    main()

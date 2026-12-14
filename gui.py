from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import ImageTk

from recognition import METHODS, TASKS, read_image, recognize, to_pil_image, write_png


GESTURES = {"rock": "Batu", "paper": "Kertas", "scissors": "Gunting"}


def show_image(label, image):
    if image is None:
        label.configure(image="", text="Belum ada citra")
        label.photo = None
        return
    view = to_pil_image(image)
    view.thumbnail((390, 355))
    label.photo = ImageTk.PhotoImage(view, master=label)
    label.configure(image=label.photo, text="")


class RecognitionApp(ttk.Frame):
    def __init__(self, root):
        super().__init__(root, padding=24)
        self.image = None
        self.image_path = None
        self.file_name = tk.StringVar(master=self, value="Belum ada berkas dipilih")
        self.result = tk.StringVar(master=self, value="—")

        self.configure_styles()
        self.pack(fill="both", expand=True)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)

        ttk.Label(self, text="Pengenalan Objek", style="Title.TLabel").grid(row=0, sticky="w")
        ttk.Label(self, text="IF4073  ·  Metode klasik dan YOLO", style="Muted.TLabel").grid(
            row=1, sticky="w", pady=(2, 18)
        )
        self.build_controls()
        self.build_previews()

        summary = ttk.Frame(self, style="Panel.TFrame", padding=(16, 10))
        summary.grid(row=4, sticky="ew", pady=(14, 0))
        ttk.Label(summary, text="Hasil pengenalan", style="Panel.TLabel").pack(side="left")
        ttk.Label(summary, textvariable=self.result, style="Result.TLabel").pack(side="right")

    def configure_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background="#eef2f7")
        style.configure("TLabel", background="#eef2f7", foreground="#17283e", font=("Segoe UI", 10))
        style.configure("Muted.TLabel", foreground="#4d6077")
        style.configure("Title.TLabel", font=("Segoe UI", 24, "bold"))
        style.configure("Panel.TFrame", background="#ffffff")
        style.configure("Panel.TLabel", background="#ffffff")
        style.configure("Heading.TLabel", background="#ffffff", font=("Segoe UI", 11, "bold"))
        style.configure("Result.TLabel", background="#ffffff", font=("Segoe UI", 12, "bold"))
        style.configure("Preview.TLabel", background="#f4f6fa", foreground="#4d6077", anchor="center")
        style.configure("TButton", padding=(10, 6))
        style.configure("Primary.TButton", background="#206aba", foreground="#ffffff")
        style.map("Primary.TButton", background=[("disabled", "#78889b"), ("active", "#185798")])

    def build_controls(self):
        controls = ttk.Frame(self, style="Panel.TFrame", padding=14)
        controls.grid(row=2, sticky="ew", pady=(0, 14))
        controls.columnconfigure(2, weight=1)

        ttk.Label(controls, text="Jenis objek", style="Panel.TLabel").grid(row=0, column=0, sticky="w")
        self.task_list = ttk.Combobox(controls, values=list(TASKS.values()), state="readonly", width=25)
        self.task_list.grid(row=1, column=0, sticky="w", padx=(0, 12))
        self.task_list.current(0)
        self.task_list.bind("<<ComboboxSelected>>", self.clear_result)

        ttk.Label(controls, text="Metode", style="Panel.TLabel").grid(row=0, column=1, sticky="w")
        self.method_list = ttk.Combobox(controls, values=list(METHODS.values()), state="readonly", width=20)
        self.method_list.grid(row=1, column=1, sticky="w", padx=(0, 12))
        self.method_list.current(0)
        self.method_list.bind("<<ComboboxSelected>>", self.clear_result)

        ttk.Label(
            controls, textvariable=self.file_name, style="Panel.TLabel", width=1, anchor="w"
        ).grid(row=1, column=2, sticky="ew", padx=(0, 12))
        ttk.Button(controls, text="Pilih Citra", command=self.choose_image).grid(row=1, column=3)
        self.run_button = ttk.Button(
            controls, text="Kenali", style="Primary.TButton", command=self.recognize, state="disabled"
        )
        self.run_button.grid(row=1, column=4, padx=(8, 0))

    def build_previews(self):
        previews = ttk.Frame(self)
        previews.grid(row=3, sticky="nsew")
        previews.columnconfigure((0, 1), weight=1, uniform="preview")
        previews.rowconfigure(0, weight=1)

        original_panel = ttk.Frame(previews, style="Panel.TFrame", padding=12)
        original_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        ttk.Label(original_panel, text="Citra masukan", style="Heading.TLabel").pack(anchor="w")
        self.original = ttk.Label(original_panel, style="Preview.TLabel")
        self.original.pack(fill="both", expand=True, pady=(8, 0))

        processed_panel = ttk.Frame(previews, style="Panel.TFrame", padding=12)
        processed_panel.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        ttk.Label(processed_panel, text="Tahap pemrosesan", style="Heading.TLabel").pack(anchor="w")
        self.processed = ttk.Label(processed_panel, style="Preview.TLabel")
        self.processed.pack(fill="both", expand=True, pady=(8, 0))

        stage_controls = ttk.Frame(processed_panel, style="Panel.TFrame")
        stage_controls.pack(fill="x", pady=(8, 0))
        self.save_button = ttk.Button(
            stage_controls, text="Simpan PNG", command=self.save_stage, state="disabled"
        )
        self.save_button.pack(side="right", padx=(8, 0))
        self.stage = ttk.Combobox(stage_controls, state="disabled", width=1)
        self.stage.pack(side="left", fill="x", expand=True)
        self.stage.bind("<<ComboboxSelected>>", self.show_stage)

        show_image(self.original, None)
        self.clear_result()

    def show_stage(self, _event=None):
        show_image(self.processed, self.stages.get(self.stage.get()))

    def save_stage(self):
        selected = self.stages.get(self.stage.get())
        if selected is None:
            return
        filename = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
            initialfile=f"{self.image_path.stem} - {self.stage.get()}.png",
        )
        if filename:
            try:
                write_png(Path(filename), selected)
            except OSError as error:
                messagebox.showerror("Gagal menyimpan citra", str(error), parent=self)

    def clear_result(self, _event=None):
        self.result.set("—")
        self.stages = {}
        self.stage.configure(values=(), state="disabled")
        self.stage.set("Pilih tahap")
        self.save_button.configure(state="disabled")
        self.show_stage()

    def choose_image(self):
        filename = filedialog.askopenfilename(
            parent=self,
            filetypes=[("Citra", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"), ("Semua berkas", "*.*")],
        )
        if not filename:
            return
        path = Path(filename)
        self.clear_result()
        try:
            self.image = read_image(path)
            self.image_path = path
            self.file_name.set(path.name)
        except (OSError, ValueError) as error:
            self.image = None
            self.image_path = None
            self.file_name.set(path.name)
            messagebox.showerror("Gagal membuka citra", str(error), parent=self)
        show_image(self.original, self.image)
        self.run_button.configure(state="normal" if self.image is not None else "disabled")

    def recognize(self):
        self.clear_result()
        task = list(TASKS)[self.task_list.current()]
        method = list(METHODS)[self.method_list.current()]
        try:
            prediction = recognize(task, self.image, method)
        except FileNotFoundError as error:
            self.result.set(f"Artefak model tidak ditemukan: {Path(error.filename or str(error)).name}")
            return
        except (OSError, ValueError) as error:
            self.result.set(f"Gagal memproses citra. {error}")
            return

        self.stages = prediction.stages
        self.stage.configure(values=list(self.stages), state="readonly")
        self.stage.current(0)
        self.save_button.configure(state="normal")
        self.show_stage()
        label = GESTURES.get(prediction.label, prediction.label) or "Pengenalan gagal"
        self.result.set(f"{label}  ·  {prediction.milliseconds:.2f} ms")


def run():
    root = tk.Tk()
    root.title("Pengenalan Objek · IF4073")
    root.geometry("1000x680")
    root.minsize(880, 590)
    RecognitionApp(root)
    root.mainloop()

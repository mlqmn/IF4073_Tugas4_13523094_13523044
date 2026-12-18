# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "gdown==5.2.0",
#     "joblib==1.5.2",
#     "marimo",
#     "numpy==2.2.6",
#     "opencv-python==4.12.0.88",
#     "pillow==11.3.0",
#     "pyyaml==6.0.2",
#     "scikit-learn==1.7.1",
#     "threadpoolctl==3.8.0",
#     "ultralytics==8.4.123",
# ]
# ///

import marimo

__generated_with = "0.17.0"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    mo.md(
        """
    # Training YOLO IF4073 Tugas 4 :D

    Cm buat training YOLO (train set) dan memilih confidence threshold (valid set) lewat `yolo.py` soalnya laptopku kentang :v
    Pastikan udh pake GPU, terus jalankan semua sel. Yey beres :D
        """
    )
    return (mo,)


@app.cell
def _():
    import torch

    device = "0" if torch.cuda.is_available() else "cpu"
    print(torch.__version__, "|", torch.cuda.get_device_name(0) if device == "0" else "TIDAK ADA GPU")
    return (device,)


@app.cell
def _():
    from io import BytesIO
    from pathlib import Path
    import sys
    from urllib.request import urlopen
    import zipfile

    WORK = Path("yolo-work").resolve()
    REPO = WORK / "IF4073_Tugas4_13523094_13523044-main"
    if not REPO.exists():
        _source = "https://github.com/mlqmn/IF4073_Tugas4_13523094_13523044/archive/refs/heads/main.zip"
        with urlopen(_source) as _response:
            zipfile.ZipFile(BytesIO(_response.read())).extractall(WORK)
    sys.path.insert(0, str(REPO))
    print(REPO)
    return Path, REPO, WORK, zipfile


@app.cell
def _(REPO, WORK, zipfile):
    import gdown

    DATASET = REPO / "data" / "IF4073-Tugas4-Dataset"
    if not (DATASET / "playing-cards" / "data.yaml").exists():
        _archive = WORK / "IF4073-Tugas4-Dataset.zip"
        if not _archive.exists():
            gdown.download(id="1sTB3JpPP7eVHg7659SNgtWsWFWUbVuyT", output=str(_archive), quiet=False)
        with zipfile.ZipFile(_archive) as _source:
            # Test set tidak dibutuhkan untuk training maupun pemilihan threshold
            _members = [name for name in _source.namelist() if "/test/" not in name]
            _source.extractall(REPO / "data", _members)
        _archive.unlink()
    for _task in ("rock-paper-scissors", "playing-cards"):
        print(_task, {_split: len(list((DATASET / _task / _split / "images").iterdir())) for _split in ("train", "valid")})
    return (DATASET,)


@app.cell
def _(DATASET, device):
    import yolo

    assert yolo.DATASET == DATASET

    # Gestur dulu karena jauh lebih cepat; artefaknya sudah tersimpan walau kartu belum selesai
    for _task in ("rock-paper-scissors", "playing-cards"):
        yolo.train(_task, "yolo26n.pt", epochs=100, imgsz=640, batch=32, device=device, workers=4)
    MODELS = yolo.MODELS
    return (MODELS,)


@app.cell
def _(MODELS, Path, REPO, mo, zipfile):
    _output = Path("yolo-artifacts.zip").resolve()
    with zipfile.ZipFile(_output, "w", zipfile.ZIP_DEFLATED) as _target:
        for _path in sorted(MODELS.glob("*-yolo.*")):
            _target.write(_path, _path.relative_to(REPO))
        for _path in sorted((REPO / "runs").rglob("*")):
            if _path.is_file() and _path.suffix in {".csv", ".png", ".jpg", ".yaml"}:
                _target.write(_path, _path.relative_to(REPO))
    mo.download(data=_output.read_bytes(), filename=_output.name, label=f"Unduh {_output.name}")
    return


if __name__ == "__main__":
    app.run()

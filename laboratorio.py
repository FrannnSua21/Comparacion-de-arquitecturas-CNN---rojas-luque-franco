import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"
GITHUB_URL = "https://github.com/FrannnSua21/Comparacion-de-arquitecturas-CNN---rojas-luque-franco"
NAMES = {
    "E01": "MobileNetV2",
    "E02": "VGG11",
    "E03": "ConvNeXt-Tiny",
    "E04": "MobileNetV2",
    "E05": "VGG11",
    "E06": "ConvNeXt-Tiny",
    "E07": "ConvNeXt-Tiny · kernel 3×3",
}
CLASSES = {
    "airplane": "Avión",
    "automobile": "Automóvil",
    "bird": "Ave",
    "cat": "Gato",
    "deer": "Ciervo",
    "dog": "Perro",
    "frog": "Rana",
    "horse": "Caballo",
    "ship": "Barco",
    "truck": "Camión",
}

st.set_page_config(
    page_title="Laboratorio CNN",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    .stApp {background: linear-gradient(145deg, #f8fbff 0%, #f1f6fa 55%, #edf5f2 100%);}
    [data-testid="stSidebar"] {background: #102a43;}
    [data-testid="stSidebar"] * {color: #f3f7fb;}
    [data-testid="stSidebar"] a {color: #9de1d2;}
    .hero {
        padding: 1.5rem 1.8rem; border-radius: 18px; color: white;
        background: linear-gradient(115deg, #102a43, #146b63);
        margin-bottom: 1.3rem;
    }
    .hero h1 {color: white; margin: 0 0 .35rem 0;}
    .hero p {color: #d6e8ed; margin: 0;}
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e2eaf0; padding: 1rem;
        border-radius: 14px; box-shadow: 0 3px 12px #16324f0d;
    }
    div.stButton > button[kind="primary"] {
        background: #146b63; border-color: #146b63;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("Laboratorio CNN")
st.sidebar.caption("Comparación de arquitecturas · CIFAR-10")
page = st.sidebar.radio(
    "Navegación",
    ["Inicio", "Experimentos", "Comparación", "Clasificar imagen"],
)
st.sidebar.divider()
st.sidebar.markdown(f"[Ver proyecto en GitHub]({GITHUB_URL})")
st.sidebar.caption("Universidad Nacional del Altiplano")

metrics = {
    path.parent.name: json.loads(path.read_text(encoding="utf-8"))
    for path in (ROOT / "results").glob("E*/metrics.json")
}


def campaign_active():
    import psutil

    for process in psutil.process_iter(["cmdline", "cwd"]):
        try:
            args = process.info.get("cmdline") or []
            cwd = process.info.get("cwd")
            if (
                cwd
                and "train" in args
                and any(Path(arg).name.lower() == "main.py" for arg in args)
                and Path(cwd).resolve() == ROOT
            ):
                return True
        except (psutil.Error, OSError):
            continue
    return False


def regime(run_id):
    return "Transferencia" if run_id in ("E04", "E05", "E06") else "Desde cero"


def history(run_id):
    path = ROOT / "results" / run_id / "history.json"
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_json(path)
    except ValueError:
        return pd.DataFrame()


def show_hero(title, subtitle):
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


if page == "Inicio":
    show_hero(
        "Comparación de arquitecturas CNN",
        "Explora resultados y experimentos con MobileNetV2, VGG11 y ConvNeXt-Tiny.",
    )
    cols = st.columns(3)
    for col, label, value in zip(
        cols,
        ["Experimentos evaluados", "Imágenes de entrenamiento", "Épocas por experimento"],
        [f"{len(metrics)} / 7", "5 000", 2],
    ):
        col.metric(label, value, border=True)

    st.subheader("Estado de la campaña")
    rows = []
    for run_id, architecture in NAMES.items():
        run_history = history(run_id)
        status = (
            "Evaluado"
            if run_id in metrics
            else f"{len(run_history)} épocas registradas"
            if len(run_history)
            else "Pendiente"
        )
        rows.append(
            {
                "Experimento": run_id,
                "Arquitectura": architecture,
                "Inicialización": regime(run_id),
                "Estado": status,
            }
        )
    st.dataframe(rows, hide_index=True, width="stretch")
    if st.button("Actualizar estado"):
        st.rerun()

elif page == "Experimentos":
    show_hero(
        "Explorar un experimento",
        "Consulta curvas de aprendizaje y ejecuta los modelos pendientes.",
    )
    run_id = st.selectbox(
        "Modelo y configuración",
        list(NAMES),
        format_func=lambda key: f"{key} · {NAMES[key]} · {regime(key)}",
    )
    checkpoint = ROOT / "checkpoints" / f"{run_id}.pth"
    with st.expander("Ejecutar este experimento"):
        st.write(
            "El entrenamiento guarda el historial por época y conserva "
            "el mejor checkpoint de validación."
        )
        if st.button(
            "Iniciar entrenamiento",
            type="primary",
            disabled=checkpoint.exists() or campaign_active(),
        ):
            log_path = ROOT / "entrenamiento.log"
            try:
                with log_path.open("a", encoding="utf-8") as log:
                    subprocess.Popen(
                        [sys.executable, "-u", str(ROOT / "main.py"), "train", "--run", run_id],
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env={**os.environ, "TORCH_HOME": str(ROOT / "weights")},
                    )
                st.success("Entrenamiento iniciado.")
            except OSError as error:
                st.error(f"No se pudo iniciar el entrenamiento: {error}")

    run_history = history(run_id)
    if len(run_history):
        left, right = st.columns(2)
        left.subheader("Exactitud")
        left.line_chart(run_history.set_index("epoch")[["train_accuracy", "val_accuracy"]])
        right.subheader("Pérdida")
        right.line_chart(run_history.set_index("epoch")[["train_loss", "val_loss"]])
    else:
        st.info("Las curvas aparecen al finalizar la primera época.")

    confusion = ROOT / "results" / run_id / "confusion.png"
    if confusion.exists():
        st.image(str(confusion), caption=f"Matriz de confusión · {run_id}", width=620)
    st.caption("Protocolo común · lote 32 · entrada 64 × 64 · semilla 42 · precisión mixta CUDA")

elif page == "Comparación":
    show_hero(
        "Rendimiento y coste computacional",
        "Compara exactitud, métricas por clase, memoria y velocidad de inferencia.",
    )
    if metrics:
        frame = pd.DataFrame(metrics).T
        if "test_accuracy" in frame:
            st.subheader("Exactitud en el conjunto de prueba")
            st.bar_chart(frame["test_accuracy"].astype(float))
        columns = [
            "parameters",
            "layers",
            "train_accuracy",
            "test_accuracy",
            "precision",
            "recall",
            "f1",
            "training_seconds",
            "inference_ms",
            "ram_mib",
            "vram_mib",
        ]
        available = [column for column in columns if column in frame.columns]
        st.dataframe(frame[available].T, width="stretch")
    else:
        st.info("La tabla se completa al evaluar el primer checkpoint.")

else:
    show_hero(
        "Clasificar una imagen",
        "Prueba un modelo entrenado con una imagen propia o una muestra de CIFAR-10.",
    )
    available_runs = [
        run_id
        for run_id in NAMES
        if (ROOT / "checkpoints" / f"{run_id}.pth").exists()
    ]
    if not available_runs:
        st.info("La clasificación estará disponible al guardarse el primer modelo.")
    else:
        run_id = st.selectbox(
            "Modelo",
            available_runs,
            format_func=lambda key: f"{key} · {NAMES[key]}",
        )
        source = st.radio(
            "Origen de la imagen",
            ["Imagen de ejemplo", "Subir imagen"],
            horizontal=True,
        )
        selected_image = None
        temporary_path = None

        if source == "Imagen de ejemplo":
            samples = sorted(EXAMPLES.glob("*.png"))
            if samples:
                sample_by_name = {
                    CLASSES.get(path.stem, path.stem): path for path in samples
                }
                sample_label = st.selectbox("Ejemplos CIFAR-10", list(sample_by_name))
                selected_image = sample_by_name[sample_label]
                st.image(str(selected_image), caption=sample_label, width=260)
            else:
                st.warning("No hay imágenes de ejemplo disponibles.")
        else:
            upload = st.file_uploader(
                "Selecciona una imagen RGB",
                type=["png", "jpg", "jpeg", "bmp"],
            )
            if upload:
                selected_image = upload
                st.image(upload, caption=upload.name, width=260)

        if selected_image and st.button("Clasificar", type="primary"):
            try:
                suffix = (
                    selected_image.suffix
                    if isinstance(selected_image, Path)
                    else Path(selected_image.name).suffix or ".png"
                )
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as image_file:
                    temporary_path = Path(image_file.name)
                    image_file.write(
                        selected_image.read_bytes()
                        if isinstance(selected_image, Path)
                        else selected_image.getvalue()
                    )
                result = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "main.py"),
                        "predict",
                        "--run",
                        run_id,
                        "--image",
                        str(temporary_path),
                    ],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if result.returncode:
                    st.error("No se pudo clasificar la imagen.")
                    st.code(result.stderr or result.stdout)
                else:
                    st.success("Clasificación completada")
                    st.code(result.stdout)
            except OSError as error:
                st.error(f"No se pudo leer o clasificar la imagen: {error}")
            finally:
                if temporary_path and temporary_path.exists():
                    temporary_path.unlink()

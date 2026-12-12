"""Inferência em Vídeo Corrido com Esqueleto Anatômico Colorido (P1 - Matheus).

Função consumida pelo `app.py` (P3 - Daniel) e pelo Worker do Colab:
1. Extrai keypoints frame a frame em RAM (descartando pixels brutos após o desenho);
2. Gera janelas deslizantes `[W, T, F]` e roda o modelo campeão (`PoseTransformerEncoder`
   por padrão, mas aceita qualquer `BasePoseClassifier` registrado);
3. Suaviza as probabilidades por frame (média das janelas que cobrem cada frame);
4. Conta repetições via histerese no ângulo articular principal do exercício previsto
   (contagem auxiliar — o diagnóstico de qualidade vem da rede neural);
5. Renderiza o esqueleto: VERDE = execução limpa / VERMELHO = compensação detectada.

Modo `skeleton_only=True` renderiza o esqueleto sobre fundo neutro, sem nenhum pixel do aluno
(Privacidade por Design total para demonstrações públicas).
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.architectures import BasePoseClassifier, load_trained_checkpoint
from src.pose_extractor import (
    CLASS_NAMES,
    COCO_SKELETON_EDGES,
    DEFAULT_SEQ_LEN,
    JOINT_ANGLE_SPECS,
    NUM_KEYPOINTS,
    PoseFrameBackend,
    create_pose_backend,
    normalize_and_engineer_features,
)

# ==============================================================================
# Metadados de exercício, contagem e feedback biomecânico
# ==============================================================================

COLOR_CLEAN_BGR: tuple[int, int, int] = (60, 200, 60)
COLOR_ERROR_BGR: tuple[int, int, int] = (40, 40, 230)
COLOR_UNCERTAIN_BGR: tuple[int, int, int] = (0, 200, 255)

# Índice da feature de ângulo (0..7 em JOINT_ANGLE_SPECS) usado para contar repetições
_ANGLE_NAME_TO_POS: dict[str, int] = {name: i for i, (name, _, _, _) in enumerate(JOINT_ANGLE_SPECS)}
_ANGLE_FEATURE_OFFSET: int = NUM_KEYPOINTS * 2 + NUM_KEYPOINTS + NUM_KEYPOINTS * 2  # 85

EXERCISE_REP_ANGLES: dict[str, tuple[str, str]] = {
    "squat": ("angle_left_knee", "angle_right_knee"),
    "curl": ("angle_left_elbow", "angle_right_elbow"),
    "pushup": ("angle_left_elbow", "angle_right_elbow"),
}
# Limiares de histerese em ângulo normalizado (theta / pi): flexionado < low, estendido > high
EXERCISE_HYSTERESIS: dict[str, tuple[float, float]] = {
    "squat": (110.0 / 180.0, 155.0 / 180.0),
    "curl": (70.0 / 180.0, 140.0 / 180.0),
    "pushup": (100.0 / 180.0, 150.0 / 180.0),
}

FEEDBACK_BY_CLASS: dict[str, str] = {
    "squat_correto": "Agachamento limpo: boa profundidade e tronco estável. Mantenha o ritmo.",
    "squat_erro": (
        "Agachamento com compensação: desça até a coxa ficar paralela ao chão, mantenha o "
        "peito aberto e evite inclinar demais o tronco ou deixar os joelhos colapsarem."
    ),
    "curl_correto": "Rosca limpa: cotovelos fixos ao lado do tronco e amplitude completa.",
    "curl_erro": (
        "Rosca com 'roubo': trave os cotovelos junto ao corpo, não balance o tronco nem avance "
        "os ombros; se precisar de impulso, reduza a carga e complete a amplitude."
    ),
    "pushup_correto": "Flexão/Desenvolvimento limpo: corpo alinhado e amplitude completa.",
    "pushup_erro": (
        "Flexão/Desenvolvimento com desalinhamento: contraia abdômen e glúteos para manter "
        "quadril alinhado com ombros e tornozelos e desça até ~90° de cotovelo."
    ),
}


def exercise_of(class_name: str) -> str:
    """`squat_correto` -> `squat`."""
    return class_name.split("_", 1)[0]


def is_error_class(class_name: str) -> bool:
    return class_name.endswith("_erro")


# ==============================================================================
# Estruturas de resultado
# ==============================================================================


@dataclass
class RepetitionEvent:
    """Uma repetição detectada pela histerese articular e classificada pela rede."""

    index: int
    start_frame: int
    end_frame: int
    predicted_class: str
    confidence: float
    is_clean: bool


@dataclass
class VideoInferenceResult:
    """Saída completa consumida pelo `app.py` (P3) e pela análise de falhas no Notebook."""

    predicted_class: str
    predicted_exercise: str
    confidence: float
    class_probabilities: dict[str, float]
    feedback: str
    clean_reps: int
    cheat_reps: int
    repetitions: list[RepetitionEvent] = field(default_factory=list)
    frame_predictions: list[str] = field(default_factory=list)
    num_frames: int = 0
    num_windows: int = 0
    fps: float = 0.0
    annotated_video_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "predicted_exercise": self.predicted_exercise,
            "confidence": round(self.confidence, 4),
            "class_probabilities": {k: round(v, 4) for k, v in self.class_probabilities.items()},
            "feedback": self.feedback,
            "clean_reps": self.clean_reps,
            "cheat_reps": self.cheat_reps,
            "repetitions": [r.__dict__ for r in self.repetitions],
            "num_frames": self.num_frames,
            "num_windows": self.num_windows,
            "fps": round(self.fps, 2),
            "annotated_video_path": self.annotated_video_path,
        }


# ==============================================================================
# Núcleo de inferência
# ==============================================================================


def _window_starts(num_frames: int, seq_len: int, stride: int) -> list[int]:
    if num_frames <= seq_len:
        return [0]
    starts = list(range(0, num_frames - seq_len + 1, max(1, stride)))
    if starts[-1] != num_frames - seq_len:
        starts.append(num_frames - seq_len)
    return starts


@torch.no_grad()
def predict_frame_probabilities(
    model: BasePoseClassifier,
    features: np.ndarray,
    seq_len: int = DEFAULT_SEQ_LEN,
    stride: int = 8,
    device: torch.device | None = None,
    batch_size: int = 64,
) -> tuple[np.ndarray, int]:
    """Probabilidades por frame `[L, C]` pela média das janelas sobrepostas que o cobrem."""
    num_frames = features.shape[0]
    num_classes = model.num_classes
    if num_frames == 0:
        return np.zeros((0, num_classes), dtype=np.float32), 0

    dev = device or next(model.parameters()).device
    starts = _window_starts(num_frames, seq_len, stride)
    windows: list[np.ndarray] = []
    spans: list[tuple[int, int]] = []
    for s in starts:
        chunk = features[s : s + seq_len]
        if chunk.shape[0] < seq_len:
            src_t = np.linspace(0.0, 1.0, num=chunk.shape[0])
            dst_t = np.linspace(0.0, 1.0, num=seq_len)
            chunk = np.stack(
                [np.interp(dst_t, src_t, chunk[:, f]) for f in range(chunk.shape[1])], axis=-1
            ).astype(np.float32)
        windows.append(chunk)
        spans.append((s, min(num_frames, s + seq_len)))

    win_tensor = torch.from_numpy(np.stack(windows, axis=0)).float()
    probs_list: list[np.ndarray] = []
    model.eval()
    for i in range(0, win_tensor.shape[0], batch_size):
        batch = win_tensor[i : i + batch_size].to(dev)
        probs_list.append(torch.softmax(model(batch), dim=-1).float().cpu().numpy())
    win_probs = np.concatenate(probs_list, axis=0)

    acc = np.zeros((num_frames, num_classes), dtype=np.float32)
    cnt = np.zeros((num_frames, 1), dtype=np.float32)
    for (s, e), p in zip(spans, win_probs, strict=True):
        acc[s:e] += p
        cnt[s:e] += 1.0
    return acc / np.maximum(cnt, 1.0), len(spans)


def count_repetitions(
    features: np.ndarray,
    frame_probs: np.ndarray,
    exercise: str,
    min_rep_frames: int = 6,
) -> list[RepetitionEvent]:
    """Máquina de estados com histerese no ângulo médio bilateral do exercício previsto."""
    if features.shape[0] == 0 or exercise not in EXERCISE_REP_ANGLES:
        return []
    left_name, right_name = EXERCISE_REP_ANGLES[exercise]
    l_col = _ANGLE_FEATURE_OFFSET + _ANGLE_NAME_TO_POS[left_name]
    r_col = _ANGLE_FEATURE_OFFSET + _ANGLE_NAME_TO_POS[right_name]
    angle = 0.5 * (features[:, l_col] + features[:, r_col])
    # Suavização leve (média móvel de 5 frames) para reduzir jitter do detector
    kernel = np.ones(5, dtype=np.float32) / 5.0
    angle = np.convolve(np.pad(angle, (2, 2), mode="edge"), kernel, mode="valid")

    low, high = EXERCISE_HYSTERESIS[exercise]
    reps: list[RepetitionEvent] = []
    state = "extended" if angle[0] >= low else "flexed"
    rep_start = 0
    for t, a in enumerate(angle):
        if state == "extended" and a < low:
            state = "flexed"
            rep_start_flex = t
            if not reps or rep_start < rep_start_flex:
                rep_start = max(rep_start, 0)
        elif state == "flexed" and a > high:
            state = "extended"
            if t - rep_start >= min_rep_frames:
                seg = frame_probs[rep_start : t + 1].mean(axis=0)
                cls_idx = int(np.argmax(seg))
                cls_name = CLASS_NAMES[cls_idx]
                reps.append(
                    RepetitionEvent(
                        index=len(reps) + 1,
                        start_frame=int(rep_start),
                        end_frame=int(t),
                        predicted_class=cls_name,
                        confidence=float(seg[cls_idx]),
                        is_clean=not is_error_class(cls_name),
                    )
                )
            rep_start = t
    return reps


def draw_skeleton(
    canvas_bgr: np.ndarray,
    keypoints: np.ndarray,
    color_bgr: tuple[int, int, int],
    min_conf: float = 0.25,
    thickness: int = 3,
) -> np.ndarray:
    """Desenha arestas COCO-17 e articulações sobre o canvas (in-place) e o retorna."""
    for a, b in COCO_SKELETON_EDGES:
        if keypoints[a, 2] >= min_conf and keypoints[b, 2] >= min_conf:
            pa = (int(keypoints[a, 0]), int(keypoints[a, 1]))
            pb = (int(keypoints[b, 0]), int(keypoints[b, 1]))
            cv2.line(canvas_bgr, pa, pb, color_bgr, thickness, cv2.LINE_AA)
    for k in range(NUM_KEYPOINTS):
        if keypoints[k, 2] >= min_conf:
            center = (int(keypoints[k, 0]), int(keypoints[k, 1]))
            cv2.circle(canvas_bgr, center, thickness + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas_bgr, center, thickness + 1, color_bgr, -1, cv2.LINE_AA)
    return canvas_bgr


def _draw_hud(
    canvas: np.ndarray,
    class_name: str,
    confidence: float,
    clean_reps: int,
    cheat_reps: int,
    color: tuple[int, int, int],
) -> None:
    h, w = canvas.shape[:2]
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0, dst=canvas)
    status = "COMPENSACAO" if is_error_class(class_name) else "EXECUCAO LIMPA"
    cv2.putText(
        canvas, f"{class_name} ({confidence * 100:.0f}%) - {status}", (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, f"Reps limpas: {clean_reps} | Reps com roubo: {cheat_reps}", (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2, cv2.LINE_AA,
    )


class VideoPoseInferencer:
    """Orquestrador reutilizável (carrega modelo + extrator uma única vez)."""

    def __init__(
        self,
        model: BasePoseClassifier,
        pose_backend: PoseFrameBackend,
        seq_len: int | None = None,
        stride: int = 8,
        min_conf: float = 0.25,
        uncertainty_threshold: float = 0.45,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device).eval()
        self.pose_backend = pose_backend
        self.seq_len = seq_len or model.seq_len
        self.stride = stride
        self.min_conf = min_conf
        self.uncertainty_threshold = uncertainty_threshold

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        pose_backend_name: str = "yolo",
        yolo_weights: str = "yolo11n-pose.pt",
        device: str | None = None,
        **kwargs: Any,
    ) -> VideoPoseInferencer:
        model, _ = load_trained_checkpoint(checkpoint_path, device=device)
        backend = create_pose_backend(
            pose_backend_name,  # type: ignore[arg-type]
            yolo_weights=yolo_weights,
            device=device,
        )
        return cls(model=model, pose_backend=backend, device=device, **kwargs)

    def run(
        self,
        video_path: str | Path,
        output_path: str | Path | None = None,
        render: bool = True,
        skeleton_only: bool = False,
        max_frames: int | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> VideoInferenceResult:
        """Executa o pipeline completo em um vídeo novo (fora do dataset)."""
        path = Path(video_path)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Não foi possível abrir o vídeo: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        # Passo 1: keypoints em RAM (frames descartados imediatamente)
        kps: list[np.ndarray] = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                kps.append(self.pose_backend.extract_frame_keypoints(frame))
                del frame
                if progress_callback and total > 0:
                    progress_callback(0.6 * len(kps) / total)
                if max_frames is not None and len(kps) >= max_frames:
                    break
        finally:
            cap.release()

        raw_kp = (
            np.stack(kps, axis=0).astype(np.float32)
            if kps
            else np.zeros((0, NUM_KEYPOINTS, 3), dtype=np.float32)
        )
        features = normalize_and_engineer_features(raw_kp, min_conf=self.min_conf)

        # Passo 2: probabilidades por frame
        frame_probs, num_windows = predict_frame_probabilities(
            self.model, features, seq_len=self.seq_len, stride=self.stride, device=self.device
        )
        if frame_probs.shape[0] == 0:
            raise ValueError("Nenhuma pose detectada no vídeo enviado.")

        video_probs = frame_probs.mean(axis=0)
        top_idx = int(np.argmax(video_probs))
        top_class = CLASS_NAMES[top_idx]
        exercise = exercise_of(top_class)

        # Restringe a decisão por frame ao exercício dominante (correto vs. erro)
        ex_idx = [i for i, n in enumerate(CLASS_NAMES) if exercise_of(n) == exercise]
        restricted = np.zeros_like(frame_probs)
        restricted[:, ex_idx] = frame_probs[:, ex_idx]
        restricted /= np.maximum(restricted.sum(axis=1, keepdims=True), 1e-8)
        frame_cls = [CLASS_NAMES[int(i)] for i in restricted.argmax(axis=1)]

        reps = count_repetitions(features, restricted, exercise)
        clean = sum(1 for r in reps if r.is_clean)
        cheat = len(reps) - clean

        result = VideoInferenceResult(
            predicted_class=top_class,
            predicted_exercise=exercise,
            confidence=float(video_probs[top_idx]),
            class_probabilities={n: float(p) for n, p in zip(CLASS_NAMES, video_probs, strict=True)},
            feedback=FEEDBACK_BY_CLASS.get(top_class, ""),
            clean_reps=clean,
            cheat_reps=cheat,
            repetitions=reps,
            frame_predictions=frame_cls,
            num_frames=int(raw_kp.shape[0]),
            num_windows=num_windows,
            fps=fps,
        )

        # Passo 3: renderização do esqueleto colorido (segunda passada; frames não persistidos)
        if render:
            dst = Path(output_path) if output_path else Path(
                tempfile.NamedTemporaryFile(prefix="biopose_", suffix=".mp4", delete=False).name
            )
            result.annotated_video_path = str(
                self._render(path, dst, raw_kp, restricted, reps, fps, width, height,
                             skeleton_only, progress_callback)
            )
        if progress_callback:
            progress_callback(1.0)
        return result

    def _render(
        self,
        src: Path,
        dst: Path,
        raw_kp: np.ndarray,
        frame_probs: np.ndarray,
        reps: list[RepetitionEvent],
        fps: float,
        width: int,
        height: int,
        skeleton_only: bool,
        progress_callback: Callable[[float], None] | None,
    ) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        cap = None if skeleton_only else cv2.VideoCapture(str(src))
        n = raw_kp.shape[0]
        rep_end_frames = [r.end_frame for r in reps]
        try:
            for t in range(n):
                if cap is not None:
                    ok, canvas = cap.read()
                    if not ok or canvas is None:
                        break
                else:
                    canvas = np.full((height, width, 3), 30, dtype=np.uint8)

                cls_idx = int(np.argmax(frame_probs[t]))
                conf = float(frame_probs[t, cls_idx])
                cls_name = CLASS_NAMES[cls_idx]
                if conf < self.uncertainty_threshold:
                    color = COLOR_UNCERTAIN_BGR
                elif is_error_class(cls_name):
                    color = COLOR_ERROR_BGR
                else:
                    color = COLOR_CLEAN_BGR

                done = [r for r, e in zip(reps, rep_end_frames, strict=True) if e <= t]
                clean = sum(1 for r in done if r.is_clean)
                draw_skeleton(canvas, raw_kp[t], color, min_conf=self.min_conf)
                _draw_hud(canvas, cls_name, conf, clean, len(done) - clean, color)
                writer.write(canvas)
                del canvas
                if progress_callback and n > 0:
                    progress_callback(0.6 + 0.4 * (t + 1) / n)
        finally:
            writer.release()
            if cap is not None:
                cap.release()
        return dst


def run_video_inference(
    video_path: str | Path,
    checkpoint_path: str | Path = "models/pose_transformer_best.pt",
    output_path: str | Path | None = None,
    pose_backend_name: str = "yolo",
    skeleton_only: bool = False,
    device: str | None = None,
) -> VideoInferenceResult:
    """Atalho de alto nível para o `app.py` (P3): `vídeo -> (resultado, vídeo anotado)`."""
    inferencer = VideoPoseInferencer.from_checkpoint(
        checkpoint_path, pose_backend_name=pose_backend_name, device=device
    )
    return inferencer.run(video_path, output_path=output_path, skeleton_only=skeleton_only)

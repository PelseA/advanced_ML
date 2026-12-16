"""
Загрузка VoxLingua107 (dev), извлечение эмбеддингов через GigaAM-v4
и формирование train/val выборок с весами наград для RL.
"""
from collections import Counter
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from transformers import AutoModel

AUDIO_DIR = Path("/mnt/storage/pelse/voxlingua107_dev/audio")
CACHE_PATH = Path("output/gigaam_embeddings.pt")
TARGET_SR = 16000
MAX_AUDIO_SEC = 20.0  # Ограничиваем длину фрагмента до 20 сек для быстрой обработки на 1080 Ti


def _load_audio_16k(wav_path: Path) -> torch.Tensor:
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    wav = torch.from_numpy(audio)
    if sr != TARGET_SR:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
    max_len = int(TARGET_SR * MAX_AUDIO_SEC)
    if wav.numel() > max_len:
        wav = wav[:max_len]
    return wav


@torch.no_grad()
def extract_or_load_embeddings(
    audio_dir: Path = AUDIO_DIR,
    cache_path: Path = CACHE_PATH,
    device: str = "cuda",
) -> dict:
    """Извлекает эмбеддинги через энкодер GigaAM-v4 или загружает их из кэша."""
    if cache_path.exists():
        print(f"Загружаю готовые эмбеддинги из кэша: {cache_path}")
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    print("Загружаю модель ai-sage/GigaAM-v4 (revision='rnnt') ...")
    model = AutoModel.from_pretrained(
        "ai-sage/GigaAM-v4",
        revision="rnnt",
        trust_remote_code=True,
        low_cpu_mem_usage=False,
        device=device,
        fp16_encoder=False,
    ).eval()

    core_model = model.model
    wav_files = sorted(audio_dir.rglob("*.wav"))
    print(f"Извлекаю эмбеддинги для {len(wav_files)} аудиофайлов ...")

    embeddings = []
    languages = []
    paths = []

    for wav_path in tqdm(wav_files, desc="GigaAM-v4 Encoder"):
        wav = _load_audio_16k(wav_path).unsqueeze(0).to(device)
        length = torch.tensor([wav.shape[-1]], device=device)

        # Прогоняем через препроцессор и Conformer-энкодер внутри model.model
        features, feat_len = core_model.preprocessor(wav, length)
        encoded, enc_len = core_model.encoder(features, feat_len)
        # encoded имеет форму (B, D, T) -> усредняем по временной оси T
        emb = encoded.float().mean(dim=-1).squeeze(0).cpu()

        embeddings.append(emb)
        languages.append(wav_path.parent.name)
        paths.append(str(wav_path))

    emb_tensor = torch.stack(embeddings, dim=0)  # (N, D)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "embeddings": emb_tensor,
        "languages": languages,
        "paths": paths,
    }
    torch.save(payload, cache_path)
    print(f"Эмбеддинги сохранены в {cache_path} | Форма: {tuple(emb_tensor.shape)}")
    return payload


def prepare_rl_data(
    min_samples_per_class: int = 5,
    val_fraction: float = 0.2,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[dict, dict, list[str], torch.Tensor]:
    """
    Возвращает:
      train_data: {'X': Tensor, 'y': Tensor}
      val_data:   {'X': Tensor, 'y': Tensor}
      classes:    список кодов языков
      reward_weights: тензор весов наград для каждого класса (редкие классы -> выше награда)
    """
    payload = extract_or_load_embeddings(device=device)
    X_all: torch.Tensor = payload["embeddings"]
    langs_all: list[str] = payload["languages"]

    counts = Counter(langs_all)
    valid_langs = sorted([lang for lang, c in counts.items() if c >= min_samples_per_class])
    lang_to_id = {lang: i for i, lang in enumerate(valid_langs)}

    keep_idx = [i for i, lang in enumerate(langs_all) if lang in lang_to_id]
    X = X_all[keep_idx]
    y = np.array([lang_to_id[langs_all[i]] for i in keep_idx], dtype=np.int64)

    # L2-нормализация эмбеддингов для стабильного обучения сетей и RL-политики
    X = torch.nn.functional.normalize(X, p=2, dim=-1)

    X_train, X_val, y_train, y_val = train_test_split(
        X.numpy(), y, test_size=val_fraction, random_state=seed, stratify=y
    )

    # Веса наград: редкие классы получают повышенную награду (sqrt inverse frequency)
    train_counts = np.bincount(y_train, minlength=len(valid_langs))
    inv_sqrt = (train_counts.max() / np.maximum(train_counts, 1)) ** 0.5
    reward_weights = torch.tensor(inv_sqrt, dtype=torch.float32)

    print(f"Отфильтровано классов (>= {min_samples_per_class} записей): {len(valid_langs)}")
    print(f"Train: {len(y_train)} | Val: {len(y_val)} | Размерность эмбеддинга: {X.shape[1]}")
    print(f"Диапазон весов наград RL: min={reward_weights.min():.2f} (частые), max={reward_weights.max():.2f} (редкие)")

    train_data = {"X": torch.tensor(X_train, dtype=torch.float32), "y": torch.tensor(y_train, dtype=torch.long)}
    val_data = {"X": torch.tensor(X_val, dtype=torch.float32), "y": torch.tensor(y_val, dtype=torch.long)}
    return train_data, val_data, valid_langs, reward_weights

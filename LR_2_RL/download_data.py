"""Скачивает и распаковывает VoxLingua107 (dev) в /mnt/storage/pelse/voxlingua107_dev."""
import shutil
import tarfile
from pathlib import Path
from huggingface_hub import snapshot_download

DATA_DIR = Path("/mnt/storage/pelse/voxlingua107_dev")
DATA_DIR.mkdir(parents=True, exist_ok=True)

REPO_ID = "TalTechNLP/voxlingua107_wds"


def organize_unknown_folder(audio_dir: Path):
    """Если файлы лежат в audio/unknown/<lang>-<id>.wav, раскладывает их по audio/<lang>/."""
    unknown_dir = audio_dir / "unknown"
    if not unknown_dir.exists():
        return
    moved = 0
    for wav_path in unknown_dir.glob("*.wav"):
        lang = wav_path.stem.split("-", 1)[0] if "-" in wav_path.stem else "unknown"
        if lang != "unknown":
            target_dir = audio_dir / lang
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(wav_path), str(target_dir / wav_path.name))
            moved += 1
    if moved > 0:
        print(f"Разложено по папкам языков из unknown/: {moved} файлов")
    if not any(unknown_dir.iterdir()):
        unknown_dir.rmdir()


def main():
    audio_dir = DATA_DIR / "audio"
    extracted_marker = DATA_DIR / ".extracted_ok"

    if extracted_marker.exists():
        organize_unknown_folder(audio_dir)
        wav_count = len(list(audio_dir.rglob("*.wav")))
        print(f"Датасет уже скачан и распакован в {DATA_DIR} (файлов .wav: {wav_count})")
        return

    print(f"Скачиваю папку dev/ из {REPO_ID} в {DATA_DIR} ...")
    snapshot_dir = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        allow_patterns=["dev/*", "*dev*.tar"],
        local_dir=str(DATA_DIR / "raw_hf"),
    )

    tar_files = sorted(Path(snapshot_dir).rglob("*.tar"))
    if not tar_files:
        raise FileNotFoundError(f"Не найдены .tar файлы в {snapshot_dir}")

    print(f"Найдено архивов: {len(tar_files)}. Распаковываю аудио по папкам языков ...")
    saved = 0

    for tar_path in tar_files:
        with tarfile.open(tar_path, "r") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                p = Path(member.name)
                if p.suffix == ".wav":
                    stem = p.stem
                    lang = stem.split("-", 1)[0] if "-" in stem else "unknown"
                    lang_dir = audio_dir / lang
                    lang_dir.mkdir(parents=True, exist_ok=True)
                    out_wav = lang_dir / f"{stem}.wav"
                    if not out_wav.exists():
                        f_wav = tar.extractfile(member)
                        if f_wav is not None:
                            out_wav.write_bytes(f_wav.read())
                    saved += 1

    extracted_marker.touch()
    print(f"Готово! Распаковано {saved} аудиофайлов в {audio_dir}")


if __name__ == "__main__":
    main()

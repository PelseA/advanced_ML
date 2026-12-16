"""Дополняет редкие классы (где < 5 записей) примерами из train-части VoxLingua107."""
import io
import tarfile
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

AUDIO_DIR = Path("/mnt/storage/pelse/voxlingua107_dev/audio")
REPO_ID = "TalTechNLP/voxlingua107_wds"
MIN_SAMPLES = 5

def main():
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset")

    for lang_dir in sorted(AUDIO_DIR.iterdir()):
        if not lang_dir.is_dir():
            continue
        lang = lang_dir.name
        existing = list(lang_dir.glob("*.wav"))
        need = MIN_SAMPLES - len(existing)
        if need <= 0:
            continue

        print(f"Язык '{lang}': есть {len(existing)}, нужно добавить {need} ...")
        # Ищем первый tar-архив в train для этого языка
        candidates = [f for f in repo_files if f.startswith(f"train/{lang}/") and f.endswith(".tar")]
        if not candidates:
            print(f"  [!] Не найдены train-архивы для '{lang}'")
            continue

        tar_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=candidates[0],
            repo_type="dataset",
        )

        added = 0
        with tarfile.open(tar_path, "r") as tar:
            for member in tar.getmembers():
                if not member.isfile() or not member.name.endswith(".wav"):
                    continue
                fname = Path(member.name).name
                out_path = lang_dir / f"extra_{fname}"
                if out_path.exists():
                    continue
                f_wav = tar.extractfile(member)
                if f_wav is not None:
                    out_path.write_bytes(f_wav.read())
                    added += 1
                    if added >= need:
                        break
        print(f"  Добавлено {added} файлов для '{lang}' (теперь всего: {len(list(lang_dir.glob('*.wav')))})")

if __name__ == "__main__":
    main()

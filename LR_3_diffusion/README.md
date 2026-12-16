# LR_3_diffusion: Условная генерация изображений с помощью диффузионной модели (DDPM)

Лабораторная работа по дисциплине «Продвинутое машинное обучение».

## Постановка задачи
* **Датасет:** `Fashion-MNIST` (60 000 train / 10 000 test изображений 28×28, 10 классов одежды и обуви), нормализованный в диапазон `[-1, 1]`.
* **Baseline:** условный вариационный автоэнкодер (`Conditional VAE`).
* **Основная модель:** условная диффузионная модель **`Conditional U-Net DDPM`** (`T = 400` timesteps) с синусоидальными временными эмбеддингами (`SinusoidalTimeEmbedding`), FiLM-модуляцией (`scale + shift`) и поддержкой **Classifier-Free Guidance (CFG)**.
* **Метрики оценки:** точность внешнего CNN-классификатора на сгенерированных изображениях (**Classifier Accuracy Score — CAS**), уверенность в целевом классе (**Target Confidence**) и внутриклассовое разнообразие (**Intra-Class Diversity**).

## Структура проекта
```text
LR_3_diffusion/
├── download_data.py                    # Скачивание Fashion-MNIST в /mnt/storage/pelse/fashion_mnist
├── src/
│   ├── dataset.py                      # Подготовка DataLoader-ов в диапазоне [-1, 1]
│   └── model.py                        # EvalClassifier, Baseline CVAE, Conditional U-Net DDPM + CFG
├── notebooks/
│   └── 01_diffusion_experiments.ipynb  # Эксперименты, таблица метрик и визуализация timesteps
├── output/                             # Таблица summary_diffusion.csv и графики генерации
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Запуск проекта
```bash
docker compose up --build
```
Или локально в виртуальном окружении:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_data.py
jupyter lab --no-browser --port=8890
```

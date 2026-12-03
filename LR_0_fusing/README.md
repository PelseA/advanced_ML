# Обучение FusionModel (по умолчанию):
docker compose up --build

# Другая модель:
docker compose run --rm train python -m src.train --model image_only --epochs 4

# Посмотреть логи в реальном времени:
docker compose logs -f

Важный момент

Пути /mnt/storage/pelse/... в docker-compose.yml должны совпадать с путями в dataset.py. 
Если запускать на другой машине с другими путями — поправьте обе стороны (или сделайте объём с другим целевым путём внутри контейнера).
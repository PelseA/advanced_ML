FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

WORKDIR /app

# Python-зависимости (torch уже в базовом образе)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Код
COPY src/ ./src/
COPY download_data.py .

CMD ["python", "-m", "src.train", "--model", "fusion", "--epochs", "4", "--batch_size", "64"]
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN chmod +x ./entrypoint.sh

EXPOSE 8001

# Model (file .pkl) idealnya dipasang sebagai volume terpisah (lihat contoh
# docker-compose di README) supaya tidak hilang & tidak perlu training ulang
# setiap kali container di-rebuild.
CMD ["./entrypoint.sh"]

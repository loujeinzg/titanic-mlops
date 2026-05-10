# Image Python
FROM python:3.10

# Dossier de travail
WORKDIR /app

# Copier le projet
COPY . .

# Installer dépendances
RUN pip install --no-cache-dir -r requirements.txt

# Exposer port FastAPI
EXPOSE 8000

# Lancer l'API
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
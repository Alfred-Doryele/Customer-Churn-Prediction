# Docker image that serves the churn prediction API.
#
# Build:  docker build -t churn-api .
# Run:    docker run -p 8000:8000 churn-api
# Then open http://localhost:8000/docs

FROM python:3.11-slim

WORKDIR /app

# Install dependencies first, so Docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only what the API needs
COPY src/ src/
COPY models/ models/
COPY data/processed_data/cleaned_churn_data.csv data/processed_data/

# Retrain inside the image so the model matches the installed scikit-learn version
RUN python -m src.train

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]

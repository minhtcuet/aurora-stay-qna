
# Minimal Python base image
FROM python:3.13.15-slim

# Working directory inside the container
WORKDIR /app

# Copy the application files
COPY . .

# Upgrade pip and install dependencies
RUN pip install --no-cache-dir --upgrade pip
RUN pip install -r requirements.txt

# Run Streamlit on port 8501, reachable from outside the container
# (XSRF protection is disabled so the app works behind the Codespaces forwarded URL)
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.enableXsrfProtection=false"]

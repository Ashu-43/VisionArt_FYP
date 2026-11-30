# VisionArt — VS Code Setup & Run Guide

## 1. Backend Setup (Terminal 1)
```bash
cd visionart_backend
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver 8000
```
Backend will run at: `http://127.0.0.1:8000`

## 2. Frontend Setup (Terminal 2)
```bash
cd visionart_frontend
npm install
npm start
```
Frontend will open automatically at: `http://localhost:3000`

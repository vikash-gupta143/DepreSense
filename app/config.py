import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    SECRET_KEY = os.getenv('SECRET_KEY')
    MONGO_URI = os.getenv('MONGO_URI')
    UPLOAD_FOLDER = 'app/static/uploads'
    MODELS_FOLDER = 'app/static/models'
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024
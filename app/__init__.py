from flask import Flask
from flask_cors import CORS
from flask_login import LoginManager
from pymongo import MongoClient
from dotenv import load_dotenv
import os

load_dotenv()

login_manager = LoginManager()
mongo_client = None
db = None

def create_app():
    global mongo_client, db
    
    app = Flask(__name__)
    app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret')
    app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024
    app.config['UPLOAD_FOLDER'] = os.path.join('app', 'static', 'uploads')
    
    CORS(app)
    
    mongo_client = MongoClient(os.getenv('MONGO_URI', 'mongodb://localhost:27017/depresense'))
    db = mongo_client.get_database()
    
    login_manager.init_app(app)
    login_manager.login_view = 'auth.login'
    
    from app.routes.auth import auth_bp
    from app.routes.assessment import assessment_bp
    from app.routes.dashboard import dashboard_bp
    
    app.register_blueprint(auth_bp)
    app.register_blueprint(assessment_bp)
    app.register_blueprint(dashboard_bp)
    
    return app
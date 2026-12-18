from flask import Blueprint, render_template, jsonify
from flask_login import login_required, current_user
from app import db
from bson import ObjectId

dashboard_bp = Blueprint('dashboard', __name__)

@dashboard_bp.route('/')
def index():
    return render_template('index.html')

@dashboard_bp.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')

@dashboard_bp.route('/api/history')
@login_required
def history():
    assessments = list(
        db.assessments.find({'user_id': current_user.id})
        .sort('created_at', -1)
        .limit(20)
    )
    result = []
    for a in assessments:
        result.append({
            'id': str(a['_id']),
            'date': a['created_at'].isoformat(),
            'final_score': a.get('final_score', 0),
            'risk_level': a.get('risk_level', 'Unknown'),
            'text_score': a.get('text_score', 0),
            'voice_score': a.get('voice_score', 0),
            'face_score': a.get('face_score', 0)
        })
    return jsonify(result)
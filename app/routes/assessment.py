from flask import Blueprint, render_template, request, jsonify
from flask_login import login_required, current_user
from app import db
from app.models.text_model import predict_text
from app.models.voice_model import predict_voice
from app.models.face_model import predict_face
from app.models.fusion import fuse
import os
import datetime
import subprocess

assessment_bp = Blueprint('assessment', __name__)

UPLOAD_FOLDER = "app/static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# FFmpeg ka full path (winget installation se)
FFMPEG_PATH = r"C:\Users\HP\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin\ffmpeg.exe"


@assessment_bp.route('/assessment')
@login_required
def assessment_page():
    return render_template('assessment.html')


def convert_webm_to_wav(webm_path, wav_path):
    """Browser se aaya webm audio ko wav mein convert karein (librosa ke liye)."""
    cmd = [
        FFMPEG_PATH,
        "-y", "-i", webm_path,
        "-ar", "16000", "-ac", "1", wav_path
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@assessment_bp.route('/api/analyze', methods=['POST'])
@login_required
def analyze():
    try:
        text = request.form.get('text', '')
        audio_file = request.files.get('audio')
        image_file = request.files.get('image')

        results = {}

        # ============================================================
        # TEXT PREDICTION
        # ============================================================
        if text.strip():
            results['text_score'] = predict_text(text)
        else:
            results['text_score'] = 0.5

        # ============================================================
        # VOICE PREDICTION
        # ============================================================
        if audio_file:
            webm_path = os.path.join(UPLOAD_FOLDER, f"audio_{current_user.id}.webm")
            wav_path = os.path.join(UPLOAD_FOLDER, f"audio_{current_user.id}.wav")
            audio_file.save(webm_path)

            try:
                convert_webm_to_wav(webm_path, wav_path)
                results['voice_score'] = predict_voice(wav_path)
            except Exception as conv_err:
                print(f"[WARN] Audio conversion/processing failed: {conv_err}")
                results['voice_score'] = 0.5
        else:
            results['voice_score'] = 0.5

        # ============================================================
        # FACE PREDICTION
        # ============================================================
        if image_file:
            image_path = os.path.join(UPLOAD_FOLDER, f"face_{current_user.id}.jpg")
            image_file.save(image_path)
            try:
                results['face_score'] = predict_face(image_path)
            except Exception as face_err:
                print(f"[WARN] Face processing failed: {face_err}")
                results['face_score'] = 0.5
        else:
            results['face_score'] = 0.5

        # ============================================================
        # FUSION
        # ============================================================
        fusion_result = fuse(
            results['text_score'],
            results['voice_score'],
            results['face_score']
        )

        # ============================================================
        # SAVE TO DATABASE
        # ============================================================
        assessment_doc = {
            'user_id': current_user.id,
            'created_at': datetime.datetime.utcnow(),
            **fusion_result
        }
        db.assessments.insert_one(assessment_doc)

        return jsonify(fusion_result), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500
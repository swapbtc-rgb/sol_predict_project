import os
import sys
import subprocess

from dotenv import load_dotenv
from flask import Flask, redirect, url_for, session, jsonify, render_template
from authlib.integrations.flask_client import OAuth

from dabase import SessionLocal, engine, Base
from crud import create_or_update_google_user, get_user_by_id
from predicrion_service import get_prediction


load_dotenv()


Base.metadata.create_all(bind=engine)


app = Flask(__name__)

app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key")


oauth = OAuth(app)

google = oauth.register(
    name="google",
    client_id=os.getenv("GOOGLE_CLIENT_ID"),
    client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={
        "scope": "openid email profile",
    },
)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/me")
def api_me():
    user_id = session.get("user_id")

    if not user_id:
        return jsonify({
            "authenticated": False,
            "user": None,
        })

    db = SessionLocal()

    try:
        user = get_user_by_id(db, user_id)

        if user is None:
            session.clear()
            return jsonify({
                "authenticated": False,
                "user": None,
            })

        return jsonify({
            "authenticated": True,
            "user": {
                "id": user.id,
                "email": user.email,
                "name": user.name,
                "picture_url": user.picture_url,
                "is_active": user.is_active,
            },
        })

    finally:
        db.close()


@app.route("/login")
def login():
    redirect_uri = url_for("callback", _external=True)

    return google.authorize_redirect(redirect_uri)


@app.route("/auth/callback")
def callback():
    token = google.authorize_access_token()

    userinfo = token.get("userinfo")

    if userinfo is None:
        userinfo = google.userinfo()

    google_sub = userinfo.get("sub")
    email = userinfo.get("email")
    name = userinfo.get("name")
    picture_url = userinfo.get("picture")

    if not google_sub or not email:
        return "Google did not return required user data", 400

    db = SessionLocal()

    try:
        user = create_or_update_google_user(
            session=db,
            google_sub=google_sub,
            email=email,
            name=name,
            picture_url=picture_url,
        )

        session["user_id"] = user.id
        session["email"] = user.email

    except Exception as e:
        db.rollback()
        return f"Auth error: {e}", 500

    finally:
        db.close()

    return redirect("/")


@app.route("/logout")
def logout():
    session.clear()

    return redirect("/")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    user_id = session.get("user_id")

    if not user_id:
        return jsonify({
            "error": "unauthorized",
            "message": "Login with Google first.",
        }), 401

    try:
        result = get_prediction(
            symbol="SOLUSDT",
            interval="5m",
        )

        return jsonify({
            "status": "success",
            "result": result,
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "error": str(e),
        }), 500


@app.route("/api/train", methods=["POST"])
def api_train():
    user_id = session.get("user_id")

    if not user_id:
        return jsonify({
            "error": "unauthorized",
            "message": "Login with Google first.",
        }), 401

    try:
        steps = []

        commands = [
            [sys.executable, "history_achiver.py"],
            [sys.executable, "dataset_create.py"],
            [sys.executable, "train_model.py"],
        ]

        for command in commands:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=1800,
            )

            step_result = {
                "command": " ".join(command),
                "returncode": completed.returncode,
                "stdout": completed.stdout[-5000:],
                "stderr": completed.stderr[-5000:],
            }

            steps.append(step_result)

            if completed.returncode != 0:
                return jsonify({
                    "status": "failed",
                    "failed_command": " ".join(command),
                    "steps": steps,
                }), 500

        return jsonify({
            "status": "success",
            "message": "Model was trained successfully.",
            "steps": steps,
        })

    except subprocess.TimeoutExpired:
        return jsonify({
            "status": "error",
            "error": "Training timeout expired.",
        }), 500

    except Exception as e:
        return jsonify({
            "status": "error",
            "error": str(e),
        }), 500


if __name__ == "__main__":
    app.run(host="localhost", port=3000, debug=True)
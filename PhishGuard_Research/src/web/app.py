from pathlib import Path

from flask import Flask
from src.logging_config import setup_logging
from src.web.routes import bp

def create_app():
    setup_logging()
    project_root = Path(__file__).resolve().parents[2]
    app = Flask(
        __name__,
        template_folder=str(project_root / "templates"),
        static_folder=str(project_root / "static"),
    )
    app.config["SECRET_KEY"] = "change-me-in-prod"
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.register_blueprint(bp)
    return app
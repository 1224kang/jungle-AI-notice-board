from flask import Flask

import config
from db.database import close_db, connect, init_db
from errors import register_error_handlers
from routes.ai import bp as ai_bp
from routes.posts import bp as posts_bp


def create_app(overrides: dict | None = None) -> Flask:
    app = Flask(__name__, static_folder="static", static_url_path="")
    app.config["DATABASE"] = config.DATABASE_PATH
    if overrides:
        app.config.update(overrides)

    app.json.ensure_ascii = False  # 한글을 \uXXXX 대신 그대로 응답
    app.json.sort_keys = False

    # seed 전에 실행해도 서버가 뜨도록 테이블만 미리 만든다.
    conn = connect(app.config["DATABASE"])
    init_db(conn)
    conn.close()

    app.teardown_appcontext(close_db)
    app.register_blueprint(posts_bp)
    app.register_blueprint(ai_bp)
    register_error_handlers(app)

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    return app


if __name__ == "__main__":
    create_app().run(debug=True, port=5000)

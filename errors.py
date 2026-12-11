"""공통 오류 응답 (Spring의 @ControllerAdvice 역할).

모든 API 오류는 아래 형식으로 통일한다.
{"error": {"code": "...", "message": "...", "details": [...]}}
"""
from flask import Flask, jsonify, request
from pydantic import ValidationError
from werkzeug.exceptions import HTTPException


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details: list | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details


def error_response(status: int, code: str, message: str, details: list | None = None):
    error = {"code": code, "message": message}
    if details:
        error["details"] = details
    return jsonify({"error": error}), status


def register_error_handlers(app: Flask) -> None:
    @app.errorhandler(ApiError)
    def handle_api_error(e: ApiError):
        return error_response(e.status, e.code, e.message, e.details)

    @app.errorhandler(ValidationError)
    def handle_validation_error(e: ValidationError):
        details = [
            {"field": ".".join(str(p) for p in err["loc"]) or "(body)", "message": err["msg"]}
            for err in e.errors(include_url=False)
        ]
        return error_response(400, "VALIDATION_ERROR", "입력값이 올바르지 않습니다.", details)

    @app.errorhandler(HTTPException)
    def handle_http_error(e: HTTPException):
        # 정적 페이지 요청은 Flask 기본 응답을, API 요청은 JSON 오류를 돌려준다.
        if not request.path.startswith("/api/"):
            return e
        return error_response(e.code or 500, e.name.upper().replace(" ", "_"), e.description)

import csv, io
import cv2
import numpy as np
import zxingcpp
from flask import Blueprint, jsonify, render_template, request, send_file, current_app
from src.web.safety import validate_url
from src.web.services import predict, append_history, read_history, compute_stats

bp = Blueprint("main", __name__)
MAX_QR_IMAGE_BYTES = 8 * 1024 * 1024
MAX_QR_IMAGE_WIDTH = 4096
MAX_QR_IMAGE_HEIGHT = 4096
QR_IMAGE_MIMETYPES = {"image/jpeg", "image/png", "image/webp"}

def _decode_with_zxing(image, try_denoise=False):
    barcodes = zxingcpp.read_barcodes(
        image,
        formats=zxingcpp.BarcodeFormat.QRCode,
        try_rotate=True,
        try_downscale=True,
        try_invert=True,
        try_denoise=try_denoise,
    )
    return list(dict.fromkeys(barcode.text for barcode in barcodes if barcode.text))


def _decode_qr_candidate(detector, image):
    decoded, values, _, _ = detector.detectAndDecodeMulti(image)
    if decoded:
        unique_values = list(dict.fromkeys(value for value in values if value))
        if unique_values:
            return unique_values
    value, _, _ = detector.detectAndDecode(image)
    return [value] if value else []


def _decode_qr_variants(image, fast=False):
    values = _decode_with_zxing(image)
    if values:
        return values
    if not fast:
        values = _decode_with_zxing(image, try_denoise=True)
        if values:
            return values

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector = cv2.QRCodeDetector()
    inverted = cv2.bitwise_not(gray)
    for candidate in (gray, inverted):
        values = _decode_qr_candidate(detector, candidate)
        if values:
            return values
    if fast:
        return []

    height, width = gray.shape[:2]
    candidates = [cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)]
    upscaled = gray

    if width < 1200 or height < 1200:
        scale = min(2.0, max(1200 / max(width, 1), 1200 / max(height, 1)))
        if scale > 1.05:
            upscaled = cv2.resize(
                gray,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC,
            )
            candidates.extend((upscaled, cv2.bitwise_not(upscaled)))

    upscaled_gray = upscaled
    _, otsu = cv2.threshold(upscaled_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidates.append(otsu)
    _, inverted_otsu = cv2.threshold(
        upscaled_gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    candidates.append(inverted_otsu)
    candidates.append(cv2.adaptiveThreshold(
        upscaled_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        7,
    ))
    candidates.append(cv2.adaptiveThreshold(
        upscaled_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        7,
    ))

    for candidate in candidates:
        values = _decode_qr_candidate(detector, candidate)
        if values:
            return values
    return []

@bp.route("/")
def index():
    return render_template("index.html", stats=compute_stats(),
                           recent=read_history(limit=5))

@bp.route("/scan", methods=["POST"])
def scan():
    submitted_urls = request.form.getlist("url")
    if len(submitted_urls) > 1:
        results = []
        for raw in submitted_urls:
            raw = raw.strip()
            ok, normalized = validate_url(raw)
            if not ok:
                results.append({"url": raw, "error": normalized})
                continue
            try:
                result = predict(normalized)
            except FileNotFoundError:
                return render_template("index.html", stats=compute_stats(),
                                       recent=read_history(limit=5),
                                       error="Model not trained yet. Run `python run.py train`.",
                                       entered=raw), 503
            except (ImportError, ModuleNotFoundError):
                current_app.logger.exception("Prediction dependency unavailable")
                results.append({
                    "url": normalized,
                    "error": "Prediction dependencies are missing or incompatible. "
                             "Use `.venv\\Scripts\\python.exe run_web.py`.",
                })
                continue
            except Exception:
                current_app.logger.exception("Unexpected prediction failure")
                results.append({
                    "url": normalized,
                    "error": "The model could not process this URL. "
                             "Check the server log for details.",
                })
                continue
            append_history(result)
            results.append(result)
        return render_template("results.html", results=results)

    raw = (request.form.get("url") or "").strip()
    ok, normalized = validate_url(raw)
    if not ok:
        return render_template("index.html", stats=compute_stats(),
                               recent=read_history(limit=5),
                               error=normalized, entered=raw), 400
    try:
        result = predict(normalized)
    except FileNotFoundError:
        return render_template("index.html", stats=compute_stats(),
                               recent=read_history(limit=5),
                               error="Model not trained yet. Run `python run.py train`.",
                               entered=raw), 503
    except (ImportError, ModuleNotFoundError):
        current_app.logger.exception("Prediction dependency unavailable")
        return render_template("index.html", stats=compute_stats(),
                               recent=read_history(limit=5),
                               error="Prediction dependencies are missing or incompatible. "
                                     "Use `.venv\\Scripts\\python.exe run_web.py`.",
                               entered=raw), 503
    except Exception:
        current_app.logger.exception("Unexpected prediction failure")
        return render_template("index.html", stats=compute_stats(),
                               recent=read_history(limit=5),
                               error="The model could not process this URL. "
                                     "Check the server log for details.",
                               entered=raw), 500
    append_history(result)
    return render_template("results.html", r=result)

@bp.route("/decode-qr-image", methods=["POST"])
def decode_qr_image():
    if request.mimetype not in QR_IMAGE_MIMETYPES:
        return jsonify(error="Use a JPEG, PNG, or WebP QR image."), 415
    if request.content_length is not None and request.content_length > MAX_QR_IMAGE_BYTES:
        return jsonify(error="QR image is too large (maximum 8 MB)."), 413
    image_bytes = request.get_data(cache=False)
    if not image_bytes:
        return jsonify(error="QR image is empty."), 400
    if len(image_bytes) > MAX_QR_IMAGE_BYTES:
        return jsonify(error="QR image is too large (maximum 8 MB)."), 413
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return jsonify(error="Image could not be decoded."), 400
    height, width = image.shape[:2]
    if width > MAX_QR_IMAGE_WIDTH or height > MAX_QR_IMAGE_HEIGHT:
        return jsonify(error="QR image dimensions are too large."), 413
    try:
        values = _decode_qr_variants(image, fast=request.args.get("fast") == "1")
    except cv2.error:
        current_app.logger.exception("OpenCV could not decode the QR image")
        return jsonify(error="The QR decoder could not process the image."), 422
    return jsonify(value=values[0] if values else "", values=values)

@bp.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", stats=compute_stats())

@bp.route("/history")
def history():
    return render_template("history.html", records=read_history(limit=200))

@bp.route("/history.csv")
def history_csv():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["timestamp", "url", "decision", "phishing_probability",
                "legitimate_probability", "confidence", "model"])
    for r in read_history(limit=10000):
        w.writerow([r.get("timestamp"), r.get("url"), r.get("decision"),
                    r.get("phishing_probability"), r.get("legitimate_probability"),
                    r.get("confidence"), r.get("model")])
    out = io.BytesIO(buf.getvalue().encode("utf-8-sig"))
    return send_file(out, mimetype="text/csv", as_attachment=True,
                     download_name="phishguard_history.csv")

@bp.route("/about")
def about():
    return render_template("about.html")
import io
import os
import tempfile
import threading
import uuid

import cv2
import numpy as np
import torch
from flask import Flask, Response, jsonify, request, send_file
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForObjectDetection

# ตั้งค่าหลัก
MODEL_NAME = "PekingU/rtdetr_r50vd"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
MAX_VIDEO_WIDTH = 1280  # ย่อขนาดวิดีโอที่กว้างเกินไปเพื่อให้ CPU ประมวลผลเร็วขึ้น

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEMO_PATH = os.path.join(BASE_DIR, "demo.png")

# ใช้โฟลเดอร์ temp เพื่อป้องกันปัญหา path ภาษาไทยกับ OpenCV บน Windows
WORK_DIR = os.path.join(tempfile.gettempdir(), "rtdetr_web_uploads")
os.makedirs(WORK_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # จำกัดขนาดไฟล์สูงสุด 200 MB
app.json.ensure_ascii = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"กำลังโหลดโมเดล {MODEL_NAME} บน {device}...")
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForObjectDetection.from_pretrained(MODEL_NAME).to(device)
model.eval()
print("โหลดโมเดลเสร็จเรียบร้อย!")

model_lock = threading.Lock()
jobs = {}

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="th">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>RT-DETR Object Detection (Local Web)</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", Tahoma, sans-serif;
      background: #0f172a;
      color: #e2e8f0;
      min-height: 100vh;
      padding: 24px 16px;
    }
    .container {
      max-width: 920px;
      margin: 0 auto;
    }
    .header {
      text-align: center;
      margin-bottom: 24px;
    }
    .header h1 {
      margin: 0 0 8px;
      font-size: 1.7rem;
      color: #f8fafc;
    }
    .header p {
      margin: 0;
      color: #94a3b8;
      font-size: 0.95rem;
    }
    .card {
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 14px;
      padding: 20px;
      margin-bottom: 20px;
    }
    .dropzone {
      border: 2px dashed #475569;
      border-radius: 12px;
      padding: 32px 16px;
      text-align: center;
      cursor: pointer;
      transition: border-color 0.2s, background 0.2s;
      background: #0f172a;
    }
    .dropzone:hover, .dropzone.dragover {
      border-color: #22c55e;
      background: #132035;
    }
    .dropzone input[type="file"] {
      display: none;
    }
    .dropzone-title {
      font-size: 1.05rem;
      font-weight: 600;
      margin-bottom: 6px;
      color: #f1f5f9;
    }
    .dropzone-sub {
      font-size: 0.85rem;
      color: #94a3b8;
    }
    .file-info {
      margin-top: 10px;
      font-size: 0.9rem;
      color: #4ade80;
      font-weight: 500;
    }
    .controls {
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      align-items: center;
      justify-content: space-between;
      margin-top: 18px;
    }
    .slider-group {
      flex: 1;
      min-width: 220px;
    }
    .slider-group label {
      display: block;
      font-size: 0.9rem;
      color: #cbd5e1;
      margin-bottom: 6px;
    }
    .slider-group input[type="range"] {
      width: 100%;
      accent-color: #22c55e;
    }
    .btn-group {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }
    button, .btn-link {
      border: none;
      border-radius: 9px;
      padding: 11px 20px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      transition: opacity 0.2s, transform 0.05s;
    }
    button:active, .btn-link:active { transform: scale(0.98); }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-primary { background: #22c55e; color: #052e16; }
    .btn-danger { background: #ef4444; color: #fff; }
    .btn-secondary { background: #334155; color: #f8fafc; }
    .error-box {
      display: none;
      background: #450a0a;
      border: 1px solid #b91c1c;
      color: #fecaca;
      padding: 12px 14px;
      border-radius: 10px;
      margin-top: 14px;
      font-size: 0.9rem;
    }
    .status-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 12px;
      flex-wrap: wrap;
    }
    .status-text {
      font-size: 0.95rem;
      color: #cbd5e1;
    }
    .progress-wrap {
      display: none;
      width: 100%;
      height: 10px;
      background: #0f172a;
      border-radius: 999px;
      overflow: hidden;
      margin-bottom: 14px;
    }
    .progress-bar {
      width: 0%;
      height: 100%;
      background: #22c55e;
      transition: width 0.2s;
    }
    .preview-box {
      background: #0f172a;
      border-radius: 10px;
      overflow: hidden;
      text-align: center;
      border: 1px solid #334155;
    }
    .preview-box img {
      max-width: 100%;
      max-height: 540px;
      display: block;
      margin: 0 auto;
    }
    .badges {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 14px;
    }
    .badge {
      background: #0f172a;
      border: 1px solid #334155;
      color: #4ade80;
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.85rem;
    }
    .note {
      margin-top: 12px;
      font-size: 0.85rem;
      color: #94a3b8;
    }
    .hidden { display: none !important; }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>ระบบตรวจจับวัตถุด้วย AI (RT-DETR)</h1>
      <p>อัปโหลดรูปภาพหรือวิดีโอเพื่อตรวจจับวัตถุผ่าน Local Server • โมเดล: PekingU/rtdetr_r50vd</p>
    </div>

    <div class="card">
      <div class="dropzone" id="dropzone">
        <input type="file" id="fileInput" accept="image/*,video/*" />
        <div class="dropzone-title">คลิกเลือกไฟล์ หรือลากรูปภาพ/วิดีโอมาวางที่นี่</div>
        <div class="dropzone-sub">รองรับรูปภาพ (.jpg, .png, .webp, .bmp) และวิดีโอ (.mp4, .avi, .mov, .mkv, .wmv)</div>
        <div class="file-info" id="fileInfo"></div>
      </div>

      <div class="controls">
        <div class="slider-group">
          <label for="thresholdSlider">
            ค่าความมั่นใจขั้นต่ำ (Confidence Threshold): <strong id="thresholdVal">0.50</strong>
          </label>
          <input type="range" id="thresholdSlider" min="0.10" max="0.95" step="0.05" value="0.50" />
        </div>
        <div class="btn-group">
          <button class="btn-primary" id="submitBtn" disabled>เริ่มตรวจจับวัตถุ</button>
          <button class="btn-danger hidden" id="stopBtn">หยุดประมวลผล</button>
        </div>
      </div>

      <div class="error-box" id="errorBox"></div>
    </div>

    <div class="card hidden" id="resultCard">
      <div class="status-row">
        <div class="status-text" id="statusText">กำลังเตรียมผลลัพธ์...</div>
        <a class="btn-link btn-secondary hidden" id="downloadBtn" href="#" download>ดาวน์โหลดผลลัพธ์</a>
      </div>
      <div class="progress-wrap" id="progressWrap">
        <div class="progress-bar" id="progressBar"></div>
      </div>
      <div class="preview-box">
        <img id="resultImg" alt="ผลลัพธ์การตรวจจับวัตถุ" />
      </div>
      <div class="badges" id="badges"></div>
      <div class="note" id="demoNote"></div>
    </div>
  </div>

  <script>
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const fileInfo = document.getElementById("fileInfo");
    const thresholdSlider = document.getElementById("thresholdSlider");
    const thresholdVal = document.getElementById("thresholdVal");
    const submitBtn = document.getElementById("submitBtn");
    const stopBtn = document.getElementById("stopBtn");
    const errorBox = document.getElementById("errorBox");
    const resultCard = document.getElementById("resultCard");
    const statusText = document.getElementById("statusText");
    const downloadBtn = document.getElementById("downloadBtn");
    const progressWrap = document.getElementById("progressWrap");
    const progressBar = document.getElementById("progressBar");
    const resultImg = document.getElementById("resultImg");
    const badges = document.getElementById("badges");
    const demoNote = document.getElementById("demoNote");

    let selectedFile = null;
    let activeJobId = null;
    let pollTimer = null;

    function showError(msg) {
      errorBox.textContent = msg;
      errorBox.style.display = "block";
    }

    function clearError() {
      errorBox.textContent = "";
      errorBox.style.display = "none";
    }

    function formatSize(bytes) {
      if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
      return (bytes / (1024 * 1024)).toFixed(2) + " MB";
    }

    function setFile(file) {
      clearError();
      selectedFile = file;
      if (file) {
        fileInfo.textContent = "เลือกไฟล์แล้ว: " + file.name + " (" + formatSize(file.size) + ")";
        submitBtn.disabled = false;
      } else {
        fileInfo.textContent = "";
        submitBtn.disabled = true;
      }
    }

    function stopPolling() {
      if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
    }

    async function stopActiveJob() {
      stopPolling();
      if (!activeJobId) return;
      const oldId = activeJobId;
      activeJobId = null;
      try {
        await fetch("/stop/" + oldId, { method: "POST" });
      } catch (_) {}
      stopBtn.classList.add("hidden");
    }

    function renderBadges(items) {
      badges.innerHTML = "";
      items.forEach((item) => {
        const span = document.createElement("span");
        span.className = "badge";
        span.textContent = item.label + ": " + Number(item.score).toFixed(2);
        badges.appendChild(span);
      });
    }

    dropzone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", (e) => setFile(e.target.files[0] || null));

    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        setFile(e.dataTransfer.files[0]);
      }
    });

    thresholdSlider.addEventListener("input", () => {
      thresholdVal.textContent = Number(thresholdSlider.value).toFixed(2);
    });

    stopBtn.addEventListener("click", async () => {
      stopBtn.disabled = true;
      await stopActiveJob();
      statusText.textContent = "หยุดการประมวลผลวิดีโอแล้ว";
      submitBtn.disabled = false;
      stopBtn.disabled = false;
    });

    submitBtn.addEventListener("click", async () => {
      if (!selectedFile) return;
      clearError();
      await stopActiveJob();

      submitBtn.disabled = true;
      downloadBtn.classList.add("hidden");
      progressWrap.style.display = "none";
      progressBar.style.width = "0%";
      badges.innerHTML = "";
      demoNote.textContent = "";
      resultImg.removeAttribute("src");
      resultCard.classList.remove("hidden");
      statusText.textContent = "กำลังอัปโหลดและประมวลผล...";

      const formData = new FormData();
      formData.append("file", selectedFile);
      formData.append("threshold", thresholdSlider.value);

      try {
        const res = await fetch("/analyze", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || "เกิดข้อผิดพลาดระหว่างประมวลผล");
        }

        if (data.type === "image") {
          resultImg.src = data.image_url + "?t=" + Date.now();
          statusText.textContent = "ตรวจจับภาพเสร็จสิ้น • พบ " + data.count + " วัตถุ";
          renderBadges(data.detections || []);
          downloadBtn.href = data.download_url;
          downloadBtn.classList.remove("hidden");
          demoNote.textContent = "บันทึกภาพผลลัพธ์ไว้ที่ไฟล์ Homework\\demo.png อัตโนมัติแล้ว";
          submitBtn.disabled = false;
        } else if (data.type === "video") {
          activeJobId = data.job_id;
          stopBtn.classList.remove("hidden");
          progressWrap.style.display = "block";
          resultImg.src = data.stream_url + "?t=" + Date.now();
          statusText.textContent = "กำลังประมวลผลวิดีโอ...";

          pollTimer = setInterval(async () => {
            try {
              const sRes = await fetch(data.status_url);
              if (!sRes.ok) return;
              const s = await sRes.json();

              if (s.total_frames > 0) {
                const pct = Math.min(100, (s.frames_done / s.total_frames) * 100);
                progressBar.style.width = pct.toFixed(1) + "%";
                statusText.textContent =
                  "เฟรม " + s.frames_done + " / " + s.total_frames +
                  " • พบวัตถุล่าสุด " + s.last_count + " ชิ้น";
              } else {
                statusText.textContent =
                  "กำลังประมวลผลเฟรมที่ " + s.frames_done +
                  " • พบวัตถุล่าสุด " + s.last_count + " ชิ้น";
              }

              if (s.seen_objects) {
                renderBadges(s.seen_objects);
              }

              if (s.status === "done" || s.status === "stopped" || s.status === "error") {
                stopPolling();
                activeJobId = null;
                stopBtn.classList.add("hidden");
                submitBtn.disabled = false;

                if (s.status === "error") {
                  showError(s.error || "ไม่สามารถประมวลผลวิดีโอได้");
                  statusText.textContent = "เกิดข้อผิดพลาดระหว่างประมวลผลวิดีโอ";
                } else {
                  statusText.textContent =
                    (s.status === "done" ? "ประมวลผลวิดีโอเสร็จสิ้น" : "หยุดการประมวลผลแล้ว") +
                    " (" + s.frames_done + " เฟรม)";
                  if (s.frames_done > 0) {
                    downloadBtn.href = data.download_url;
                    downloadBtn.classList.remove("hidden");
                    demoNote.textContent = s.demo_saved
                      ? "บันทึกภาพตัวอย่างไว้ที่ Homework\\demo.png และเตรียมไฟล์ output.mp4 สำหรับดาวน์โหลดแล้ว"
                      : "เตรียมไฟล์ output.mp4 สำหรับดาวน์โหลดแล้ว";
                  }
                }
              }
            } catch (_) {}
          }, 800);
        }
      } catch (err) {
        showError(err.message);
        resultCard.classList.add("hidden");
        submitBtn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


def detect_frame(frame_bgr, threshold):
    """ตรวจจับวัตถุในภาพ BGR 1 เฟรม"""
    rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=rgb_frame, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with model_lock, torch.no_grad():
        outputs = model(**inputs)

    target_sizes = [(frame_bgr.shape[0], frame_bgr.shape[1])]
    results = processor.post_process_object_detection(
        outputs, threshold=threshold, target_sizes=target_sizes
    )[0]

    annotated = frame_bgr.copy()
    detections = []

    for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
        x1, y1, x2, y2 = box.cpu().int().tolist()
        label_name = model.config.id2label[label.item()]
        score_val = float(score.item())
        score_text = f"{label_name}: {score_val:.2f}"
        detections.append({"label": label_name, "score": score_val})

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        (tw, th), _ = cv2.getTextSize(score_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        text_y = max(y1 - 8, th + 6)
        cv2.rectangle(annotated, (x1, text_y - th - 6), (x1 + tw + 6, text_y + 4), (0, 255, 0), -1)
        cv2.putText(
            annotated,
            score_text,
            (x1 + 3, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
        )

    return annotated, detections


def save_image_unicode(path, img_bgr):
    """บันทึกภาพผ่าน Pillow เพื่อป้องกันปัญหา path ภาษาไทยบน Windows"""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(img_rgb).save(path)


@app.errorhandler(413)
def file_too_large(_err):
    return jsonify({"error": "ไฟล์มีขนาดใหญ่เกิน 200 MB"}), 413


@app.route("/")
def index():
    return Response(HTML_PAGE, mimetype="text/html; charset=utf-8")


@app.route("/analyze", methods=["POST"])
def analyze():
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "กรุณาเลือกไฟล์รูปภาพหรือวิดีโอก่อน"}), 400

    try:
        threshold = float(request.form.get("threshold", 0.5))
        threshold = max(0.05, min(0.99, threshold))
    except ValueError:
        threshold = 0.5

    ext = os.path.splitext(uploaded.filename)[1].lower()
    job_id = uuid.uuid4().hex

    if ext in IMAGE_EXTS:
        try:
            pil_img = ImageOps.exif_transpose(Image.open(io.BytesIO(uploaded.read()))).convert("RGB")
            frame_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            return jsonify({"error": "ไม่สามารถอ่านไฟล์รูปภาพนี้ได้"}), 400

        result_img, detections = detect_frame(frame_bgr, threshold)
        output_path = os.path.join(WORK_DIR, f"{job_id}_result.png")
        save_image_unicode(output_path, result_img)
        save_image_unicode(DEMO_PATH, result_img)

        jobs[job_id] = {
            "type": "image",
            "output_path": output_path,
            "download_name": "detection_result.png",
        }
        return jsonify(
            {
                "type": "image",
                "job_id": job_id,
                "image_url": f"/result_image/{job_id}",
                "download_url": f"/download/{job_id}",
                "count": len(detections),
                "detections": detections,
            }
        )

    if ext in VIDEO_EXTS:
        input_path = os.path.join(WORK_DIR, f"{job_id}{ext}")
        output_path = os.path.join(WORK_DIR, f"{job_id}_result.mp4")
        uploaded.save(input_path)

        jobs[job_id] = {
            "type": "video",
            "input_path": input_path,
            "output_path": output_path,
            "download_name": "output.mp4",
            "threshold": threshold,
            "status": "processing",
            "stop": False,
            "frames_done": 0,
            "total_frames": 0,
            "last_count": 0,
            "seen_scores": {},
            "demo_saved": False,
            "error": None,
        }
        return jsonify(
            {
                "type": "video",
                "job_id": job_id,
                "stream_url": f"/video_feed/{job_id}",
                "status_url": f"/job_status/{job_id}",
                "download_url": f"/download/{job_id}",
            }
        )

    return jsonify({"error": f"ไม่รองรับนามสกุลไฟล์: {ext}"}), 400


@app.route("/result_image/<job_id>")
def result_image(job_id):
    job = jobs.get(job_id)
    if not job or not os.path.exists(job["output_path"]):
        return "Not found", 404
    res = send_file(job["output_path"], mimetype="image/png")
    res.headers["Cache-Control"] = "no-store"
    return res


@app.route("/video_feed/<job_id>")
def video_feed(job_id):
    job = jobs.get(job_id)
    if not job or job["type"] != "video":
        return "Not found", 404

    def generate():
        cap = cv2.VideoCapture(job["input_path"])
        out = None
        if not cap.isOpened():
            job["status"] = "error"
            job["error"] = "ไม่สามารถเปิดไฟล์วิดีโอนี้ได้"
            return

        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            job["total_frames"] = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

            if width > MAX_VIDEO_WIDTH:
                scale = MAX_VIDEO_WIDTH / width
                width = MAX_VIDEO_WIDTH
                height = int(height * scale)

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(job["output_path"], fourcc, fps, (width, height))

            while cap.isOpened():
                if job["stop"]:
                    job["status"] = "stopped"
                    break

                ret, frame = cap.read()
                if not ret:
                    break

                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))

                annotated, detections = detect_frame(frame, job["threshold"])
                out.write(annotated)

                job["frames_done"] += 1
                job["last_count"] = len(detections)
                for d in detections:
                    prev = job["seen_scores"].get(d["label"], 0.0)
                    if d["score"] > prev:
                        job["seen_scores"][d["label"]] = d["score"]

                if not job["demo_saved"] and (detections or job["frames_done"] == 1):
                    save_image_unicode(DEMO_PATH, annotated)
                    if detections:
                        job["demo_saved"] = True

                ok, jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if not ok:
                    continue
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
                )
        except Exception as exc:
            job["status"] = "error"
            job["error"] = str(exc)
        finally:
            cap.release()
            if out is not None:
                out.release()
            if job["status"] == "processing":
                job["status"] = "done"

    res = Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")
    res.headers["Cache-Control"] = "no-store"
    return res


@app.route("/job_status/<job_id>")
def job_status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "ไม่พบงานนี้"}), 404
    seen = [
        {"label": label, "score": score}
        for label, score in sorted(job["seen_scores"].items(), key=lambda x: x[1], reverse=True)
    ]
    return jsonify(
        {
            "status": job["status"],
            "frames_done": job["frames_done"],
            "total_frames": job["total_frames"],
            "last_count": job["last_count"],
            "seen_objects": seen,
            "demo_saved": job["demo_saved"],
            "error": job["error"],
        }
    )


@app.route("/stop/<job_id>", methods=["POST"])
def stop_job(job_id):
    job = jobs.get(job_id)
    if job and job["type"] == "video":
        job["stop"] = True
    return jsonify({"ok": True})


@app.route("/download/<job_id>")
def download(job_id):
    job = jobs.get(job_id)
    if not job or not os.path.exists(job["output_path"]):
        return "ไม่พบไฟล์ผลลัพธ์", 404
    return send_file(
        job["output_path"],
        as_attachment=True,
        download_name=job["download_name"],
    )


if __name__ == "__main__":
    print("เปิดใช้งาน Local Web Server ได้ที่: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
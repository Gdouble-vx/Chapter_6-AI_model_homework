import io, os, tempfile, threading, uuid
import cv2, numpy as np, torch
from flask import Flask, Response, jsonify, request, send_file
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForObjectDetection

MODEL_NAME = "PekingU/rtdetr_r50vd"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
DEMO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo.png")
WORK_DIR = os.path.join(tempfile.gettempdir(), "rtdetr_web")
os.makedirs(WORK_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"กำลังโหลดโมเดล {MODEL_NAME} บน {device}...")
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForObjectDetection.from_pretrained(MODEL_NAME).to(device).eval()
lock, jobs = threading.Lock(), {}

HTML = """<!DOCTYPE html>
<html lang="th"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RT-DETR Object Detection</title>
<style>
  body{font-family:"Segoe UI",sans-serif;background:#0f172a;color:#e2e8f0;max-width:860px;margin:24px auto;padding:0 16px}
  .card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:18px;margin-bottom:16px}
  .row{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-top:12px}
  button,a.btn{border:none;border-radius:8px;padding:9px 16px;font-weight:600;cursor:pointer;text-decoration:none}
  button:disabled{opacity:.5;cursor:not-allowed}
  .go{background:#22c55e;color:#052e16} .stop{background:#ef4444;color:#fff} .dl{background:#334155;color:#fff}
  img{max-width:100%;max-height:520px;display:block;margin:12px auto 0;border-radius:8px;background:#020617}
  .tag{display:inline-block;background:#0f172a;border:1px solid #334155;color:#4ade80;padding:4px 10px;border-radius:99px;margin:4px 4px 0 0;font-size:.85rem}
  .hide{display:none}
</style></head><body>
  <h2>ระบบตรวจจับวัตถุด้วย AI (RT-DETR)</h2>
  <div class="card">
    <input type="file" id="file" accept="image/*,video/*">
    <div class="row">
      <label>Threshold: <b id="tv">0.50</b> <input type="range" id="th" min="0.1" max="0.95" step="0.05" value="0.5"></label>
      <button class="go" id="go">เริ่มตรวจจับ</button>
      <button class="stop hide" id="stop">หยุด</button>
      <a class="btn dl hide" id="dl" download>ดาวน์โหลดผลลัพธ์</a>
    </div>
  </div>
  <div class="card hide" id="box">
    <div id="st">กำลังประมวลผล...</div><img id="out"><div id="tags"></div>
  </div>
<script>
  const $ = id => document.getElementById(id);
  let jid = null, timer = null;
  $("th").oninput = () => $("tv").textContent = (+$("th").value).toFixed(2);
  $("stop").onclick = () => jid && fetch("/stop/" + jid, {method: "POST"});
  const showTags = list => $("tags").innerHTML = (list || [])
    .map(d => `<span class="tag">${d.label}: ${d.score.toFixed(2)}</span>`).join("");
  $("go").onclick = async () => {
    const f = $("file").files[0];
    if (!f) return alert("กรุณาเลือกไฟล์รูปภาพหรือวิดีโอก่อน");
    clearInterval(timer);
    if (jid) await fetch("/stop/" + jid, {method: "POST"}).catch(() => {});
    $("go").disabled = true; $("box").classList.remove("hide");
    $("dl").classList.add("hide"); $("stop").classList.add("hide");
    $("st").textContent = "กำลังอัปโหลดและประมวลผล..."; $("tags").innerHTML = ""; $("out").removeAttribute("src");
    const fd = new FormData(); fd.append("file", f); fd.append("threshold", $("th").value);
    try {
      const r = await fetch("/analyze", {method: "POST", body: fd});
      if (r.status === 413) throw new Error("ไฟล์ใหญ่เกิน 200 MB");
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || "ประมวลผลไม่สำเร็จ");
      if (d.type === "image") {
        $("out").src = `/file/${d.id}?t=${Date.now()}`;
        $("st").textContent = `เสร็จสิ้น • พบ ${d.detections.length} วัตถุ (บันทึก demo.png แล้ว)`;
        showTags(d.detections);
        $("dl").href = `/file/${d.id}?dl=1`; $("dl").classList.remove("hide");
        $("go").disabled = false;
      } else {
        jid = d.id; $("stop").classList.remove("hide");
        $("out").src = `/stream/${jid}?t=${Date.now()}`;
        timer = setInterval(async () => {
          const s = await fetch(`/status/${jid}`).then(x => x.json()).catch(() => null);
          if (!s) return;
          $("st").textContent = `เฟรม ${s.done}/${s.total || "?"} • พบ ${s.last} วัตถุ (${s.status})`;
          showTags(s.seen);
          if (s.status !== "processing") {
            clearInterval(timer); jid = null; $("stop").classList.add("hide"); $("go").disabled = false;
            if (s.done > 0) { $("dl").href = `/file/${d.id}?dl=1`; $("dl").classList.remove("hide"); }
          }
        }, 800);
      }
    } catch (e) {
      $("st").textContent = "ผิดพลาด: " + e.message; $("go").disabled = false;
    }
  };
</script></body></html>"""

def save_bgr(path, img):
    Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(path)

def detect(frame, th):
    inp = {k: v.to(device) for k, v in processor(images=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), return_tensors="pt").items()}
    with lock, torch.no_grad():
        res = processor.post_process_object_detection(model(**inp), threshold=th, target_sizes=[frame.shape[:2]])[0]
    img, dets = frame.copy(), []
    for box, score, label in zip(res["boxes"], res["scores"], res["labels"]):
        x1, y1, x2, y2 = box.cpu().int().tolist()
        name, sc = model.config.id2label[label.item()], float(score)
        dets.append({"label": name, "score": sc})
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"{name}: {sc:.2f}", (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return img, dets

@app.route("/")
def index():
    return Response(HTML, mimetype="text/html; charset=utf-8")

@app.route("/analyze", methods=["POST"])
def analyze():
    f = request.files.get("file")
    if not f or not f.filename: return jsonify(error="กรุณาเลือกไฟล์"), 400
    th = max(0.05, min(0.99, float(request.form.get("threshold", 0.5))))
    ext, jid = os.path.splitext(f.filename)[1].lower(), uuid.uuid4().hex
    if ext in IMG_EXTS:
        try:
            pil = ImageOps.exif_transpose(Image.open(io.BytesIO(f.read()))).convert("RGB")
            img, dets = detect(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR), th)
        except Exception:
            return jsonify(error="ไม่สามารถอ่านไฟล์รูปภาพได้"), 400
        out = os.path.join(WORK_DIR, f"{jid}.png")
        save_bgr(out, img); save_bgr(DEMO_PATH, img)
        jobs[jid] = {"out": out, "name": "detection_result.png"}
        return jsonify(type="image", id=jid, detections=dets)
    if ext in VID_EXTS:
        inp, out = os.path.join(WORK_DIR, f"{jid}{ext}"), os.path.join(WORK_DIR, f"{jid}.mp4")
        f.save(inp)
        jobs[jid] = {"in": inp, "out": out, "name": "output.mp4", "th": th, "status": "processing",
                     "stop": False, "done": 0, "total": 0, "last": 0, "seen": {}, "demo": False}
        return jsonify(type="video", id=jid)
    return jsonify(error=f"ไม่รองรับไฟล์ {ext}"), 400

@app.route("/stream/<jid>")
def stream(jid):
    job = jobs.get(jid)
    if not job or "in" not in job: return "Not found", 404
    def gen():
        cap, writer = cv2.VideoCapture(job["in"]), None
        if not cap.isOpened(): job["status"] = "error"; return
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            job["total"] = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            if w > 1280: w, h = 1280, int(h * 1280 / w)
            writer = cv2.VideoWriter(job["out"], cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            while cap.isOpened() and not job["stop"]:
                ok, frame = cap.read()
                if not ok: break
                if (frame.shape[1], frame.shape[0]) != (w, h): frame = cv2.resize(frame, (w, h))
                ann, dets = detect(frame, job["th"])
                writer.write(ann)
                job["done"] += 1; job["last"] = len(dets)
                for d in dets: job["seen"][d["label"]] = max(job["seen"].get(d["label"], 0.0), d["score"])
                if not job["demo"] and (dets or job["done"] == 1):
                    save_bgr(DEMO_PATH, ann); job["demo"] = bool(dets)
                ok, jpg = cv2.imencode(".jpg", ann)
                if ok: yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
            job["status"] = "stopped" if job["stop"] else "done"
        except Exception:
            job["status"] = "error"
        finally:
            cap.release()
            if writer: writer.release()
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/status/<jid>")
def status(jid):
    j = jobs.get(jid)
    if not j: return jsonify(status="error"), 404
    seen = [{"label": k, "score": v} for k, v in sorted(j["seen"].items(), key=lambda x: x[1], reverse=True)]
    return jsonify(status=j["status"], done=j["done"], total=j["total"], last=j["last"], seen=seen)

@app.route("/stop/<jid>", methods=["POST"])
def stop(jid):
    if jid in jobs: jobs[jid]["stop"] = True
    return jsonify(ok=True)

@app.route("/file/<jid>")
def get_file(jid):
    j = jobs.get(jid)
    if not j or not os.path.exists(j["out"]): return "Not found", 404
    return send_file(j["out"], as_attachment=bool(request.args.get("dl")), download_name=j["name"])

if __name__ == "__main__":
    print("เปิดเว็บได้ที่: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, threaded=True)
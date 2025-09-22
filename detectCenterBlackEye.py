# realtime_eye_point.py
import cv2
import numpy as np
import tensorflow as tf
from time import time

# ====== ปรับค่าตรงนี้ให้ตรงกับตอนเทรน ======
MODEL_PATH = "/mnt/data/final_eye_model.keras"   # เปลี่ยนเป็นพาธโมเดลของคุณ
MODEL_INPUT = (224, 224)  # (H, W) ขนาดอินพุตที่ใช้ตอนเทรน
USE_GRAY = False          # ถ้าเทรนจากภาพขาวดำให้ True
NORMALIZE_01 = True       # ส่วนใหญ่โมเดลภาพจะ /255 ตอนเทรน ถ้าคุณไม่ได้ทำก็เปลี่ยนเป็น False
# ============================================

# -- EMA smoother เพื่อลด jitter ของตำแหน่งจุด --
class EMASmoother:
    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.state = None
    def __call__(self, x, y):
        if self.state is None:
            self.state = (x, y)
        else:
            sx, sy = self.state
            sx = self.alpha * x + (1 - self.alpha) * sx
            sy = self.alpha * y + (1 - self.alpha) * sy
            self.state = (sx, sy)
        return self.state

def preprocess(frame):
    """Resize + (optional gray) + scale ให้ตรงกับตอนเทรน"""
    h, w = MODEL_INPUT
    if USE_GRAY:
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32)
        if NORMALIZE_01:
            img = img / 255.0
        img = np.expand_dims(img, axis=-1)  # (H,W,1)
    else:
        img = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32)
        if NORMALIZE_01:
            img = img / 255.0                # (H,W,3)
    return np.expand_dims(img, axis=0)      # (1,H,W,C)

def postprocess_point(point_pred, frame_shape):
    """
    รับ (cx, cy) จากโมเดลแล้ว map กลับขนาดภาพจริง
    - ถ้าดูเป็น normalized (0..1) จะคูณด้วย W,H
    - ถ้าเป็นพิกเซลอยู่แล้ว จะ clamp ให้อยู่ในกรอบ
    """
    Hf, Wf = frame_shape[:2]
    cx, cy = float(point_pred[0]), float(point_pred[1])

    if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0:
        cx *= Wf
        cy *= Hf

    cx = max(0, min(Wf - 1, cx))
    cy = max(0, min(Hf - 1, cy))
    return int(round(cx)), int(round(cy))

def main():
    print("Loading model:", MODEL_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)

    cap = cv2.VideoCapture(0)  # 0 = กล้องหลัก
    if not cap.isOpened():
        print("ไม่พบกล้อง 0 — ลองเปลี่ยนเป็น 1 หรือ 2 ดูนะ")
        return

    smoother = EMASmoother(alpha=0.35)

    # วัด FPS
    last = time()
    fps = 0.0
    frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("อ่านภาพจากกล้องไม่ได้")
            break

        # ทำสำเนาไว้สำหรับวาด
        vis = frame.copy()

        # เตรียมอินพุตเข้าโมเดล
        inp = preprocess(frame)

        # ทำนาย (คาดว่าได้ [cx, cy] หรือ [[cx, cy]])
        preds = model.predict(inp, verbose=0)
        point = preds[0] if preds.ndim == 2 else preds  # รองรับ (1,2) หรือ (2,)
        cx, cy = postprocess_point(point, frame.shape)

        # smoothing
        sx, sy = smoother(cx, cy)

        # วาดจุด + วงเล็ก ๆ ให้เห็นชัด
        cv2.circle(vis, (int(sx), int(sy)), 5, (0, 255, 0), -1)
        cv2.circle(vis, (int(sx), int(sy)), 12, (0, 255, 0), 2)

        # FPS counter
        frames += 1
        now = time()
        if now - last >= 0.5:
            fps = frames / (now - last)
            frames = 0
            last = now
        cv2.putText(vis, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

        # แสดงผล
        cv2.imshow("Eye Center (Real-time)", vis)

        # กด q เพื่อออก
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

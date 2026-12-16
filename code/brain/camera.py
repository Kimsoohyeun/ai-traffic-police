"""
USB 카메라 화면을 대시보드에 띄우기 (OpenCV → JPEG → 브라우저로 MJPEG 스트림)

왜 이렇게 하나:
  - 카메라는 한 번에 한 프로그램만 열 수 있다. 그래서 카메라를 여는 스레드는 1개만 두고,
    가장 최근 프레임(JPEG)을 기억해 두었다가 브라우저가 몇 개 접속하든 그 프레임을 나눠 준다.
  - 카메라가 빠지거나 안 열려도 두뇌(신호 제어)는 멈추면 안 된다. 그래서 오류는 로그만 남기고
    2초 뒤 다시 열어 본다.
  - 카메라 번호는 COM 포트가 아니라 0, 1, 2… 순서 번호다. (COM 은 아두이노 같은 시리얼 장치용)

YOLOv8 객체 인식 (best.pt, 클래스: ambulance / car):
  - 프레임마다 모델을 돌려 상자와 이름·확률을 그린 화면을 대시보드로 보낸다.
  - 모델 파일이 없거나 ultralytics 가 없으면 인식 없이 원래 화면만 보낸다 (시연이 멈추면 안 되므로).
  - 마지막 프레임의 클래스별 개수를 counts 에 둔다 (/api/state 의 camera.counts 로 확인 가능).
"""
import logging
import os
import threading
import time

log = logging.getLogger("camera")

RETRY_SEC = 2.0      # 카메라가 안 열리면 이만큼 기다렸다 다시 시도
JPEG_QUALITY = 70    # 낮을수록 가볍고 흐림 (와이파이로 보는 PC 를 위해 적당히)
STREAM_FPS = 15      # 브라우저로 보내는 최대 초당 장수


def load_yolo(model_path):
    """YOLOv8 모델을 읽는다. 실패하면 None (인식 없이 화면만 보냄)."""
    if not model_path:
        return None
    if not os.path.exists(model_path):
        log.error("YOLO 모델 파일이 없음: %s — 인식 없이 화면만 보냄", model_path)
        return None
    try:
        from ultralytics import YOLO   # 무거워서 필요할 때만 가져온다
        model = YOLO(model_path)
    except Exception:
        log.exception("YOLO 모델 읽기 실패: %s — 인식 없이 화면만 보냄", model_path)
        return None
    log.info("YOLO 모델 읽음: %s 클래스 %s", model_path, model.names)
    return model


class Camera:
    def __init__(self, index, model_path=None, conf=0.5):
        self.index = index
        self.model_path = model_path       # best.pt 경로 (None 이면 인식 안 함)
        self.conf = conf                   # 이 확률보다 낮은 상자는 버린다
        self.ok = False                    # 지금 프레임을 받고 있는지 (대시보드 표시용)
        self.yolo = False                  # YOLO 인식이 켜져 있는지
        self.counts = {}                   # 마지막 프레임의 클래스별 개수 {"car": 2, "ambulance": 0}
        self._jpeg = None                  # 가장 최근 프레임 (JPEG 바이트)
        self._frame_id = 0                 # 새 프레임이 올 때마다 1씩 증가
        self._frame_at = None              # 마지막 프레임을 받은 시각 (time.monotonic)
        self._cond = threading.Condition()

    def alive(self, stale_sec=3.0):
        """마지막 프레임이 stale_sec 안에 왔으면 True. 아니면 대시보드에 "연결 끊김".
        (ok 만으로는 부족: 카메라가 멈춰 read() 가 걸려 있으면 ok 가 True 인 채로 남는다)"""
        at = self._frame_at
        return at is not None and time.monotonic() - at <= stale_sec

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="camera").start()

    def _detect(self, model, frame):
        """YOLOv8 로 한 장 인식 → 상자를 그린 그림을 돌려준다. counts 도 갱신."""
        result = model(frame, conf=self.conf, verbose=False)[0]
        names = result.names                      # {0: "ambulance", 1: "car"}
        counts = {name: 0 for name in names.values()}
        for cls in result.boxes.cls.tolist():
            counts[names[int(cls)]] += 1
        self.counts = counts
        return result.plot()                      # 상자·이름·확률을 그린 새 그림 (BGR)

    def _run(self):
        try:
            import cv2  # 없으면 카메라만 포기하고 두뇌는 계속 돈다
        except ImportError:
            log.error("opencv-python 이 없어 카메라를 띄우지 않음 (pip install opencv-python)")
            return

        # 모델은 이 스레드에서 한 번만 읽는다 (읽는 데 몇 초 걸려도 두뇌·웹은 먼저 떠 있음)
        model = load_yolo(self.model_path)
        self.yolo = model is not None

        while True:
            # CAP_DSHOW: 윈도우에서 카메라를 빨리 여는 방식
            cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                log.warning("카메라 %d 번을 열 수 없음 — %.0f초 뒤 다시 시도", self.index, RETRY_SEC)
                cap.release()
                time.sleep(RETRY_SEC)
                continue
            # 인식이 카메라보다 느리면 오래된 프레임이 쌓여 화면이 늦어진다 → 버퍼 1장만
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            log.info("카메라 %d 번 열림", self.index)

            while True:
                got, frame = cap.read()
                if not got:
                    log.warning("카메라 %d 번 프레임 읽기 실패 — 다시 엶", self.index)
                    break
                if model is not None:
                    try:
                        frame = self._detect(model, frame)
                    except Exception:
                        # 인식이 한 번 실패해도 화면은 계속 보낸다
                        log.exception("YOLO 인식 실패 (원래 화면을 보냄)")
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if not ok:
                    continue
                with self._cond:
                    self._jpeg = buf.tobytes()
                    self._frame_at = time.monotonic()
                    self._frame_id += 1
                    self.ok = True
                    self._cond.notify_all()      # 기다리던 브라우저 스트림들을 깨움

            self.ok = False
            cap.release()
            time.sleep(RETRY_SEC)

    def mjpeg(self):
        """Flask 응답용 제너레이터: 새 프레임이 올 때마다 JPEG 한 장씩 보낸다.
        브라우저 탭을 닫으면 Flask 가 이 제너레이터를 멈춘다."""
        last_id = -1
        while True:
            with self._cond:
                # 새 프레임이 올 때까지 최대 1초 기다림 (카메라가 끊겨도 무한정 막히지 않게)
                self._cond.wait_for(lambda: self._frame_id != last_id, timeout=1.0)
                if self._frame_id == last_id or self._jpeg is None:
                    continue
                last_id, jpeg = self._frame_id, self._jpeg
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n"
                   b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            time.sleep(1.0 / STREAM_FPS)

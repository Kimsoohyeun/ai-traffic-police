"""
MQTT 로 받은 영상(JPEG)을 대시보드에 띄우기 위한 보관함.

보내는 쪽 약속 (팀원 프로그램):
    traffic/tracker/frame : 트래킹 암 카메라 화면
    traffic/pose/frame    : 수신호 웹캠 화면
    내용 = JPEG 파일 바이트 그대로, 초당 5장, 가로 320px
    (보내는 쪽 예: cv2.imencode(".jpg", frame)[1].tobytes())

흐름:
    MQTT 스레드 → handle() 이 최신 한 장만 저장 → 웹 요청마다 mjpeg() 가 새 장이 오면 보내 줌
    (camera.py 의 USB 카메라와 같은 MJPEG 방식이라 <img src="/mqtt_video/tracker"> 로 바로 보인다.
     base64 로 바꿔 data: 주소에 넣는 방법도 있지만, 그러면 브라우저가 0.2초마다 물어봐야 해서
     한 번 연결해 두고 계속 받는 MJPEG 가 더 단순하다)
    3초(STALE_SEC) 넘게 안 오면 status() 가 False → 대시보드가 "연결 끊김" 을 띄운다.
"""
import logging
import threading
import time

log = logging.getLogger("mqtt_video")

JPEG_START = b"\xff\xd8"     # JPEG 파일은 항상 이 2바이트로 시작한다
STALE_SEC = 3.0              # 이 시간 넘게 새 장이 없으면 "연결 끊김"


class MqttVideo:
    def __init__(self, topics):
        """topics = {이름: 주제}  예) {"tracker": "traffic/tracker/frame"}"""
        self.names = {topic: name for name, topic in topics.items()}   # 주제 → 이름
        self.frames = {}          # 이름 -> (jpeg 바이트, 받은 시각)
        self.cond = threading.Condition()
        self._warned = set()      # 형식 경고는 이름마다 한 번만 (초당 5번씩 찍히면 로그가 묻힘)

    def name_of(self, topic):
        """영상 주제면 이름, 아니면 None"""
        return self.names.get(topic)

    def handle(self, name, payload):
        """MQTT 스레드에서 부른다. JPEG 가 아니면 버리고 경고만 (프로그램은 죽지 않음)."""
        if not payload.startswith(JPEG_START):
            if name not in self._warned:
                log.warning("무시한 영상 %s: JPEG 바이트가 아님 (앞부분 %r)", name, payload[:20])
                self._warned.add(name)
            return
        with self.cond:
            self.frames[name] = (payload, time.monotonic())
            self.cond.notify_all()

    def status(self):
        """{이름: True(받는 중) / False(3초 넘게 없음 = 연결 끊김)} — /api/state 에 실린다"""
        now = time.monotonic()
        with self.cond:
            return {name: name in self.frames and now - self.frames[name][1] <= STALE_SEC
                    for name in self.names.values()}

    def mjpeg(self, name):
        """웹 요청 하나당 하나씩 도는 생성기. 새 장이 올 때마다 보낸다."""
        last_sent = None
        while True:
            with self.cond:
                self.cond.wait(timeout=1.0)
                jpeg = self.frames.get(name, (None, 0.0))[0]
            if jpeg is None or jpeg is last_sent:
                continue
            last_sent = jpeg
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")

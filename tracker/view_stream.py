"""[PC] 스트림 화면 받아 보기: MQTT 로 오는 JPEG 화면(트래킹 암 traffic/tracker/frame, 포즈 traffic/pose/frame)을 창에 띄운다.

① 담당이 대시보드에 붙이기 전에 화면이 잘 오는지 확인하는 용도. 대시보드에서는 아래 decode_frame 과 같은 방식으로 받으면 된다.
실행:  python tracker/view_stream.py --broker 192.168.0.42                            (트래킹 암 화면, q 로 종료)
       python tracker/view_stream.py --broker 192.168.0.42 --topic traffic/pose/frame   (포즈 웹캠 화면)
필요:  paho-mqtt 2.x, opencv-python, numpy
"""
import sys
import threading
import time

import cv2
import numpy as np
import paho.mqtt.client as mqtt

TOPIC = "traffic/tracker/frame"
WINDOW = "Tracker stream"


def decode_frame(payload: bytes):
    """MQTT 메시지(JPEG 바이트) → BGR 이미지(numpy uint8, HxWx3). 깨진 데이터면 None"""
    return cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)


def main() -> None:
    broker = sys.argv[sys.argv.index("--broker") + 1] if "--broker" in sys.argv else "127.0.0.1"
    topic = sys.argv[sys.argv.index("--topic") + 1] if "--topic" in sys.argv else TOPIC
    latest = {"frame": None, "count": 0}
    lock = threading.Lock()

    def on_message(client, userdata, msg) -> None:
        frame = decode_frame(msg.payload)
        if frame is None:
            print("[받기] JPEG 를 풀 수 없는 메시지를 건너뜀")
            return
        with lock:
            latest["frame"] = frame
            latest["count"] += 1

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = lambda c, u, f, rc, p: (print(f"[MQTT] 연결 {rc}"), c.subscribe(topic))
    client.on_message = on_message
    client.connect(broker, 1883, keepalive=30)
    client.loop_start()
    print(f"{broker} 의 {topic} 기다리는 중 (q 종료)")
    start = time.time()
    try:
        while True:
            with lock:
                frame, count = latest["frame"], latest["count"]
            if frame is not None:
                cv2.imshow(WINDOW, frame)          # 창 이름은 그대로, 제목에 주제를 표시
                cv2.setWindowTitle(WINDOW, f"{topic}  {count} frames, {count / (time.time() - start):.1f}/s")
            if cv2.waitKey(30) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        client.loop_stop()
        client.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

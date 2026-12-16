"""④ 웹캠 포즈 인식 → MQTT traffic/pose 발행.

수신호 3가지 (gestures.py 참고)
- 양팔 벌림            → STOP_ALL (전체 정지)
- 왼손 들고 오른손 흔듦 → STOP_EW  (남북 진행)
- 오른손 들고 왼손 흔듦 → STOP_NS  (동서 진행)

실행 (conda 환경 pose):
  C:\\Users\\Admin\\miniconda3\\envs\\pose\\python.exe pose_publisher.py --broker 192.168.x.x
브로커가 없어도 화면 판정은 동작한다(발행만 건너뜀). 종료: 영상 창에서 q
웹캠 화면(판정 글자 포함)도 traffic/pose/frame 으로 보낸다(JPEG, 초당 5장). 끄려면 --no-stream
"""
import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
import paho.mqtt.client as mqtt
from mediapipe.tasks.python import BaseOptions, vision

from gestures import (LEFT_SHOULDER, LEFT_WRIST, RIGHT_SHOULDER, RIGHT_WRIST,
                      GestureClassifier, HoldFilter, Point)

TOPIC_POSE = "traffic/pose"
TOPIC_HELLO = "traffic/hello/pose"
PUBLISH_INTERVAL_S = 0.5
# 화면 보내기 (CLAUDE.md 3절 약속)
TOPIC_FRAME = "traffic/pose/frame"   # 웹캠 화면 JPEG 바이트 (트래킹 암의 traffic/tracker/frame 과 같은 형식)
STREAM_FPS = 5                       # 초당 보낼 장 수
STREAM_WIDTH = 320                   # 보낼 때 줄일 가로 크기(px)
JPEG_QUALITY = 60
DEFAULT_MODEL = Path(__file__).parent / "models" / "pose_landmarker_lite.task"
LABELS = {"STOP_ALL": "STOP ALL", "STOP_EW": "GO N-S", "STOP_NS": "GO E-W", "NONE": "-"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--broker", default="127.0.0.1", help="MQTT 브로커 IP (① 담당 PC)")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--camera", type=int, default=0, help="웹캠 번호 (노트북 내장은 보통 0)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--no-stream", action="store_true", help="웹캠 화면은 보내지 않고 포즈 값만 발행")
    return p.parse_args()


def connect_mqtt(broker: str, port: int) -> mqtt.Client:
    # 끊겨도 loop_start가 알아서 다시 붙는다. 프로그램이 갑자기 꺼지면 브로커가 offline을 대신 발행한다(유언 메시지)
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="pose")
    client.will_set(TOPIC_HELLO, "offline", qos=1, retain=True)
    def on_connect(c: mqtt.Client, userdata, flags, reason_code, properties) -> None:
        if reason_code == 0:
            print(f"MQTT 연결: {broker}:{port}")
            c.publish(TOPIC_HELLO, "online", qos=1, retain=True)
        else:
            print(f"MQTT 연결 실패: {reason_code}")

    client.on_connect = on_connect
    client.connect_async(broker, port, keepalive=10)
    client.loop_start()
    return client


def to_points(result) -> dict[int, Point] | None:
    # 받는 것: PoseLandmarkerResult. 돌려주는 것: 첫 번째 사람의 {랜드마크 번호: Point}, 사람이 없으면 None
    if not result.pose_landmarks:
        return None
    person = result.pose_landmarks[0]
    return {i: Point(lm.x, lm.y, lm.visibility if lm.visibility is not None else 0.0)
            for i, lm in enumerate(person)}


def send_frame(client: mqtt.Client, view) -> None:
    # 받는 것: 화면에 보이는 BGR 이미지. 줄이고 JPEG 로 압축해 보낸다(한 장 약 10KB)
    h, w = view.shape[:2]
    small = cv2.resize(view, (STREAM_WIDTH, int(h * STREAM_WIDTH / w)))
    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if ok:
        client.publish(TOPIC_FRAME, jpg.tobytes(), qos=0)


def draw(frame_bgr, points: dict[int, Point] | None, raw: str, stable: str, mqtt_ok: bool):
    # 판정은 원본 기준, 화면만 거울처럼 뒤집어 보여 준다(관제사가 보기 편하게)
    h, w = frame_bgr.shape[:2]
    if points:
        for i, color in ((LEFT_SHOULDER, (255, 0, 0)), (LEFT_WRIST, (255, 0, 0)),
                         (RIGHT_SHOULDER, (0, 0, 255)), (RIGHT_WRIST, (0, 0, 255))):
            p = points[i]
            cv2.circle(frame_bgr, (int(p.x * w), int(p.y * h)), 8, color, -1)
    view = cv2.flip(frame_bgr, 1)
    cv2.putText(view, f"SEND: {LABELS[stable]}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    cv2.putText(view, f"now: {LABELS[raw]}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(view, "blue=LEFT red=RIGHT", (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(view, "MQTT OK" if mqtt_ok else "MQTT OFF", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if mqtt_ok else (0, 0, 255), 2)
    return view


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"모델 파일이 없습니다: {args.model}")

    client = connect_mqtt(args.broker, args.port)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("웹캠을 열 수 없습니다")

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(args.model)),
        running_mode=vision.RunningMode.VIDEO,   # 영상 모드: 앞 프레임 결과를 이어 써서 빠르고 덜 흔들린다
        num_poses=1,
    )
    classifier = GestureClassifier()
    holder = HoldFilter(hold_s=0.5)
    last_sent = 0.0
    last_value = None
    next_frame = 0.0

    try:
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()                     # BGR (H, W, 3) uint8
                if not ok:
                    print("카메라 프레임을 읽지 못했습니다")
                    break
                now = time.monotonic()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # MediaPipe는 RGB를 받는다
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(now * 1000))

                points = to_points(result)
                raw = classifier.update(now, points)
                stable = holder.update(now, raw)

                if now - last_sent >= PUBLISH_INTERVAL_S:
                    client.publish(TOPIC_POSE, stable, qos=0)
                    last_sent = now
                    if stable != last_value:
                        print(f"포즈: {stable} ({LABELS[stable]})")
                        last_value = stable

                view = draw(frame, points, raw, stable, client.is_connected())
                cv2.imshow("pose (q: quit)", view)
                if not args.no_stream and now >= next_frame and client.is_connected():
                    send_frame(client, view)
                    next_frame = now + 1.0 / STREAM_FPS
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if client.is_connected():
            client.publish(TOPIC_HELLO, "offline", qos=1, retain=True).wait_for_publish(timeout=1)
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()

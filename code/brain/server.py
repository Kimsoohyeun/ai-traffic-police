"""
① 두뇌 서버 = MQTT 연결 + 상태 기계 타이머 + Flask 웹 대시보드

실행:
    python brain/server.py --broker 127.0.0.1
    → 브라우저에서 http://localhost:5000  (같은 와이파이의 다른 PC는 http://<이 PC IP>:5000)

스레드 3개가 함께 돈다.
  1) paho-mqtt 스레드 : 메시지를 받으면 brain.handle_message() 호출
  2) 타이머 스레드    : 0.1초마다 brain.tick(), traffic/signal 을 0.5초마다(바뀌면 즉시) 발행
  3) Flask(메인)      : 대시보드 화면과 버튼 처리
Brain 안의 자물쇠(lock)가 세 스레드가 동시에 상태를 망가뜨리지 않게 막는다.

MQTT 주제와 형식은 CLAUDE.md 3절(팀 계약) 그대로다. 바꾸지 말 것.
"""
import argparse
import json
import logging
import os
import threading
import time
from datetime import datetime

import paho.mqtt.client as mqtt
from flask import Flask, Response, jsonify, render_template, request

from camera import Camera
from mqtt_video import STALE_SEC, MqttVideo
from state_machine import DIRS, BadMessage, Brain

log = logging.getLogger("server")

# 두뇌가 구독하는 주제 (QoS 는 보내는 쪽 약속에 맞춤)
SUBSCRIPTIONS = [
    ("traffic/queue", 0),
    ("traffic/emergency", 0),
    ("traffic/pose", 0),
    ("traffic/interlock", 1),
    ("traffic/estop", 1),
    ("traffic/hello/+", 1),
]
# 대시보드 5·6번째 카드에 띄우는 MQTT 영상 (JPEG 바이트 그대로, 초당 5장, 가로 320px)
# 이름은 /mqtt_video/<이름> 주소와 dashboard.html 에서 쓴다.
MQTT_VIDEOS = {
    "tracker": "traffic/tracker/frame",   # 트래킹 암 카메라 화면
    "pose": "traffic/pose/frame",         # 수신호 웹캠 화면
}
SUBSCRIPTIONS += [(topic, 0) for topic in MQTT_VIDEOS.values()]
SIGNAL_PERIOD = 0.5   # 3절: traffic/signal 은 0.5초마다 (하트비트 겸용)
TICK_PERIOD = 0.1

# ---------- 팔 자세 버튼 (arms.json) ----------
ARMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arms.json")
# 카메라 YOLOv8 모델: 프로젝트 맨 위 폴더의 best.pt (brain/ 의 한 단계 위)
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "best.pt")
ARM_POSES = ("A", "B", "C", "D", "U")
# 자세 하나 = 서보 4개 각도 → "S1,180" 같은 줄 4개를 이 주제로 보낸다 (web_servo.py 와 같은 형식).
# 팔마다 주제를 나눈다: 팔 2대가 모두 class/servo 하나를 들으면 두 팔이 같이 움직이기 때문.
# ※ 3절 계약에 없는 주제다. 팔 쪽 프로그램(mqtt_servo.py)이 class/servo/<팔> 을 구독해야 움직인다.
ARM_TOPIC = "class/servo/{arm}"
# 쓰는 팔은 W, E 2대 (arms.json 키 = 주제 class/servo/<팔> = 화면 이름)
ARM_NAMES = ("W", "E")

# ---------- 신호 위상 → 팔 자세 (팔 2대: 남북진행.png / 동서진행.png) ----------
# 남북진행: W·E 팔이 동서 도로를 가로막음 → 남북 차만 지나감
# 동서진행: 남북진행에서 두 팔의 S1(밑판)을 반시계방향으로 90도 돌린 자세 → 남북 도로를 가로막음
# arms.json 에서 A 와 C 는 S1 만 90도 다르다 (W: 0↔90, E: 90↔180).
# 서보는 보통 각도가 커질수록 반시계방향으로 돈다 → 남북진행 = C, 동서진행 = A(= C 의 S1 + 90).
# ※ 실제로 팔이 반대로 서면 아래 두 글자만 서로 바꾸면 된다.
PHASE_POSE = {"NS": "C", "EW": "A"}
# 남북↔동서 전환 때 U(들어 올림)를 거친다. U 이동이 끝날 때까지 기다리는 시간 계산용:
SERVO_DEG_TIME = 0.015   # 펌웨어(main.cpp) STEP_DELAY = 15ms 에 1도
U_MARGIN = 1.0           # 시리얼 왕복·Done 응답 여유(초)


def load_arms():
    """arms.json 을 읽어 {팔: {"poses": {"A": [4개 각도], ...}}} 로 돌려준다.
    누를 때마다 다시 읽는다 → 각도를 고쳐 저장하면 서버를 다시 켜지 않아도 바로 반영된다.
    형식이 틀리면 ValueError (어디가 틀렸는지 메시지에 적음)."""
    with open(ARMS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    arms = {}
    for name, cfg in data.items():
        if not isinstance(cfg, dict):     # "설명" 같은 글은 건너뜀
            continue
        poses = {}
        for p in ARM_POSES:
            angles = cfg.get(p)
            if (not isinstance(angles, list) or len(angles) != 4
                    or not all(isinstance(a, int) and 0 <= a <= 180 for a in angles)):
                raise ValueError(f"arms.json 의 {name}.{p} 는 0~180 정수 4개여야 함: {angles!r}")
            poses[p] = angles
        arms[name] = {"poses": poses}
    return arms


def setup_logging():
    """화면 + 파일(brain/logs/brain_날짜_시각.log) 둘 다에 기록. 발표 때 근거 자료로 쓴다."""
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, datetime.now().strftime("brain_%Y%m%d_%H%M%S.log"))
    fmt = logging.Formatter("%(asctime)s [%(name)s] %(levelname)s %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(fmt)
        root.addHandler(handler)
    # 대시보드가 0.3초마다 상태를 물어보므로 Flask 접속 로그는 끈다(너무 시끄러움)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    return path


def main():
    parser = argparse.ArgumentParser(description="① 두뇌 + 웹 대시보드")
    parser.add_argument("--broker", default="192.168.0.42", help="MQTT 브로커 IP (기본 192.168.0.42)")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    parser.add_argument("--web-port", type=int, default=5000)
    # 카메라 번호(0,1,2…). 이 PC 에서는 0 = 내장 카메라, 1 = USB 카메라였다. -1 이면 카메라 끔.
    parser.add_argument("--camera", type=int, default=1, help="USB 카메라 번호 (기본 1, -1=끔)")
    # 카메라 화면에 YOLOv8 객체 인식 (ambulance/car). 빈 글자("")로 주면 인식 끔.
    parser.add_argument("--model", default=DEFAULT_MODEL, help="YOLOv8 모델 (기본 프로젝트 폴더의 best.pt)")
    parser.add_argument("--conf", type=float, default=0.5, help="인식 최소 확률 (기본 0.5)")
    args = parser.parse_args()

    log_path = setup_logging()
    log.info("로그 파일: %s", log_path)

    # 카메라: 별도 스레드에서 연다 (안 열려도 두뇌는 그대로 동작)
    camera = None
    if args.camera >= 0:
        camera = Camera(args.camera, model_path=args.model or None, conf=args.conf)
        camera.start()

    brain = Brain(time.monotonic())
    videos = MqttVideo(MQTT_VIDEOS)      # MQTT 로 받은 영상 보관함
    mqtt_state = {"connected": False}
    # 팔 2대에 마지막으로 보낸 위상 ("NS"/"EW"). None = 아직 안 보냄(또는 비상정지로 초기화)
    # gen = 전환 번호. U 를 기다리는 동안 새 전환이 오면 번호가 바뀌어 옛 전환은 그만둔다.
    arm_state = {"phase": None, "gen": 0}

    # ------------------------------------------------------------------
    # MQTT
    # ------------------------------------------------------------------
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="brain")
    # 유언 메시지: 두뇌가 갑자기 죽으면 브로커가 대신 offline 을 알려 준다
    client.will_set("traffic/hello/brain", "offline", qos=1, retain=True)
    # 끊기면 1초~5초 간격으로 알아서 다시 접속
    client.reconnect_delay_set(min_delay=1, max_delay=5)

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("브로커 접속 실패: %s", reason_code)
            return
        mqtt_state["connected"] = True
        log.info("브로커 접속 성공 (%s:%d)", args.broker, args.mqtt_port)
        # 재접속 때도 다시 구독해야 하므로 on_connect 안에서 구독한다
        client.subscribe(SUBSCRIPTIONS)
        client.publish("traffic/hello/brain", "online", qos=1, retain=True)
        client.publish("traffic/mode", brain.mode, qos=1, retain=True)

    def on_disconnect(client, userdata, flags, reason_code, properties):
        mqtt_state["connected"] = False
        log.warning("브로커 연결 끊김 (%s) — 자동 재접속 시도", reason_code)

    def on_message(client, userdata, msg):
        # 영상은 글자가 아니라 바이트이므로 utf-8 로 풀기 전에 따로 처리한다
        video_name = videos.name_of(msg.topic)
        if video_name:
            try:
                videos.handle(video_name, msg.payload)
            except Exception:
                log.exception("영상 처리 중 오류 %s", msg.topic)
            return
        try:
            payload = msg.payload.decode("utf-8")
            brain.handle_message(msg.topic, payload, time.monotonic())
        except (BadMessage, UnicodeDecodeError) as e:
            # 3절: 형식이 틀린 메시지는 무시하고 로그만 남긴다
            log.warning("무시한 메시지 %s %r: %s", msg.topic, msg.payload[:100], e)
        except Exception:
            # 예상 못 한 오류도 MQTT 스레드를 죽이면 안 된다
            log.exception("메시지 처리 중 오류 %s", msg.topic)

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message
    # connect_async: 브로커가 아직 안 켜져 있어도 프로그램은 뜨고, 켜지면 접속된다
    client.connect_async(args.broker, args.mqtt_port, keepalive=10)
    client.loop_start()

    # ------------------------------------------------------------------
    # 신호 → 팔 2대 자세
    # ------------------------------------------------------------------
    PHASE_NAME = {"NS": "남북진행", "EW": "동서진행"}

    def publish_pose(arms, pose, order):
        """두 팔(W, E)에 자세 하나를 보낸다. order = 서보를 보내는 순서 (예: (1, 2, 3, 4))"""
        for arm in ARM_NAMES:
            topic = ARM_TOPIC.format(arm=arm)
            angles = arms[arm]["poses"][pose]
            for num in order:
                client.publish(topic, f"S{num},{angles[num - 1]}", qos=1)

    def u_wait_time(arms):
        """U 자세까지 가는 데 걸리는 최대 시간(초).
        펌웨어는 서보를 한 번에 하나씩, 1도에 STEP_DELAY(15ms)씩 움직인다
        → 팔 하나의 시간 = (각 서보가 움직일 각도의 합) × 0.015초. 두 팔은 동시에 움직이므로 큰 쪽.
        남북/동서 어느 자세에서 출발해도 충분하도록 둘 중 큰 값을 쓴다."""
        worst = 0
        for arm in ARM_NAMES:
            u = arms[arm]["poses"]["U"]
            for pose in PHASE_POSE.values():
                cur = arms[arm]["poses"][pose]
                worst = max(worst, sum(abs(a - b) for a, b in zip(cur, u)))
        return worst * SERVO_DEG_TIME + U_MARGIN

    def run_transition(gen, phase, arms):
        """(별도 스레드) U 자세 → 기다림 → 목표 자세.
        왜 기다리나: mqtt_servo.py 는 서보마다 '마지막 값'만 남기므로, U 와 목표를 한꺼번에
        보내면 U 가 덮어써져 건너뛴다. 그래서 U 이동이 끝날 시간만큼 기다렸다가 보낸다."""
        pose = PHASE_POSE[phase]
        # U 는 어깨(S2)부터: 팔을 먼저 들어 올린 뒤 밑판(S1)을 돌려야 도로 위를 쓸지 않는다
        publish_pose(arms, "U", (2, 1, 3, 4))
        wait = u_wait_time(arms)
        brain.note(f"팔 W·E → U (들어 올림) — {wait:.1f}초 뒤 {PHASE_NAME[phase]}")
        end = time.monotonic() + wait
        while time.monotonic() < end:
            time.sleep(0.1)
            with brain.lock:
                stopped = brain.mode == "ESTOP"
            if stopped or gen != arm_state["gen"]:
                # 비상정지됐거나 그 사이 다른 위상으로 또 바뀌었으면 이 전환은 버린다
                return
        # 목표 자세는 S1(밑판 회전) → S2(어깨 내림) 순서: 들린 채로 돌고 나서 내려온다
        publish_pose(arms, pose, (1, 2, 3, 4))
        brain.note(f"팔 W·E → {PHASE_NAME[phase]} (자세 {pose})")

    def update_arms(sig, mode):
        """새 위상이 초록(G)이 되는 순간에만 팔을 돌린다.
        Y·ALL-RED 동안은 그대로 둔다 (팔이 2대라 '모두 막음' 자세가 없음).
        자세를 바꿀 때는 항상 U(들어 올림)를 거쳐서 간다."""
        if mode == "ESTOP":
            # 비상정지는 mqtt_servo.py 가 직접 처리한다. 움직이다 멈췄을 수 있으므로
            # 기억을 지워서, 해제 후 처음 초록이 될 때 자세를 다시 보내게 한다.
            arm_state["phase"] = None
            arm_state["gen"] += 1     # U 를 기다리던 전환이 있으면 취소
            return
        if sig["N"] == "G":
            phase = "NS"
        elif sig["E"] == "G":
            phase = "EW"
        else:
            return
        if phase == arm_state["phase"] or not mqtt_state["connected"]:
            return   # 이미 그 자세 / 브로커 끊김이면 다음 tick 에 다시 시도
        try:
            arms = load_arms()
            missing = [a for a in ARM_NAMES if a not in arms]
            if missing:
                raise ValueError(f"팔 {missing} 이 없음")
        except (OSError, ValueError) as e:
            log.error("arms.json 읽기 실패 — 팔 자세를 못 보냄: %s", e)
            return
        # 항상 U 를 거친다. 처음 시작·비상정지 해제 직후에는 팔이 어디 있는지 모르므로
        # 오히려 더 필요하다 (어깨가 내려간 채로 밑판이 돌면 도로 위를 쓸고 지나간다)
        arm_state["phase"] = phase
        arm_state["gen"] += 1
        threading.Thread(target=run_transition, args=(arm_state["gen"], phase, arms),
                         daemon=True, name="arm-transition").start()

    # ------------------------------------------------------------------
    # 타이머 스레드: 상태 기계를 돌리고 신호를 발행
    # ------------------------------------------------------------------
    def ticker():
        last_sent_at = 0.0
        last_signal = None
        last_mode = None
        while True:
            try:
                now = time.monotonic()
                brain.tick(now)
                with brain.lock:
                    signal = brain.signal_string()
                    sig = brain.signal_dict()
                    mode = brain.mode
                update_arms(sig, mode)
                if mode != last_mode:
                    # 3절: traffic/mode 는 바뀔 때, QoS1, retain
                    client.publish("traffic/mode", mode, qos=1, retain=True)
                    last_mode = mode
                # 0.5초마다 반복 + 신호가 바뀌면 기다리지 않고 바로 (비상정지가 늦지 않게)
                if signal != last_signal or now - last_sent_at >= SIGNAL_PERIOD:
                    client.publish("traffic/signal", signal, qos=0, retain=False)
                    last_sent_at = now
                    last_signal = signal
            except Exception:
                log.exception("타이머 스레드 오류 (계속 진행)")
            time.sleep(TICK_PERIOD)

    threading.Thread(target=ticker, daemon=True, name="ticker").start()

    # ------------------------------------------------------------------
    # Flask 대시보드
    # ------------------------------------------------------------------
    app = Flask(__name__)
    # 왜: Flask 는 debug 가 아니면 HTML 템플릿을 처음 한 번만 읽고 기억(캐시)한다.
    #     이 설정을 켜면 dashboard.html 을 고친 뒤 브라우저 새로고침만 해도 반영된다.
    app.config["TEMPLATES_AUTO_RELOAD"] = True

    @app.get("/")
    def index():
        return render_template("dashboard.html")

    @app.get("/api/state")
    def api_state():
        state = brain.snapshot(time.monotonic())
        state["mqtt_connected"] = mqtt_state["connected"]
        state["broker"] = f"{args.broker}:{args.mqtt_port}"
        state["camera"] = None if camera is None else {
            "index": camera.index, "ok": camera.ok,
            "yolo": camera.yolo, "counts": camera.counts,   # YOLO 켜짐 여부, 클래스별 개수
        }
        state["arm_phase"] = arm_state["phase"]   # 대시보드 그림의 팔 방향
        state["videos"] = videos.status()          # {"tracker": True/False, ...} False = 연결 끊김
        # USB(전체) 카메라도 같은 규칙: 3초 넘게 새 프레임이 없거나 카메라를 껐으면 끊김
        state["videos"]["camera"] = camera is not None and camera.alive(STALE_SEC)
        return jsonify(state)

    @app.get("/video")
    def video():
        """USB 카메라 화면 (MJPEG). 대시보드의 <img src="/video"> 가 이걸 계속 받아 그린다."""
        if camera is None:
            return "카메라 꺼짐 (--camera -1)", 404
        return Response(camera.mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/mqtt_video/<name>")
    def mqtt_video(name):
        """MQTT 로 받은 영상 (MJPEG). name = MQTT_VIDEOS 의 이름. 대시보드 5·6번째 카드."""
        if name not in MQTT_VIDEOS:
            return f"모르는 영상 이름: {name}", 404
        return Response(videos.mjpeg(name), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.post("/api/estop")
    def api_estop():
        on = bool((request.get_json(silent=True) or {}).get("on"))
        # 1) 다른 프로그램(팔 브리지)에게 알림 — 3절: QoS1, retain
        client.publish("traffic/estop", "1" if on else "0", qos=1, retain=True)
        # 2) 브로커가 끊겨 있어도 두뇌는 바로 멈추도록 직접도 적용한다
        #    (브로커에서 같은 값이 되돌아와도 결과는 같으므로 문제없다)
        brain.set_estop(on)
        brain.tick(time.monotonic())   # 다음 tick(0.1초)을 기다리지 않고 바로 모두 R
        if not mqtt_state["connected"]:
            return jsonify(ok=True, msg="브로커 끊김! 두뇌만 정지함 (팔은 2초 하트비트로 스스로 R)")
        return jsonify(ok=True, msg="비상정지 ON" if on else "비상정지 OFF — 모드를 다시 고르세요")

    @app.post("/api/mode")
    def api_mode():
        mode = (request.get_json(silent=True) or {}).get("mode")
        ok, msg = brain.set_user_mode(mode)
        return jsonify(ok=ok, msg=msg), (200 if ok else 400)

    @app.post("/api/manual")
    def api_manual():
        cmd = (request.get_json(silent=True) or {}).get("cmd")
        if not brain.set_manual(cmd):
            return jsonify(ok=False, msg=f"알 수 없는 명령: {cmd}"), 400
        return jsonify(ok=True, msg=f"MANUAL 입력: {cmd}")

    @app.post("/api/queue")
    def api_queue():
        """대체 입력: YOLO 가 없을 때 대기 대수를 직접 넣는다. {"clear":true} 면 지운다."""
        data = request.get_json(silent=True) or {}
        if data.get("clear"):
            brain.set_dashboard_queue(None)
            return jsonify(ok=True, msg="대시보드 대기 대수 지움")
        try:
            queue = {d: max(0, int(data.get(d, 0))) for d in DIRS}
        except (TypeError, ValueError):
            return jsonify(ok=False, msg="숫자를 넣어 주세요"), 400
        brain.set_dashboard_queue(queue)
        return jsonify(ok=True, msg=f"대기 대수 적용: {queue}")

    @app.get("/api/arms")
    def api_arms():
        """대시보드가 버튼을 만들 때 쓴다 (arms.json 에 팔을 추가하면 버튼 줄도 늘어남)."""
        try:
            return jsonify(ok=True, arms=load_arms())
        except (OSError, ValueError) as e:
            return jsonify(ok=False, msg=f"arms.json 읽기 실패: {e}"), 500

    @app.post("/api/arm")
    def api_arm():
        """팔 하나를 A/B/C/D/U 자세로. {"arm":"N","pose":"A"}"""
        data = request.get_json(silent=True) or {}
        arm, pose = data.get("arm"), str(data.get("pose", "")).upper()
        # 비상정지 중에는 팔을 움직이지 않는다
        with brain.lock:
            stopped = brain.mode == "ESTOP"
        if stopped:
            return jsonify(ok=False, msg="비상정지 중 — 팔 자세 버튼은 막혀 있음"), 409
        try:
            arms = load_arms()
        except (OSError, ValueError) as e:
            return jsonify(ok=False, msg=f"arms.json 읽기 실패: {e}"), 500
        if arm not in arms or pose not in ARM_POSES:
            return jsonify(ok=False, msg=f"알 수 없는 팔/자세: {arm} {pose}"), 400
        if not mqtt_state["connected"]:
            return jsonify(ok=False, msg="브로커 끊김 — 보내지 못함"), 503

        angles = arms[arm]["poses"][pose]
        topic = ARM_TOPIC.format(arm=arm)
        # 서보 1~4번 순서대로 한 줄씩 (같은 연결에서 보낸 메시지는 순서가 지켜진다)
        for num, angle in enumerate(angles, start=1):
            client.publish(topic, f"S{num},{angle}", qos=1)
        brain.note(f"팔 {arm} 자세 {pose} → {topic} {angles}")
        return jsonify(ok=True, msg=f"팔 {arm} → {pose} {angles}")

    @app.post("/api/servo")
    def api_servo():
        """서보 하나 각도 직접 설정 (web_servo.py 와 같은 S번호,각도 형식). {"arm":"N","servo":1,"angle":120}
        arms.json 각도를 맞출 때 쓴다."""
        data = request.get_json(silent=True) or {}
        arm = data.get("arm")
        try:
            num, angle = int(data["servo"]), int(data["angle"])
        except (KeyError, TypeError, ValueError):
            return jsonify(ok=False, msg="servo, angle 값이 필요함"), 400
        if arm not in ARM_NAMES or not (1 <= num <= 4 and 0 <= angle <= 180):
            return jsonify(ok=False, msg="팔 W/E, 서보 1~4, 각도 0~180"), 400
        with brain.lock:
            stopped = brain.mode == "ESTOP"
        if stopped:
            return jsonify(ok=False, msg="비상정지 중 — 서보 각도 설정은 막혀 있음"), 409
        if not mqtt_state["connected"]:
            return jsonify(ok=False, msg="브로커 끊김 — 보내지 못함"), 503
        topic = ARM_TOPIC.format(arm=arm)
        client.publish(topic, f"S{num},{angle}", qos=1)
        brain.note(f"팔 {arm} 서보 S{num} → {angle}도 ({topic})")
        return jsonify(ok=True, msg=f"팔 {arm} S{num},{angle}")

    log.info("대시보드: http://localhost:%d", args.web_port)
    try:
        # 0.0.0.0 = 같은 네트워크의 다른 PC 에서도 접속 가능
        app.run(host="0.0.0.0", port=args.web_port, threaded=True, use_reloader=False)
    finally:
        # Ctrl+C 로 끝낼 때 offline 을 남기고 정리
        info = client.publish("traffic/hello/brain", "offline", qos=1, retain=True)
        if mqtt_state["connected"]:
            info.wait_for_publish(timeout=1)
        client.disconnect()
        client.loop_stop()


if __name__ == "__main__":
    main()

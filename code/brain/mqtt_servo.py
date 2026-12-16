"""[PC] MQTT 토픽 class/servo/<팔> 에서 각도를 받아 시리얼로 아두이노(Uno) 2대에 보낸다.

Uno에는 네트워크가 없으므로 PC가 중계한다:
    MQTT 브로커 --(class/servo/E)--> 이 프로그램 --(COM6 "S1,120\\n")--> Uno(팔 E) --> 서보
                --(class/servo/W)-->              --(COM7 "S1,120\\n")--> Uno(팔 W) --> 서보
    (두 Uno 모두 src/main.cpp 가 업로드되어 있어야 한다)
    팔마다 주제를 나눈 이유: 두 팔이 class/servo 하나를 같이 들으면 두 팔이 똑같이 움직이기 때문.
    대시보드(server.py)의 팔 자세 버튼·서보 각도 설정이 class/servo/<팔> 로 보낸다.

설치:  pip install paho-mqtt pyserial
실행:  python mqtt_servo.py        <- 팔과 포트는 아래 ARMS (장치관리자에서 확인)

[구독]
  class/servo/W, class/servo/E : "S<서보번호>,<각도>"  예) S1,120   (서보 1~4, 각도 0~180 정수)
  class/estop, traffic/estop   : 1 = 비상정지, 0 = 해제 (두 팔 모두)
                1이면 움직이던 서보도 즉시 멈추고, 0이 올 때까지 서보 명령을 무시한다.
                비상정지로 중단/무시된 명령은 해제 후에도 다시 실행하지 않는다.
                (traffic/estop = 대시보드 비상정지 버튼. 이것도 들어야 대시보드 버튼으로 팔이 멈춘다)
[발행]
  class/hello/soongyukwon : 5초마다 "online,<이 PC의 IP>", 연결이 끊기면 "offline"

보내기 예: mosquitto_pub -h 192.168.0.19 -t class/servo/E -m "S1,120"
           mosquitto_pub -h 192.168.0.19 -t class/estop -m 1
끝내려면 Ctrl+C. (PlatformIO 시리얼 모니터는 꺼 둘 것: 포트는 한 곳만 열 수 있다)
"""
import socket
import threading
import time
from collections import deque

import paho.mqtt.client as mqtt
import serial

BROKER = "127.0.0.1"
PORT = 1883
KEEPALIVE = 10                    # 초. 비정상 종료 시 브로커가 약 1.5배 뒤에 offline을 대신 발행
TOPIC_PREFIX = "class/servo/"     # + 팔 이름 (class/servo/W, class/servo/E)
TOPICS_ESTOP = ("class/estop", "traffic/estop")
TOPIC_HELLO = "class/hello/soongyukwon"
HELLO_INTERVAL = 5                # 초
# 팔 이름 -> COM 포트. 팔과 포트가 반대로 움직이면 여기 두 값을 맞바꾼다.
ARMS = {"E": "COM6", "W": "COM7"}
BAUD = 9600

SERVO_COUNT = 4

stop_hello = threading.Event()


class Arm:
    """팔 1대 = Uno 1개 = COM 포트 1개. 예전 전역 변수(ser, pending, estop...)를 팔마다 하나씩 갖는다."""

    def __init__(self, name, port):
        self.name = name
        self.port = port
        self.ser = None
        # 아직 안 보낸 명령 [(서보번호, 각도), ...] — 온 순서대로 보낸다.
        # 예전에는 {서보번호: 각도} 라서 서보마다 마지막 값만 남았다. 그러면 두뇌가 보낸
        # U(들어 올림) → 목표 자세 중, 팔이 바쁠 때 U 의 S2(올림)가 목표의 S2(내림)에 덮여 U 가 사라졌다.
        # 이제는 '바로 앞 명령과 같은 서보'일 때만 덮어쓴다 (슬라이더를 끌 때 쌓이지 않게).
        self.pending = deque()
        self.estop = False                # 비상정지 1이면 True -> 서보 명령 무시
        self.new_angle = threading.Event()
        # pending, estop, 시리얼 쓰기를 함께 보호한다.
        # (비상정지 확인과 전송 사이에 "!"가 끼어들어, 정지 뒤에 명령이 나가는 일을 막는다)
        self.lock = threading.Lock()


arms = {name: Arm(name, port) for name, port in ARMS.items()}


def parse_command(payload: bytes):
    """'S1,120' -> (1, 120). 잘못된 값이면 None"""
    text = payload.decode(errors="ignore").strip()
    if text[:1] not in ("S", "s") or "," not in text:
        return None
    num_str, angle_str = text[1:].split(",", 1)
    try:
        num, angle = int(num_str), int(angle_str)
    except ValueError:
        return None
    if not (1 <= num <= SERVO_COUNT and 0 <= angle <= 180):
        return None
    return num, angle


def get_local_ip():
    """브로커와 통신할 때 쓰는 이 PC의 IP (UDP connect는 실제로 패킷을 보내지 않는다)"""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect((BROKER, PORT))
        return s.getsockname()[0]


def publish_online(client):
    try:
        client.publish(TOPIC_HELLO, f"online,{get_local_ip()}")
    except OSError as e:
        print("[HELLO] IP 확인 실패:", e)


def hello_loop(client):
    """서보 이동을 기다리는 동안에도 5초 간격이 유지되도록 별도 스레드에서 돈다"""
    while not stop_hello.wait(HELLO_INTERVAL):
        if client.is_connected():
            publish_online(client)


def on_connect(client, userdata, flags, reason_code, properties=None):
    if reason_code == 0:
        topics = [(t, 1) for t in TOPICS_ESTOP] + [(TOPIC_PREFIX + name, 1) for name in arms]
        print(f"[MQTT] {BROKER}:{PORT} 연결됨, 구독: {', '.join(t for t, _ in topics)}")
        client.subscribe(topics)                            # 재연결될 때도 다시 구독된다
        publish_online(client)
    else:
        print("[MQTT] 연결 실패:", reason_code)


def on_estop(payload: bytes):
    text = payload.decode(errors="ignore").strip()
    if text not in ("0", "1"):
        print(f"[ESTOP] 무시 (0 또는 1 아님): {payload!r}")
        return
    on = text == "1"
    for arm in arms.values():         # 비상정지는 두 팔 모두
        with arm.lock:
            arm.estop = on
            if on:
                arm.pending.clear()   # 아직 안 보낸 명령도 버린다
            try:
                arm.ser.write(b"!\n" if on else b"R\n")
            except serial.SerialException as e:
                print(f"[ESTOP] 팔 {arm.name}({arm.port}) Uno로 전송 실패! USB 연결 확인:", e)
                continue
        print(f"[ESTOP] 팔 {arm.name}:", "비상정지 ON - 서보 명령 무시" if on else "해제 - 서보 명령 다시 받음")


def on_message(client, userdata, msg):
    if msg.topic in TOPICS_ESTOP:
        on_estop(msg.payload)
        return

    arm = arms.get(msg.topic[len(TOPIC_PREFIX):])   # class/servo/W -> 팔 W
    if arm is None:
        print(f"[MQTT] 무시 (모르는 팔): {msg.topic}")
        return
    cmd = parse_command(msg.payload)
    if cmd is None:
        print(f"[MQTT] 무시 (S1~S{SERVO_COUNT},0~180 형식 아님): {msg.payload!r}")
        return
    num, angle = cmd
    with arm.lock:
        stopped = arm.estop
        if not stopped:
            if arm.pending and arm.pending[-1][0] == num:
                arm.pending[-1] = (num, angle)    # 바로 앞이 같은 서보면 최신 값으로 바꿈 (슬라이더)
            else:
                arm.pending.append((num, angle))  # 아니면 순서대로 줄 세움 (U → 목표 자세가 지켜짐)
    if stopped:
        print(f"[MQTT] 팔 {arm.name} 무시 (비상정지 중): {msg.payload!r}")
        return
    print(f"[MQTT] 팔 {arm.name} 수신: S{num} -> {angle}")
    arm.new_angle.set()


def read_line(ser):
    return ser.readline().decode(errors="ignore").strip()


def wait_ready(ser, timeout=8.0):
    """Uno가 리셋 후 서보 4개를 세우고 READY를 보낼 때까지(약 4초) 기다린다"""
    end = time.time() + timeout
    while time.time() < end:
        if read_line(ser) == "READY":
            return True
    return False


def read_until_done(ser, name, timeout=5.0):
    """아두이노가 이동을 끝내거나(Done) 중단할(ABORT, ERR) 때까지 응답을 출력하며 기다린다"""
    end = time.time() + timeout
    while time.time() < end:
        line = read_line(ser)
        if line:
            print(f"  [UNO {name}]", line)
            if line == "Done":
                return True
            if line == "ABORT" or line.startswith("ERR"):
                return False
    print(f"  [UNO {name}] 응답 시간 초과")
    return False


def arm_loop(arm):
    """팔마다 하나씩 도는 스레드: 새 각도가 오면 그 팔의 Uno로 보내고 이동 완료(Done)까지 기다린다.
    팔마다 스레드를 따로 두는 이유: 한 팔이 Done 을 기다리는 동안 다른 팔도 동시에 움직이게."""
    ser = arm.ser
    while True:
        if not arm.new_angle.wait(timeout=0.1):
            while ser.in_waiting:             # 쉬는 동안 온 응답(ESTOP ON/OFF) 출력
                print(f"  [UNO {arm.name}]", read_line(ser))
            continue
        arm.new_angle.clear()
        while True:
            with arm.lock:
                if not arm.pending or arm.estop:   # 비상정지 중이면 보내지 않는다
                    break
                num, angle = arm.pending.popleft()   # 먼저 들어온 명령부터
                ser.write(f"S{num},{angle}\n".encode())
            print(f"[SEND {arm.name}] S{num},{angle}")
            read_until_done(ser, arm.name)


# 1) 시리얼 연결 (포트를 열면 Uno가 리셋되므로 READY를 기다린다)
for arm in arms.values():
    try:
        arm.ser = serial.Serial(arm.port, BAUD, timeout=0.5)
    except serial.SerialException as e:
        print(f"팔 {arm.name} 시리얼({arm.port}) 열기 실패:", e)
        print("  -> 포트 번호 확인, PlatformIO 시리얼 모니터가 켜져 있으면 끄기")
        for other in arms.values():           # 먼저 열어 둔 포트는 닫고 끝낸다
            if other.ser is not None:
                other.ser.close()
        raise SystemExit(1)
for arm in arms.values():                     # 두 Uno 는 동시에 리셋되므로 READY 는 차례로 확인
    ok = wait_ready(arm.ser)
    print(f"[UNO {arm.name}] READY" if ok else f"[UNO {arm.name}] READY 메시지 없음 - src/main.cpp 업로드 확인")

# 2) MQTT 연결 (paho-mqtt 2.x / 1.x 모두 지원)
try:
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
except AttributeError:
    client = mqtt.Client()
client.on_connect = on_connect
client.on_message = on_message
# 유언(Last Will): 프로그램이 죽거나 네트워크가 끊기면 브로커가 대신 offline을 발행한다
client.will_set(TOPIC_HELLO, "offline", qos=1)
try:
    client.connect(BROKER, PORT, keepalive=KEEPALIVE)
except OSError as e:
    print("MQTT 접속 실패:", e)
    print("  -> 브로커가 켜져 있는지, IP/포트, 방화벽 확인")
    for arm in arms.values():
        arm.ser.close()
    raise SystemExit(1)
client.loop_start()                   # MQTT 수신은 백그라운드 스레드에서
hello_thread = threading.Thread(target=hello_loop, args=(client,), daemon=True)
hello_thread.start()

# 3) 팔마다 보내기 스레드를 띄우고, 메인은 Ctrl+C 를 기다린다
for arm in arms.values():
    threading.Thread(target=arm_loop, args=(arm,), daemon=True, name=f"arm-{arm.name}").start()
try:
    while True:
        time.sleep(0.5)
except KeyboardInterrupt:
    pass
finally:
    # 정상 종료(disconnect)에서는 유언이 발행되지 않으므로 offline을 직접 보낸다
    stop_hello.set()
    hello_thread.join()
    if client.is_connected():
        try:
            client.publish(TOPIC_HELLO, "offline", qos=1).wait_for_publish(timeout=2)
        except (RuntimeError, ValueError) as e:
            print("[HELLO] offline 발행 실패:", e)
    client.disconnect()
    client.loop_stop()
    for arm in arms.values():
        arm.ser.close()
    print("종료")

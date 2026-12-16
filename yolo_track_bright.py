"""[PC] 5축 트래킹 암 - 밝기 구분판: YOLO로 컵을 찾고, 박스 안이 어두운(검은 컵 = 불량차) 것만 따라간다.
YOLO의 car/ambulance 구분은 쓰지 않는다. 흑백 팔 카메라에서는 두 클래스를 헷갈리기 쉽지만 밝기 차이는 뚜렷하기 때문이다.
화면의 박스마다 밝기(0 검정 ~ 255 흰색)가 찍힌다. DARK_THRESHOLD 를 흰 컵과 검은 컵 값 사이로 맞춘다.
(클래스로 구분하는 기존판은 yolo_track.py)

(팀원이 만든 4축용 yolo_track.py를 5축 팔 + firmware/tracker 펌웨어에 맞게 고친 것. 원본은 yolo_track_4axis.py)
(서보를 하나씩 차례로가 아니라 한 줄 명령으로 동시에 움직인다. 하나씩 보내던 판은 yolo_track_s5_90.py)

  객체가 화면 오른쪽/왼쪽에 있으면 -> S1(yaw)을 돌려 좌우를 맞추고
  객체가 화면 위/아래에 있으면    -> S4, S3, S2(pitch 서보 3개)를 1도씩 나눠 돌려 상하를 맞춘다
  S5(카메라가 달린 관절)는 0도 고정. 시작 자세는 START.
  한 번 움직이고 -> 화면이 안정될 때까지 기다렸다가 -> 다시 보고 움직인다(멈춰서 보기). 그래서 흔들림에 강하다.

Uno에는 firmware/tracker 가 올라가 있어야 한다(115200bps, 명령 "A,a1,a2,a3,a4,a5"). 시리얼 모니터는 꺼 둘 것.
실행:  python yolo_track.py --port COM9          <- 로봇과 함께 추적
       python yolo_track.py --no-robot           <- 로봇 없이 카메라 + 계산값만 확인
       python yolo_track.py --rotate 270          <- 영상을 시계 방향 270도 돌려서 시작
       python yolo_track.py --port COM9 --debug  <- 움직일 때마다 오차와 각도 출력 (방향 확인용)
       python yolo_track.py --port COM9 --broker 192.168.0.42   <- 추적 화면을 MQTT(traffic/tracker/frame)로도 보냄
키:    q 종료,  space 추적 멈춤/재개,  h 시작 자세(START)로,  r 영상 90도씩 회전(0→90→180→270)

필요 패키지(myenv에 있음): ultralytics opencv-python pyserial
"""
import sys
import time
from pathlib import Path

import cv2
import paho.mqtt.client as mqtt
import serial
from ultralytics import YOLO

# ===== 설정 =====
CAMERA_INDEX = 1
PORT = "COM9"                   # 트래킹 암 아두이노. 실행할 때 --port COMx 로 바꿀 수 있다
MODEL_PATH = str(Path(__file__).parent / "best_arm.pt")   # 팔 카메라 사진으로 추가 학습한 모델 (train_arm.py). 예전 것은 best.pt
CONF_THRESHOLD = 0.5            # 이보다 낮은 박스는 버린다 (클래스를 안 따지므로 컵만 잘 잡으면 된다)
TARGET_CLASS = None             # 클래스는 보지 않는다 (car든 ambulance든 컵이면 후보)
DARK_THRESHOLD = 90             # 박스 가운데 평균 밝기(0~255)가 이보다 낮으면 검은 컵(불량차)으로 본다
CENTER_FRAC = 0.5               # 박스 가운데 이 비율만 잰다 (가장자리의 책상·그림자를 빼려고)
# 튀는 것 막기 (TargetLock)
TRACK_GATE = 0.3                # 이전 대상 위치에서 화면 크기의 이 비율보다 먼 박스는 다른 물체로 본다
CONFIRM_FRAMES = 3              # 새 대상은 이만큼 연속으로 잡혀야 따라가기 시작 (한두 프레임 오탐 무시)
LOST_GRACE_FRAMES = 8           # 따라가던 대상이 이만큼 연속으로 안 보여야 놓친 것으로 본다 (그동안 팔은 멈춤)

SERVO_COUNT = 5
START = [90, 90, 90, 60, 90]    # 시작 자세 [S1, S2, S3, S4, S5]. S4는 60에서 시작(90이면 하늘을 봐서 책상을 보게 숙임, 추적 중에는 60~120에서 움직임), S5(카메라)는 90 고정
# 관절별 안전 범위 (실제 팔로 잰 값, firmware/tracker 의 SAFE_MIN/MAX 와 같게). S2는 더 숙이면 카메라 무게로 무너진다
LIMITS = [(0, 180), (70, 125), (45, 135), (45, 135), (0, 180)]
ROTATE_DEG = 270                # 영상을 시계 방향으로 돌리는 각도 0/90/180/270 (S5=90에서 270 확인). 실행 중 r 키로 바꿔 볼 수 있다
                                # (S5=0일 때는 270이 맞았다 = yolo_track_s5_0.py)
ROTATE_CODES = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
SERVO_STEP_MS = 20               # 펌웨어 서보 속도: 1도에 걸리는 ms (V 명령). 느리게 보고 싶으면 20~40

PAN_SERVO = 1                   # 좌우를 맞추는 서보 (yaw)
TILT_SERVOS = (4, 3, 2)         # 상하를 맞추는 서보. 이 순서로 1도씩 번갈아 나눠 받는다 (끝에 닿은 서보는 건너뜀)         # 상하를 맞추는 서보. 이 순서로 1도씩 번갈아 나눠 받는다
# 카메라를 같은 방향(아래)으로 숙일 때 각 서보 각도가 커지면 +1, 작아지면 -1 (S3만 역방향)
PITCH_SIGN = {2: +1, 3: -1, 4: -1}   # 4번은 새 모터로 확인: 각도가 작아지면 숙인다(90 하늘 → 60 책상)
# 실제로 돌려보고 객체 반대쪽으로 가면 부호를 바꿀 것
PAN_DIR = 1                    # +1: S1 각도가 커지면 카메라가 (화면 기준) 왼쪽으로 돈다, 아니면 -1 (5축 팔에서 -1은 도망감 → 1)
TILT_DIR = 1                    # +1: PITCH_SIGN 방향으로 돌리면 카메라가 (화면 기준) 아래를 본다, 아니면 -1 (5축 팔에서 -1은 상하 한계로 도망감 → 1)

HFOV = 60.0                     # 카메라 좌우 화각(도)
VFOV = 45.0                     # 카메라 상하 화각(도)
GAIN = 0.4                      # 오차의 몇 %만큼 한 번에 움직일지 (크면 빠르지만 흔들림)
DEADBAND = 0.08                 # 화면 중심에서 이 비율 안쪽이면 움직이지 않음 (떨림 방지)
MAX_STEP = 8                    # 한 번에 움직이는 최대 각도 (상하는 3개 서보 합계)
GIVE_UP_S = 2.0                 # 한계에 닿아 포기한 뒤 이 시간(초) 동안 대상을 다시 쫓지 않는다
SETTLE = 0.1                    # 이동이 끝난 뒤 카메라 화면이 안정될 때까지 기다리는 시간(초)

# ===== 화면 보내기 (MQTT) =====  --broker <IP> 를 주면 켜진다
STREAM_TOPIC = "traffic/tracker/frame"   # 추적 화면 JPEG 바이트 (CLAUDE.md 3절 약속)
STREAM_FPS = 5                          # 초당 보낼 장 수 (화면은 계속 돌고, 보내는 것만 줄인다)
STREAM_WIDTH = 320                      # 보낼 때 줄일 가로 크기(px). 세로는 비율대로
JPEG_QUALITY = 60                       # 0~100. 낮을수록 작고 흐리다
HELLO_NAME = "tracker"                  # traffic/hello/tracker 로 online/offline 을 알린다 (3절 약속)


class FrameStreamer:
    """추적 화면을 MQTT 로 보낸다. 브로커가 꺼져 있거나 끊겨도 추적은 멈추지 않는다(연결은 백그라운드)."""

    def __init__(self, broker: str, port: int = 1883) -> None:
        self.hello = f"traffic/hello/{HELLO_NAME}"
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=HELLO_NAME)
        self.client.will_set(self.hello, "offline", qos=1, retain=True)   # 프로그램이 죽으면 브로커가 대신 알림
        self.client.on_connect = self._on_connect
        self.client.connect_async(broker, port, keepalive=30)
        self.client.loop_start()
        self.next_time = 0.0
        print(f"[MQTT] {broker}:{port} 로 {STREAM_TOPIC} 보내기 ({STREAM_FPS}장/초, 가로 {STREAM_WIDTH}px)")

    def _on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        if reason_code == 0:
            print("[MQTT] 연결됨")
            client.publish(self.hello, "online", qos=1, retain=True)
        else:
            print(f"[MQTT] 연결 실패: {reason_code}")

    def send(self, view) -> None:
        """view: BGR 이미지(화면에 보이는 그대로). STREAM_FPS 에 맞춰 건너뛰며 보낸다"""
        now = time.time()
        if now < self.next_time or not self.client.is_connected():
            return
        self.next_time = now + 1.0 / STREAM_FPS
        h, w = view.shape[:2]
        small = cv2.resize(view, (STREAM_WIDTH, int(h * STREAM_WIDTH / w)))
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            self.client.publish(STREAM_TOPIC, jpg.tobytes(), qos=0, retain=False)

    def close(self) -> None:
        self.client.publish(self.hello, "offline", qos=1, retain=True).wait_for_publish(timeout=1)
        self.client.loop_stop()
        self.client.disconnect()


WINDOW = "YOLO Track (brightness)"


class Cobot:
    """firmware/tracker 와 통신하는 5축 팔. 팀원 코드가 쓰던 cobot.Cobot 과 같은 메서드 이름을 쓴다.

    펌웨어는 "A,a1..a5" 하나로 5개 서보를 동시에 1도씩 움직이고 끝났다는 답은 보내지 않는다.
    그래서 '가장 많이 움직이는 서보의 각도 차 × SERVO_STEP_MS' 만큼을 이동 시간으로 보고 busy 를 계산한다.
    """
    BAUD = 115200
    BOOT_WAIT_S = 2.5            # 포트를 열면 Uno가 재시작되므로 READY까지 기다리는 시간
    MARGIN_S = 0.05

    def __init__(self, port: str) -> None:
        self.ser = serial.Serial(port, self.BAUD, timeout=0.1)
        time.sleep(self.BOOT_WAIT_S)
        self.ser.reset_input_buffer()
        self.angles = list(START)            # 펌웨어 시작 자세와 같다
        self.busy_until = 0.0
        self._send_speed()

    @property
    def busy(self) -> bool:
        return time.time() < self.busy_until

    def _send_speed(self) -> None:
        self.ser.write(f"V,{SERVO_STEP_MS}\n".encode("ascii"))

    def _send_all(self, new_angles: list) -> None:
        moved = max(abs(a - b) for a, b in zip(new_angles, self.angles))
        self.angles = list(new_angles)
        self.ser.write(("A," + ",".join(str(int(a)) for a in self.angles) + "\n").encode("ascii"))
        self.busy_until = time.time() + moved * SERVO_STEP_MS / 1000 + self.MARGIN_S

    def start_joint(self, num: int, angle: int) -> None:
        """서보 하나의 목표를 바꾼다(나머지는 그대로). 범위 밖이면 범위 끝으로 자른다"""
        low, high = LIMITS[num - 1]
        new = list(self.angles)
        new[num - 1] = max(low, min(high, int(angle)))
        self._send_all(new)

    def set_joints(self, moves: list) -> None:
        """여러 서보 [(번호, 각도), ...] 를 한 줄 명령으로 동시에 움직인다.
        펌웨어가 5개를 함께 1도씩 옮기므로, 하나씩 차례로 보낼 때보다 팔이 한 덩어리로 부드럽게 움직인다"""
        new = list(self.angles)
        for num, angle in moves:
            low, high = LIMITS[num - 1]
            new[num - 1] = max(low, min(high, int(angle)))
        self._send_all(new)

    def move_to(self, *angles) -> None:
        """모든 서보를 한 번에 옮기고 끝날 때까지 기다린다"""
        new = [max(lo, min(hi, int(a))) for a, (lo, hi) in zip(angles, LIMITS)]
        self._send_all(new)
        while self.busy:
            self.poll()
            time.sleep(0.01)

    def poll(self) -> None:
        """아두이노가 보낸 줄을 읽는다. READY면 보드가 재시작된 것이라 속도와 각도를 다시 보낸다"""
        while self.ser.in_waiting:
            line = self.ser.readline().decode("utf-8", errors="replace").strip()
            if line == "READY":
                print("[팔] 보드 재시작 감지 → 속도와 각도를 다시 보냄 (자주 나오면 서보 전원 확인)")
                self._send_speed()
                restart_from = list(START)
                target = list(self.angles)
                self.angles = restart_from
                self._send_all(target)
            elif line.startswith("ERR"):
                print("[팔]", line)

    def close(self) -> None:
        self.ser.close()


class TargetLock:
    """한 대상에 붙어 있게 해서 다른 물체로 튀지 않게 한다.

    - 새 대상은 같은 자리 근처에서 CONFIRM_FRAMES 번 연속 잡혀야 '확정'된다.
    - 확정 뒤에는 이전 위치에서 TRACK_GATE 안쪽 박스만 같은 대상으로 본다.
    - 대상이 잠깐 안 보여도 LOST_GRACE_FRAMES 동안은 다른 물체로 갈아타지 않고 기다린다.
    좌표 단위는 픽셀(돌린 화면 기준)이다.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.center = None       # (cx, cy) 픽셀. None이면 아무것도 붙잡지 않음
        self.hits = 0            # 연속으로 잡힌 프레임 수
        self.misses = 0          # 연속으로 안 보인 프레임 수

    @property
    def confirmed(self) -> bool:
        return self.hits >= CONFIRM_FRAMES

    def update(self, candidate):
        """이번 프레임 후보(pick_target 결과)를 받아, 팔이 따라갈 대상을 돌려준다(확정 전·놓침이면 None)"""
        if candidate is None:
            if self.center is not None:
                self.misses += 1
                if not self.confirmed or self.misses > LOST_GRACE_FRAMES:
                    self.reset()
            return None
        x1, y1, x2, y2 = candidate[0]
        self.center = ((x1 + x2) / 2, (y1 + y2) / 2)
        self.misses = 0
        self.hits += 1
        return candidate if self.confirmed else None

    def state_text(self) -> str:
        if self.center is None:
            return "LOST"
        if not self.confirmed:
            return f"CONFIRM {self.hits}/{CONFIRM_FRAMES}"
        return f"HOLD {self.misses}/{LOST_GRACE_FRAMES}"


def box_brightness(frame, box) -> float:
    """박스 가운데(CENTER_FRAC) 영역의 평균 밝기 0~255. frame 은 BGR(흑백 카메라도 3채널로 들어옴), box 는 픽셀 xyxy"""
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * (1 - CENTER_FRAC) / 2, (y2 - y1) * (1 - CENTER_FRAC) / 2
    h, w = frame.shape[:2]
    left, right = max(0, int(x1 + mx)), min(w, int(x2 - mx))
    top, bottom = max(0, int(y1 + my)), min(h, int(y2 - my))
    if right <= left or bottom <= top:
        return 255.0                     # 너무 작은 박스는 밝은 것으로 보고 따라가지 않는다
    patch = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    return float(patch.mean())


def pick_target(result, names, prev_center, w, h, frame):
    """후보 박스 하나를 고른다. 어두운(DARK_THRESHOLD 미만) 박스만 후보다.
    붙잡은 대상이 있으면 그 근처(TRACK_GATE 안)에서 가장 가까운 것, 없으면 신뢰도 최고. 고를 게 없으면 None"""
    candidates = []
    for box, cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                              result.boxes.conf.tolist()):
        level = box_brightness(frame, box)
        if level < DARK_THRESHOLD:
            candidates.append((box, f"dark{level:.0f}", conf))
    if not candidates:
        return None
    if prev_center is None:
        return max(candidates, key=lambda c: c[2])
    px, py = prev_center

    def distance(c):             # 화면 크기로 나눈 거리 (가로·세로 해상도가 달라도 같은 기준)
        cx, cy = (c[0][0] + c[0][2]) / 2, (c[0][1] + c[0][3]) / 2
        return (((cx - px) / w) ** 2 + ((cy - py) / h) ** 2) ** 0.5

    nearest = min(candidates, key=distance)
    return nearest if distance(nearest) <= TRACK_GATE else None


def step_angle(error, fov):
    """화면 오차(-1~1) -> 움직일 각도(정수). 데드밴드 안이면 0"""
    if abs(error) < DEADBAND:
        return 0
    deg = GAIN * error * fov / 2
    deg = max(-MAX_STEP, min(MAX_STEP, deg))
    return round(deg) or (1 if deg > 0 else -1)


def in_limit(num, angle):
    low, high = LIMITS[num - 1]
    return low <= angle <= high


tilt_turn = 0                   # 다음에 1도를 받을 TILT_SERVOS 위치 (호출마다 이어서 돌아가며 나눔)


def distribute_tilt(delta, angles):
    """카메라를 delta도(+면 아래) 숙이도록 S2, S3, S4 에 1도씩 번갈아 나눠 준 새 각도 리스트.
    한계(LIMITS)에 닿은 서보는 건너뛰고, 모두 한계면 거기서 멈춘다"""
    global tilt_turn
    new = list(angles)
    sign = 1 if delta > 0 else -1
    for _ in range(abs(delta)):
        for _ in range(len(TILT_SERVOS)):
            num = TILT_SERVOS[tilt_turn % len(TILT_SERVOS)]
            tilt_turn += 1
            angle = new[num - 1] + sign * PITCH_SIGN[num]
            if in_limit(num, angle):
                new[num - 1] = angle
                break
        else:
            break
    return new


def plan_moves(angles, ex, ey, rotate=False):
    """화면 오차 -> (보낼 명령 목록 [(서보번호, 각도), ...], 한계에 막힌 축 이름 또는 None)

    더 가야 하는데 서보가 안전 범위 끝이라 못 가면 그 축 이름("pan"/"tilt")을 돌려준다.
    부르는 쪽은 이때 대상을 포기하고 시작 자세로 돌아간다(끝에 붙어 버티며 떠는 것을 막기 위해)."""
    hfov, vfov = (VFOV, HFOV) if rotate in (90, 270) else (HFOV, VFOV)   # 90도 돌리면 가로/세로 화각이 바뀐다
    new = list(angles)
    blocked = None
    pan_step = step_angle(ex, hfov)
    pan = angles[PAN_SERVO - 1] - PAN_DIR * pan_step               # 오른쪽에 있으면 오른쪽으로
    if in_limit(PAN_SERVO, pan):
        new[PAN_SERVO - 1] = pan
    elif pan_step != 0:
        blocked = "pan"
    tilt_delta = TILT_DIR * step_angle(ey, vfov)
    new = distribute_tilt(tilt_delta, new)                         # 아래에 있으면 아래로
    tilt_moved = any(new[n - 1] != angles[n - 1] for n in TILT_SERVOS)
    if tilt_delta != 0 and not tilt_moved:                         # 상하 서보 3개가 모두 끝
        blocked = blocked or "tilt"
    order = [PAN_SERVO, *TILT_SERVOS] if abs(ex) >= abs(ey) else [*TILT_SERVOS, PAN_SERVO]
    moves = [(num, new[num - 1]) for num in order if new[num - 1] != angles[num - 1]]
    return moves, blocked


def draw(frame, result, names, target, status, color):
    view = frame.copy()
    h, w = view.shape[:2]
    for box, cls in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist()):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(view, (x1, y1), (x2, y2), (150, 150, 150), 1)
        cv2.putText(view, f"{box_brightness(frame, box):.0f}", (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (150, 150, 150), 1, cv2.LINE_AA)
    if target is not None:
        x1, y1, x2, y2 = map(int, target[0])
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(view, ((x1 + x2) // 2, (y1 + y2) // 2), 4, (0, 255, 0), -1)
    # 화면 중심 십자 + 데드밴드 영역
    cv2.drawMarker(view, (w // 2, h // 2), (0, 255, 255), cv2.MARKER_CROSS, 20, 1)
    dx, dy = int(DEADBAND * w / 2), int(DEADBAND * h / 2)
    cv2.rectangle(view, (w // 2 - dx, h // 2 - dy), (w // 2 + dx, h // 2 + dy), (0, 255, 255), 1)
    # 상태 표시줄 (putText 는 한글을 못 그려서 영어로 표시)
    cv2.rectangle(view, (0, 0), (w, 36), (0, 0, 0), -1)
    cv2.putText(view, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return view


def go_start(robot):
    """시작 자세로 이동 (끝날 때까지 기다림, 그동안 화면은 멈춤)"""
    if robot is None:
        return list(START)
    while robot.busy:                       # 보내 둔 명령이 끝난 뒤에
        robot.poll()
    print("[START] 시작 자세로 이동", START)
    robot.move_to(*START)
    return list(robot.angles)


def main():
    use_robot = "--no-robot" not in sys.argv
    port = PORT
    if "--port" in sys.argv:
        port = sys.argv[sys.argv.index("--port") + 1]
    rotate = ROTATE_DEG
    if "--rotate" in sys.argv:
        rotate = int(sys.argv[sys.argv.index("--rotate") + 1])
    if "--no-rotate" in sys.argv:
        rotate = 0
    if rotate not in ROTATE_CODES:
        raise SystemExit("--rotate 는 0, 90, 180, 270 중 하나")
    debug = "--debug" in sys.argv          # 움직일 때마다 화면 오차와 보낼 각도를 출력 (방향 확인용)
    model = YOLO(MODEL_PATH)
    print("모델 클래스:", model.names)
    if TARGET_CLASS is not None and TARGET_CLASS not in model.names.values():
        raise SystemExit(f"TARGET_CLASS '{TARGET_CLASS}' 가 모델 클래스에 없습니다")
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("카메라를 열 수 없습니다. CAMERA_INDEX 확인")

    robot = Cobot(port) if use_robot else None
    streamer = None
    if "--broker" in sys.argv:
        streamer = FrameStreamer(sys.argv[sys.argv.index("--broker") + 1])
    angles = go_start(robot)        # --no-robot 에서는 계산값만 갱신
    queue = []                      # 아직 안 보낸 (서보번호, 각도). 펌웨어가 하나씩만 움직이므로 차례로 보냄
    paused = False
    lock = TargetLock()
    ready_at = 0.0                  # 이 시각 이후에 다음 명령 묶음을 계산한다 (SETTLE)
    was_busy = False
    give_up_until = 0.0             # 이 시각까지는 한계 포기 후 쉬는 중 (대상을 무시)
    print("추적 시작 (q 종료, space 멈춤/재개, h 시작 자세)")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("카메라 프레임을 읽지 못했습니다.")
                break
            if rotate:                                   # 탐지 전에 돌려야 화면 오차도 돌린 화면 기준이 된다
                frame = cv2.rotate(frame, ROTATE_CODES[rotate])
            h, w = frame.shape[:2]

            if robot:
                robot.poll()
                if was_busy and not robot.busy:
                    if queue:                            # 묶음의 다음 서보를 바로 보냄
                        robot.start_joint(*queue.pop(0))
                    else:                                # 묶음이 다 끝남 -> 화면 안정 대기
                        ready_at = time.time() + SETTLE
                was_busy = robot.busy
                angles = list(robot.angles)

            result = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
            if time.time() < give_up_until:              # 포기 직후에는 같은 대상을 다시 쫓지 않는다
                lock.reset()
                target = None
            else:
                target = lock.update(pick_target(result, model.names, lock.center, w, h, frame))

            if target is None:
                state = "GIVE UP" if time.time() < give_up_until else lock.state_text()
                status, color = f"{state} | S={angles}", (0, 0, 255)
                if rotate:
                    status += f" | ROT{rotate}"
            else:
                (x1, y1, x2, y2), name, conf = target
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                ex = (cx - w / 2) / (w / 2)             # +: 객체가 오른쪽
                ey = (cy - h / 2) / (h / 2)             # +: 객체가 아래쪽

                if not paused and robot is not None:       # --no-robot 은 화면 확인만 (가짜 각도로 한계 메시지가 뜨지 않게)
                    if (not robot.busy and not queue and time.time() >= ready_at):
                        # 이동 중 화면은 흔들리므로, 이전 묶음이 끝나고 안정된 뒤에만 새로 계산
                        moves, blocked = plan_moves(angles, ex, ey, rotate)
                        if debug and (moves or blocked):
                            print(f"[debug] ex={ex:+.2f}(+오른쪽) ey={ey:+.2f}(+아래) 지금={angles} → {moves} 막힘={blocked}")
                        if blocked:
                            names = {"pan": f"S{PAN_SERVO}", "tilt": "/".join(f"S{n}" for n in TILT_SERVOS)}
                            print(f"[한계] {names[blocked]} 이(가) 안전 범위 끝 → 대상을 놓고 시작 자세로, "
                                  f"{GIVE_UP_S:.0f}초 쉼. 계속 반복되면 {'PAN_DIR' if blocked == 'pan' else 'TILT_DIR'} 부호를 바꿔 보세요")
                            queue = []
                            angles = go_start(robot)
                            lock.reset()
                            give_up_until = time.time() + GIVE_UP_S
                        elif robot is None:
                            for num, angle in moves:
                                angles[num - 1] = angle
                        elif moves:
                            robot.set_joints(moves)              # 좌우·상하 서보를 한 번에 함께 움직임
                            was_busy = True

                mode = "PAUSED" if paused else "TRACK"
                status = f"{mode} {name} {conf:.2f} | err x{ex:+.2f} y{ey:+.2f} | S={angles}"
                if rotate:
                    status += f" | ROT{rotate}"
                color = (0, 200, 255) if paused else (0, 255, 0)

            view = draw(frame, result, model.names, target, status, color)
            cv2.imshow(WINDOW, view)
            if streamer:
                streamer.send(view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                paused = not paused
            if key == ord("r"):
                rotate = (rotate + 90) % 360             # 0 → 90 → 180 → 270 → 0
                lock.reset()                             # 좌표가 바뀌므로 대상을 새로 고름
                print(f"[ROTATE] 시계 방향 {rotate}도")
            if key == ord("h"):
                queue = []
                angles = go_start(robot)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if robot:
            robot.close()
        if streamer:
            streamer.close()
        print("종료")


if __name__ == "__main__":
    main()

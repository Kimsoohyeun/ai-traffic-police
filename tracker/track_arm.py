"""트래킹 암: 팔 끝 카메라(2번 카메라) 영상에서 YOLO로 불량 객체를 찾아, 화면 가운데에 오도록 팔을 돌린다.

흐름: 카메라 프레임 → YOLO(지정한 클래스만) → 추적 대상 1개 고르기 → 화면 중심과의 차이(오차)
      → 비례 제어로 좌우(pan)·상하(tilt) 서보 각도 조절 → 시리얼 "A,a1,a2,a3,a4,a5" (firmware/tracker)
대상을 놓치면 LOST_HOLD_S 동안 그 자리에서 기다리고, RETURN_HOME_S가 지나면 처음 자세(--home)로 돌아간다.
대상을 따라가다 좌우·상하 서보가 허용 범위(--pan-range, --tilt-range) 끝에 닿으면 무리하게 버티지 않고 대상을 놓는다:
바로 처음 자세로 돌아가고 GIVE_UP_S 동안은 탐지 결과를 무시한다.

실행 예 (myenv: ultralytics, opencv, pyserial)
  팔 없이 화면만 시험:  python track_arm.py --model yolo11n.pt --classes person --no-arm
  실제 추적:            python track_arm.py --model best.pt --classes A_ng,B_ng,C_ng --port COM11 --camera 1
  팔이 반대로 따라가면 --invert-pan 또는 --invert-tilt 를 붙인다. 화면이 옆으로 누워 있으면 먼저 --rotate 90(또는 270)으로 바로 세운다.
화면 창에서 q 를 누르면 끝난다(끝날 때 처음 자세로 돌아간다).
"""
import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import serial
from ultralytics import YOLO

SERVO_COUNT = 5
SERIAL_BAUD = 115200
BOOT_WAIT_S = 2.5              # 포트를 열면 Uno가 재시작되므로 READY까지 기다리는 시간
SEND_PERIOD_S = 0.05           # 각도 명령은 초당 최대 20번
KEEPALIVE_S = 0.5              # 각도가 그대로여도 이 간격으로 다시 보낸다(보드가 재시작돼 90도로 돌아가도 곧 되돌리게)
LOST_HOLD_S = 1.0              # 대상을 놓쳐도 이 시간 동안은 그 자리에서 기다린다
SMOOTH_ALPHA_DEFAULT = 0.4      # 박스 중심을 이만큼만 새 값으로 섞는다(작을수록 부드럽고 느림)
RETURN_HOME_S = 3.0            # 이 시간 넘게 못 찾으면 처음 자세로
TRACK_GATE = 0.25              # 이전 대상 위치에서 화면 폭의 이 비율 안에 있는 박스를 같은 대상으로 본다
ANGLE_MIN, ANGLE_MAX = 0, 180
# 관절별 안전 범위(실제 팔로 잰 값, firmware/tracker의 SAFE_MIN/MAX와 같게). 어떤 옵션을 줘도 이 밖으로는 안 간다
JOINT_LIMITS = [(0, 180), (70, 110), (60, 120), (60, 120), (0, 180)]
# 카메라가 손목 회전(5번 관절)에 달려 있으면 영상이 돌아간다. 판정 전에 영상을 바로 세워야 좌우·상하가 맞는다
ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
GIVE_UP_S = 2.0                # 범위를 벗어나 포기한 뒤 이 시간 동안은 다시 쫓지 않는다


@dataclass
class Detection:
    cx: float        # 박스 중심, 0~1 (화면 폭 기준)
    cy: float        # 박스 중심, 0~1 (화면 높이 기준)
    conf: float
    name: str
    xyxy: tuple[int, int, int, int]   # 픽셀 좌표 (그리기용)
    size: float = 0.0                 # 박스 크기 = sqrt(박스 넓이 / 화면 넓이), 0~1. 클수록 가깝다


def choose_target(dets: list[Detection], prev: tuple[float, float] | None) -> Detection | None:
    """추적할 박스 하나를 고른다. 직전 대상 근처의 박스가 있으면 그것(대상이 바뀌어 팔이 튀지 않게), 없으면 신뢰도가 가장 높은 것."""
    if not dets:
        return None
    if prev is not None:
        near = [d for d in dets if np.hypot(d.cx - prev[0], d.cy - prev[1]) < TRACK_GATE]
        if near:
            return min(near, key=lambda d: np.hypot(d.cx - prev[0], d.cy - prev[1]))
    return max(dets, key=lambda d: d.conf)


Chain = list[tuple[int, float]]   # [(서보 인덱스 0~4, 방향 +1/-1), ...] 앞쪽 관절부터 쓴다


def parse_chain(text: str) -> Chain:
    """'4,3,-2' → [(3, 1.0), (2, 1.0), (1, -1.0)]. 앞에 -를 붙이면 그 관절만 방향을 뒤집는다."""
    chain = []
    for part in text.split(","):
        number = int(part)
        if not 1 <= abs(number) <= SERVO_COUNT:
            raise SystemExit(f"서보 번호는 1~{SERVO_COUNT} (방향을 뒤집으려면 -4처럼): {text}")
        chain.append((abs(number) - 1, -1.0 if number < 0 else 1.0))
    return chain


class PanTiltController:
    """화면 오차를 각도 변화로 바꾸는 비례(P) 제어. 한 축을 관절 여러 개(사슬)가 나눠 맡는다.

    오차 ex, ey는 -1~1 (대상이 화면 오른쪽 끝이면 ex=+1, 아래 끝이면 ey=+1).
    한 번에 바꾸는 각도 = gain × 오차. 사슬의 첫 관절부터 움직이고, 범위 끝에 닿으면 남은 만큼 다음 관절이 이어받는다.
    (어깨·팔꿈치·손목이 같은 방향으로 꺾이는 관절이면, 어느 관절로 꺾든 카메라가 숙여지는 양은 같다)
    떨림 방지: 오차가 deadband를 넘어야 움직이기 시작하고, deadband의 절반 안으로 들어와야 멈춘다(히스테리시스).
    """

    def __init__(self, home: list[int], pan_chain: Chain, tilt_chain: Chain, gain: float, deadband: float,
                 invert_pan: bool, invert_tilt: bool,
                 pan_range: tuple[int, int] = (ANGLE_MIN, ANGLE_MAX),
                 tilt_range: tuple[int, int] = (ANGLE_MIN, ANGLE_MAX),
                 dist_chain: Chain | None = None, invert_dist: bool = False,
                 dist_range: tuple[int, int] = (ANGLE_MIN, ANGLE_MAX), dist_gain: float = 3.0) -> None:
        self.home = [float(a) for a in home]
        self.angles = list(self.home)
        self.gain = gain
        self.deadband = deadband
        self.axes = {
            "pan": (pan_chain, -1.0 if invert_pan else 1.0, pan_range),
            "tilt": (tilt_chain, -1.0 if invert_tilt else 1.0, tilt_range),
        }
        self.dist = (dist_chain or [], -1.0 if invert_dist else 1.0, dist_range)
        self.dist_gain = dist_gain
        self.moving = {"pan": False, "tilt": False, "dist": False}
        self.out_of_range = False   # 마지막 update에서 사슬 전체가 범위 끝이라 더 못 갔는지
        self.out_axis = ""          # 그때 끝에 닿은 축 이름 (pan / tilt)

    def update(self, ex: float, ey: float, es: float = 0.0) -> list[int]:
        """es: 거리 오차 -1~1. +면 대상이 너무 크게(가깝게) 보이니 물러나고, -면 다가간다."""
        self.out_of_range = False
        self.out_axis = ""
        for axis, error in (("pan", ex), ("tilt", ey)):
            threshold = self.deadband / 2 if self.moving[axis] else self.deadband
            self.moving[axis] = abs(error) > threshold
            if self.moving[axis]:
                chain, sign, rng = self.axes[axis]
                self._move_chain(chain, sign * self.gain * error, rng)
                if self.out_of_range and not self.out_axis:
                    self.out_axis = axis
        dist_chain, dist_sign, dist_range = self.dist
        if dist_chain:
            threshold = self.deadband if self.moving["dist"] else self.deadband * 2   # 크기는 더 흔들려서 기준을 넓게
            self.moving["dist"] = abs(es) > threshold
            if self.moving["dist"]:
                # 거리 관절은 범위 끝에 닿아도 대상을 놓지 않는다(그 자리에서 멈출 뿐)
                self._move_chain(dist_chain, dist_sign * self.dist_gain * es, dist_range, give_up=False)
        return self.rounded()

    def go_home(self) -> list[int]:
        self.angles = list(self.home)
        self.moving = {"pan": False, "tilt": False, "dist": False}
        return self.rounded()

    def rounded(self) -> list[int]:
        return [int(round(a)) for a in self.angles]

    def _move_chain(self, chain: Chain, delta: float, rng: tuple[int, int], give_up: bool = True) -> None:
        remaining = delta
        for index, joint_sign in chain:
            low = max(rng[0], JOINT_LIMITS[index][0])     # 옵션 범위와 관절 안전 범위가 겹치는 곳만 쓴다
            high = min(rng[1], JOINT_LIMITS[index][1])
            current = self.angles[index]
            new = float(np.clip(current + joint_sign * remaining, low, high))
            self.angles[index] = new
            remaining -= (new - current) * joint_sign     # 이 관절이 맡은 만큼 빼고 나머지는 다음 관절로
            if abs(remaining) < 1e-6:
                return
        if give_up:
            self.out_of_range = True                       # 사슬 전체가 끝에 닿았다


class ArmLink:
    """트래킹 암 아두이노. port가 None이면 보내지 않고 화면에만 표시한다(--no-arm)."""

    def __init__(self, port: str | None, servo_ms: int | None = None) -> None:
        self.ser = None
        self.servo_ms = servo_ms
        self.last_sent: list[int] | None = None
        self.last_time = 0.0
        if port is not None:
            self.ser = serial.Serial(port, SERIAL_BAUD, timeout=0.1)
            time.sleep(BOOT_WAIT_S)
            self.ser.reset_input_buffer()
            self._send_speed()

    def _send_speed(self) -> None:
        """서보 속도 명령 V,<ms>. 보드가 재시작하면 기본 속도로 돌아가므로 그때도 다시 보낸다."""
        if self.ser is not None and self.servo_ms is not None:
            self.ser.write(f"V,{self.servo_ms}\n".encode("ascii"))

    def send(self, angles: list[int], force: bool = False) -> None:
        if self.ser is not None and self._board_restarted():
            force = True                     # 보드가 재시작해 모든 관절이 시작 자세로 갔으니 바로 되돌린다
            self._send_speed()
        now = time.monotonic()
        elapsed = now - self.last_time
        if not force:
            if elapsed < SEND_PERIOD_S:
                return
            if angles == self.last_sent and elapsed < KEEPALIVE_S:
                return
        self.last_sent = list(angles)
        self.last_time = now
        if self.ser is not None:
            self.ser.write(("A," + ",".join(str(a) for a in angles) + "\n").encode("ascii"))

    def _board_restarted(self) -> bool:
        """아두이노가 보낸 줄을 읽는다. READY가 오면 보드가 재시작된 것(주로 서보 전류로 전압이 떨어졌을 때)."""
        restarted = False
        while self.ser.in_waiting:
            line = self.ser.readline().decode("utf-8", errors="replace").strip()
            if line == "READY":
                print("[팔] 보드가 재시작됐습니다 → 각도를 다시 보냅니다. 자주 나오면 서보 외부 전원을 확인하세요")
                restarted = True
            elif line.startswith("ERR"):
                print(f"[팔] {line}")
        return restarted

    def close(self) -> None:
        if self.ser is not None:
            self.ser.close()


def detect(model: YOLO, frame: np.ndarray, class_ids: list[int] | None, conf: float) -> list[Detection]:
    """frame: BGR uint8 (H, W, 3). 지정한 클래스만 박스로 돌려준다."""
    h, w = frame.shape[:2]
    result = model.predict(frame, classes=class_ids, conf=conf, verbose=False)[0]
    dets = []
    for box in result.boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        size = float(np.sqrt(max(x2 - x1, 0) * max(y2 - y1, 0) / (w * h)))
        dets.append(Detection(cx=(x1 + x2) / 2 / w, cy=(y1 + y2) / 2 / h, conf=float(box.conf[0]), size=size,
                              name=result.names[int(box.cls[0])], xyxy=(x1, y1, x2, y2)))
    return dets


def resolve_classes(model: YOLO, text: str | None) -> list[int] | None:
    """'A_ng,B_ng' → 클래스 번호 목록. 비우면 모든 클래스."""
    if not text:
        return None
    by_name = {name: i for i, name in model.names.items()}
    ids = []
    for name in (t.strip() for t in text.split(",")):
        if name not in by_name:
            raise SystemExit(f"모델에 '{name}' 클래스가 없습니다. 있는 클래스: {list(by_name)}")
        ids.append(by_name[name])
    return ids


def draw(frame: np.ndarray, dets: list[Detection], target: Detection | None, angles: list[int], status: str) -> None:
    h, w = frame.shape[:2]
    cv2.drawMarker(frame, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)
    for d in dets:
        color = (0, 0, 255) if d is target else (0, 200, 255)
        x1, y1, x2, y2 = d.xyxy
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{d.name} {d.conf:.2f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    if target is not None:
        cv2.line(frame, (w // 2, h // 2), (int(target.cx * w), int(target.cy * h)), (0, 0, 255), 1)
    cv2.putText(frame, f"{status}  angles={angles}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


def parse_range(text: str, name: str) -> tuple[int, int]:
    low, high = (int(v) for v in text.split(","))
    if not ANGLE_MIN <= low < high <= ANGLE_MAX:
        raise SystemExit(f"{name}는 '작은값,큰값' (0~180): {text}")
    return low, high


def parse_home(text: str) -> list[int]:
    values = [int(v) for v in text.split(",")]
    if len(values) != SERVO_COUNT:
        raise SystemExit(f"--home은 숫자 {SERVO_COUNT}개여야 합니다: {text}")
    for i, (v, (low, high)) in enumerate(zip(values, JOINT_LIMITS)):
        if not low <= v <= high:
            raise SystemExit(f"--home의 {i + 1}번 각도 {v}가 안전 범위 {low}~{high} 밖입니다")
    return values


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True, help="YOLO 가중치 (.pt)")
    p.add_argument("--classes", default=None, help="추적할 클래스 이름, 쉼표로 구분. 비우면 모든 클래스")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--camera", type=int, default=1, help="팔 끝 카메라 번호 (이 PC에서는 1번)")
    p.add_argument("--port", default="COM4", help="트래킹 암 아두이노 COM 포트 (기본 COM4)")
    p.add_argument("--no-arm", action="store_true", help="팔 없이 카메라+YOLO만 시험")
    p.add_argument("--home", default="90,90,90,90,0", help="처음(대기) 자세, 서보 5개 각도. 4번은 안전 범위 60~120의 가운데, 5번(카메라)은 0 고정")
    p.add_argument("--pan-range", default="10,170", help="좌우 서보가 갈 수 있는 범위. 끝에 닿으면 대상을 놓는다")
    p.add_argument("--tilt-range", default="60,120", help="상하 서보가 갈 수 있는 범위. 끝에 닿으면 대상을 놓는다")
    p.add_argument("--pan-servos", default="1", help="좌우를 맡는 서보 번호들, 먼저 쓸 것부터. 기본 1(밑판)")
    p.add_argument("--tilt-servos", default="3,4", help="위아래를 맡는 서보 번호들, 먼저 쓸 것부터. -4처럼 쓰면 그 관절만 방향 반대. 기본 3,4(팔꿈치 먼저, 범위 끝이면 손목)")
    p.add_argument("--distance", action="store_true",
                   help="거리 유지 켜기(기본 꺼짐). 켜기 전에 --distance-range를 책상에 닿지 않는 범위로 좁힐 것")
    p.add_argument("--distance-servos", default="2", help="거리 유지를 맡는 서보 번호들. 기본 2(어깨)")
    p.add_argument("--target-size", type=float, default=0.25, help="유지할 박스 크기(화면 대비 0~1). 클수록 가까이 붙는다")
    p.add_argument("--distance-gain", type=float, default=3.0, help="크기 오차 1일 때 거리 관절을 바꾸는 각도")
    p.add_argument("--distance-range", default="70,110", help="거리 관절(어깨)이 갈 수 있는 범위. 안전 범위 70~110")
    p.add_argument("--invert-distance", action="store_true", help="가까워질 때 오히려 다가가면 붙인다")
    p.add_argument("--smooth", type=float, default=SMOOTH_ALPHA_DEFAULT, help="박스 중심 부드럽게 하기 0~1 (1=안 함)")
    p.add_argument("--gain", type=float, default=6.0, help="오차 1(화면 끝)일 때 한 번에 바꾸는 각도")
    p.add_argument("--deadband", type=float, default=0.08, help="이보다 작은 오차는 무시 (0~1)")
    p.add_argument("--invert-pan", action="store_true")
    p.add_argument("--invert-tilt", action="store_true")
    p.add_argument("--servo-ms", type=int, default=None,
                   help="서보 속도: 1도 움직이는 간격(ms). 40이면 초당 25도. 분석할 때 느리게. 기본은 펌웨어 기본(5ms)")
    p.add_argument("--debug", action="store_true", help="프레임마다 오차와 보내는 각도를 터미널에 출력")
    p.add_argument("--only", choices=("pan", "tilt", "distance"), default=None,
                   help="방향 맞추기용: 이 축만 움직이고 다른 축은 대기 자세로 고정")
    p.add_argument("--rotate", type=int, choices=sorted(ROTATIONS), default=270,
                   help="영상을 시계 방향으로 이만큼 돌려서 판정. 기본 270(5번을 0으로 두면 카메라가 누움)")
    args = p.parse_args()

    if not args.no_arm and args.port is None:
        raise SystemExit("--port COMx 를 주거나, 팔 없이 시험하려면 --no-arm 을 붙이세요")
    if not 0 < args.smooth <= 1:
        raise SystemExit("--smooth 는 0보다 크고 1 이하")
    if not 0 < args.target_size < 1:
        raise SystemExit("--target-size 는 0과 1 사이")

    model = YOLO(str(args.model))
    class_ids = resolve_classes(model, args.classes)
    controller = PanTiltController(parse_home(args.home), parse_chain(args.pan_servos), parse_chain(args.tilt_servos),
                                   args.gain, args.deadband, args.invert_pan, args.invert_tilt,
                                   parse_range(args.pan_range, "--pan-range"), parse_range(args.tilt_range, "--tilt-range"),
                                   parse_chain(args.distance_servos) if args.distance else None, args.invert_distance,
                                   parse_range(args.distance_range, "--distance-range"), args.distance_gain)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit(f"카메라 {args.camera}번을 열 수 없습니다")
    if args.servo_ms is not None and not 2 <= args.servo_ms <= 200:
        raise SystemExit("--servo-ms 는 2~200")
    arm = ArmLink(None if args.no_arm else args.port, args.servo_ms)
    arm.send(controller.go_home(), force=True)

    prev_center: tuple[float, float] | None = None
    smooth_center: tuple[float, float] | None = None   # YOLO 박스가 프레임마다 흔들리는 것을 줄인 중심
    smooth_size = 0.0                                   # 같은 방법으로 부드럽게 한 박스 크기
    last_seen = time.monotonic()
    give_up_until = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("카메라 프레임을 못 읽었습니다")
                break
            if ROTATIONS[args.rotate] is not None:
                frame = cv2.rotate(frame, ROTATIONS[args.rotate])   # 화면에서 사람이 똑바로 서 보이게
            dets = detect(model, frame, class_ids, args.conf)
            now = time.monotonic()
            if now < give_up_until:
                dets = []                        # 포기한 직후에는 다시 쫓지 않는다
            target = choose_target(dets, prev_center)
            if target is None:
                smooth_center = None
            elif smooth_center is None:
                smooth_center = (target.cx, target.cy)
                smooth_size = target.size
            else:
                a = args.smooth
                smooth_center = (a * target.cx + (1 - a) * smooth_center[0], a * target.cy + (1 - a) * smooth_center[1])
                smooth_size = a * target.size + (1 - a) * smooth_size
            if target is not None:
                ex = (smooth_center[0] - 0.5) * 2
                ey = (smooth_center[1] - 0.5) * 2
                # 거리 오차: 지금 크기가 목표보다 얼마나 큰지(비율). +면 너무 가깝다
                es = float(np.clip((smooth_size - args.target_size) / args.target_size, -1.0, 1.0))
                if args.only is not None:        # 방향 맞추기: 고른 축만 움직인다
                    ex = ex if args.only == "pan" else 0.0
                    ey = ey if args.only == "tilt" else 0.0
                    es = es if args.only == "distance" else 0.0
                angles = controller.update(ex=ex, ey=ey, es=es)
                if args.debug:
                    # ex +: 대상이 화면 오른쪽 / ey +: 대상이 화면 아래 / es +: 너무 크게(가깝게) 보임
                    print(f"[debug] 중심=({smooth_center[0]:.2f},{smooth_center[1]:.2f}) ex={ex:+.2f} ey={ey:+.2f} "
                          f"es={es:+.2f} → 각도 {angles}")
                if controller.out_of_range:
                    joints = "1번(좌우)" if controller.out_axis == "pan" else "위아래 관절"
                    print(f"[범위 밖] {joints}이 범위 끝({angles}) → {target.name}을 놓고 대기 자세로. "
                          f"계속 반복되면 --invert-{controller.out_axis} 를 넣거나 빼 보세요")
                    give_up_until = now + GIVE_UP_S
                    last_seen = now - RETURN_HOME_S
                    prev_center = None
                    smooth_center = None
                    target = None
                    angles = controller.go_home()
                    status = f"OUT OF RANGE ({controller.out_axis}) -> home"
                else:
                    last_seen = now
                    prev_center = (target.cx, target.cy)
                    status = f"TRACK {target.name} size={smooth_size:.2f}/{args.target_size:.2f}"
            elif now - last_seen < LOST_HOLD_S:
                angles = controller.rounded()
                status = "LOST (hold)"
            else:
                prev_center = None
                angles = controller.go_home() if now - last_seen >= RETURN_HOME_S else controller.rounded()
                status = "SEARCH (home)" if now - last_seen >= RETURN_HOME_S else "LOST (hold)"
            arm.send(angles)
            draw(frame, dets, target, angles, status)
            cv2.imshow("tracking arm (q: quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        arm.send(controller.go_home(), force=True)
        arm.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

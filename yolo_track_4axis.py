"""[PC] 팔 끝(S4)에 단 카메라로 YOLO 객체를 찾아, 객체가 화면 중앙에 오도록 팔을 움직인다.

  객체가 화면 오른쪽/왼쪽에 있으면 -> S1(yaw)을 돌려 좌우를 맞추고
  객체가 화면 위/아래에 있으면    -> S2, S3, S4(pitch 서보 3개)를 1도씩 나눠 돌려 상하를 맞춘다
  시작 자세는 START (S4 = 0도).

Uno에는 src/main.cpp 가 올라가 있어야 한다. 시리얼 모니터, mqtt_servo.py 는 꺼 둘 것.
실행:  python yolo_track.py             <- 로봇과 함께 추적
       python yolo_track.py --no-robot  <- 로봇 없이 카메라 + 계산값만 확인
       python yolo_track.py --no-rotate <- 영상 회전 없이 시작 (기본은 시계방향 90도 회전)
키:    q 종료,  space 추적 멈춤/재개,  h 시작 자세(START)로,  r 영상 90도 회전 켜기/끄기

필요 패키지: pip install ultralytics opencv-python pyserial
"""
import sys
import time

import cv2
from ultralytics import YOLO

from cobot import LIMITS, Cobot

# ===== 설정 =====
CAMERA_INDEX = 1
MODEL_PATH = "best.pt"          # 직접 학습한 YOLO 가중치
CONF_THRESHOLD = 0.5
TARGET_CLASS = None             # 따라갈 클래스 이름 (model.names 중 하나). None 이면 모든 객체

START = [90, 90, 90, 0]         # 시작 자세 [S1, S2, S3, S4]
ROTATE_CW = True                # 기본 켜짐. True: 영상을 시계방향 90도 돌려서 탐지/추적 (카메라를 옆으로 달았을 때)

PAN_SERVO = 1                   # 좌우를 맞추는 서보 (yaw)
TILT_SERVOS = (4, 3, 2)         # 상하를 맞추는 서보. 이 순서로 1도씩 번갈아 나눠 받는다
# 카메라를 같은 방향(아래)으로 숙일 때 각 서보 각도가 커지면 +1, 작아지면 -1 (S3만 역방향)
PITCH_SIGN = {2: +1, 3: -1, 4: +1}
# 실제로 돌려보고 객체 반대쪽으로 가면 부호를 바꿀 것
PAN_DIR = 1                    # +1: S1 각도가 커지면 카메라가 (화면 기준) 왼쪽으로 돈다, 아니면 -1
TILT_DIR = -1                   # +1: PITCH_SIGN 방향으로 돌리면 카메라가 (화면 기준) 아래를 본다, 아니면 -1

HFOV = 60.0                     # 카메라 좌우 화각(도)
VFOV = 45.0                     # 카메라 상하 화각(도)
GAIN = 0.5                      # 오차의 몇 %만큼 한 번에 움직일지 (크면 빠르지만 흔들림)
DEADBAND = 0.08                 # 화면 중심에서 이 비율 안쪽이면 움직이지 않음 (떨림 방지)
MAX_STEP = 10                   # 한 번에 움직이는 최대 각도 (상하는 3개 서보 합계)
SETTLE = 0.15                   # 이동이 끝난 뒤 카메라 화면이 안정될 때까지 기다리는 시간(초)

WINDOW = "YOLO Track"


def pick_target(result, names, prev_center):
    """추적할 박스 하나를 고른다. 이전 대상과 가장 가까운 것 -> 없으면 신뢰도 최고. 없으면 None"""
    candidates = []
    for box, cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                              result.boxes.conf.tolist()):
        name = names[int(cls)]
        if TARGET_CLASS is None or name == TARGET_CLASS:
            candidates.append((box, name, conf))
    if not candidates:
        return None
    if prev_center is None:
        return max(candidates, key=lambda c: c[2])
    px, py = prev_center
    return min(candidates,
               key=lambda c: ((c[0][0] + c[0][2]) / 2 - px) ** 2 + ((c[0][1] + c[0][3]) / 2 - py) ** 2)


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
    """화면 오차 -> 보낼 명령 목록 [(서보번호, 각도), ...]"""
    hfov, vfov = (VFOV, HFOV) if rotate else (HFOV, VFOV)   # 90도 돌리면 가로/세로 화각이 바뀐다
    new = list(angles)
    pan = angles[PAN_SERVO - 1] - PAN_DIR * step_angle(ex, hfov)   # 오른쪽에 있으면 오른쪽으로
    if in_limit(PAN_SERVO, pan):
        new[PAN_SERVO - 1] = pan
    new = distribute_tilt(TILT_DIR * step_angle(ey, vfov), new)    # 아래에 있으면 아래로
    order = [PAN_SERVO, *TILT_SERVOS] if abs(ex) >= abs(ey) else [*TILT_SERVOS, PAN_SERVO]
    return [(num, new[num - 1]) for num in order if new[num - 1] != angles[num - 1]]


def draw(frame, result, names, target, status, color):
    view = frame.copy()
    h, w = view.shape[:2]
    for box, cls in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist()):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(view, (x1, y1), (x2, y2), (150, 150, 150), 1)
        cv2.putText(view, names[int(cls)], (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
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
    rotate = ROTATE_CW and "--no-rotate" not in sys.argv
    model = YOLO(MODEL_PATH)
    print("모델 클래스:", model.names)
    if TARGET_CLASS is not None and TARGET_CLASS not in model.names.values():
        raise SystemExit(f"TARGET_CLASS '{TARGET_CLASS}' 가 모델 클래스에 없습니다")
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("카메라를 열 수 없습니다. CAMERA_INDEX 확인")

    robot = Cobot() if use_robot else None
    angles = go_start(robot)        # --no-robot 에서는 계산값만 갱신
    queue = []                      # 아직 안 보낸 (서보번호, 각도). 펌웨어가 하나씩만 움직이므로 차례로 보냄
    paused = False
    prev_center = None
    ready_at = 0.0                  # 이 시각 이후에 다음 명령 묶음을 계산한다 (SETTLE)
    was_busy = False
    print("추적 시작 (q 종료, space 멈춤/재개, h 시작 자세)")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("카메라 프레임을 읽지 못했습니다.")
                break
            if rotate:                                   # 탐지 전에 돌려야 화면 오차도 돌린 화면 기준이 된다
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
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
            target = pick_target(result, model.names, prev_center)

            if target is None:
                prev_center = None
                status, color = f"LOST | S={angles}", (0, 0, 255)
                if rotate:
                    status += " | ROT"
            else:
                (x1, y1, x2, y2), name, conf = target
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                prev_center = (cx, cy)
                ex = (cx - w / 2) / (w / 2)             # +: 객체가 오른쪽
                ey = (cy - h / 2) / (h / 2)             # +: 객체가 아래쪽

                if not paused:
                    if robot is None:
                        for num, angle in plan_moves(angles, ex, ey, rotate):
                            angles[num - 1] = angle
                    elif not robot.busy and not queue and time.time() >= ready_at:
                        # 이동 중 화면은 흔들리므로, 이전 묶음이 끝나고 안정된 뒤에만 새로 계산
                        queue = plan_moves(angles, ex, ey, rotate)
                        if queue:
                            robot.start_joint(*queue.pop(0))
                            was_busy = True

                mode = "PAUSED" if paused else "TRACK"
                status = f"{mode} {name} {conf:.2f} | err x{ex:+.2f} y{ey:+.2f} | S={angles}"
                if rotate:
                    status += " | ROT"
                color = (0, 200, 255) if paused else (0, 255, 0)

            cv2.imshow(WINDOW, draw(frame, result, model.names, target, status, color))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                paused = not paused
            if key == ord("r"):
                rotate = not rotate
                prev_center = None                       # 좌표가 바뀌므로 대상을 새로 고름
                print("[ROTATE]", "시계방향 90도" if rotate else "끔")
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
        print("종료")


if __name__ == "__main__":
    main()

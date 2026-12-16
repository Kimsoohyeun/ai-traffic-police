"""[PC] 트래킹 암 카메라로 학습용 사진을 모으고, 지금 모델로 라벨 초안(YOLO txt)까지 만든다.

사진은 yolo_track.py 가 보는 것과 똑같이(팔 카메라, 270도 회전) 저장한다. 학습 화면과 실제 추적 화면이 같아야 잘 인식하기 때문이다.
라벨 초안: 지금 모델(best.pt)이 찾은 박스를 쓰고, 클래스는 박스 가운데 밝기로 정한다(어두우면 ambulance=검은 테이프 컵, 밝으면 car=흰 컵).
           화면에 저장될 박스와 밝기가 미리 보인다. 검은 컵이 빨강으로 안 나오면 DARK_THRESHOLD 를 흰 컵·검은 컵 숫자 사이로 맞춘다.
           초안은 틀릴 수 있으니 라벨 도구에서 꼭 한 번 확인·수정한다. 못 찾은 컵은 직접 박스를 그린다.

실행:  python capture_dataset.py                   <- 카메라만 (팔은 손으로 옮기거나 그대로)
       python capture_dataset.py --port COM9       <- s 키로 팔이 여러 자세를 돌며 자동 촬영
       python capture_dataset.py --scene cross     <- 파일 이름에 장소(cross=교차로)를 붙여 저장 (기존 사진에 더해진다)
키:    space 한 장 저장,  a 자동 저장 켜기/끄기(AUTO_INTERVAL_S 마다),  s 팔 자세 돌며 촬영(--port 필요),
       h 팔 시작 자세로,  q 종료
저장:  dataset_arm/images/*.jpg, dataset_arm/labels/*.txt (YOLO 형식: 클래스 cx cy w h, 0~1), dataset_arm/classes.txt
"""
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

import yolo_track as track       # 카메라 번호, 회전, 팔 통신(Cobot), 안전 범위를 추적 코드와 똑같이 쓴다

OUT_DIR = Path(__file__).parent / "dataset_arm"
CLASS_NAMES = ["ambulance", "car"]          # best.pt 와 같은 순서 (0 ambulance, 1 car)
DARK_THRESHOLD = 90                          # 박스 가운데 평균 밝기(0~255)가 이보다 낮으면 ambulance(검은 컵)
CENTER_FRAC = 0.5                            # 밝기는 박스 가운데 이 비율만 잰다
PRELABEL_CONF = 0.3                          # 라벨 초안에 쓸 최소 신뢰도 (낮게 둬서 놓치는 컵을 줄인다. 틀린 박스는 지우면 됨)
AUTO_INTERVAL_S = 0.7                        # 자동 저장 간격(초). 너무 짧으면 거의 같은 사진만 쌓인다
SETTLE_S = 0.6                               # 팔이 멈춘 뒤 흔들림이 가라앉을 때까지 기다리는 시간
FLUSH_FRAMES = 5                             # 팔 이동 중 쌓인 옛 프레임 버리기

# 자동 촬영 자세 [S1, S2, S3, S4, S5]. 모두 안전 범위 안. S5(카메라)는 90 고정. 필요하면 바꾼다
SWEEP_POSES = [
    [90, 90, 90, 60, 90],
    [70, 90, 90, 60, 90],
    [110, 90, 90, 60, 90],
    [90, 85, 100, 65, 90],
    [70, 85, 100, 65, 90],
    [110, 85, 100, 65, 90],
    [90, 100, 80, 70, 90],
    [60, 100, 80, 70, 90],
    # 뺀 자세: [120,100,80,70] [90,80,110,75] [75,95,95,55] [105,95,95,55] → 팔 근접·흐림·천장만 찍혀서
]


def box_brightness(frame, box) -> float:
    """박스 가운데(CENTER_FRAC) 평균 밝기 0~255. frame 은 BGR, box 는 픽셀 xyxy"""
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * (1 - CENTER_FRAC) / 2, (y2 - y1) * (1 - CENTER_FRAC) / 2
    h, w = frame.shape[:2]
    left, right = max(0, int(x1 + mx)), min(w, int(x2 - mx))
    top, bottom = max(0, int(y1 + my)), min(h, int(y2 - my))
    if right <= left or bottom <= top:
        return 255.0
    return float(cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY).mean())


def detect_boxes(model, frame) -> list:
    """[(클래스번호, 밝기, x1, y1, x2, y2), ...] 픽셀 좌표. 클래스는 밝기로 정한다(어두우면 0 ambulance)"""
    result = model(frame, conf=PRELABEL_CONF, verbose=False)[0]
    boxes = []
    for x1, y1, x2, y2 in result.boxes.xyxy.tolist():
        level = box_brightness(frame, (x1, y1, x2, y2))
        boxes.append((0 if level < DARK_THRESHOLD else 1, level, x1, y1, x2, y2))
    return boxes


def prelabel(model, frame) -> list:
    """라벨 초안 [(클래스번호, cx, cy, w, h), ...] (0~1 정규화)"""
    h, w = frame.shape[:2]
    return [(c, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)
            for c, _, x1, y1, x2, y2 in detect_boxes(model, frame)]


def save_sample(model, frame, tag: str) -> int:
    """사진 한 장과 라벨 초안을 저장하고 박스 수를 돌려준다. 파일 이름은 시각 기반이라 덮어쓰지 않는다"""
    stem = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}_{SCENE}_{tag}"
    cv2.imwrite(str(OUT_DIR / "images" / f"{stem}.jpg"), frame)
    labels = prelabel(model, frame)
    lines = [f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for c, cx, cy, bw, bh in labels]
    (OUT_DIR / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(labels)


def read_frame(cap, rotate: int):
    ok, frame = cap.read()
    if not ok:
        return None
    if rotate:
        frame = cv2.rotate(frame, track.ROTATE_CODES[rotate])
    return frame


def run_sweep(robot, cap, model, rotate: int) -> int:
    """SWEEP_POSES 를 차례로 돌며 자세마다 한 장씩 저장. 저장한 장 수를 돌려준다"""
    saved = 0
    for i, pose in enumerate(SWEEP_POSES):
        print(f"[자동 촬영] {i + 1}/{len(SWEEP_POSES)} 자세 {pose}")
        robot.move_to(*pose)                 # 안전 범위 밖 값은 Cobot 이 잘라 보낸다
        time.sleep(SETTLE_S)
        for _ in range(FLUSH_FRAMES):
            cap.read()
        frame = read_frame(cap, rotate)
        if frame is None:
            break
        boxes = save_sample(model, frame, f"sweep{i:02d}")
        saved += 1
        cv2.imshow(WINDOW, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        print(f"    저장 (박스 {boxes}개)")
    robot.move_to(*track.START)
    return saved


WINDOW = "Dataset capture"


SCENE = "desk"                               # 파일 이름에 붙는 장소 표시. --scene cross 처럼 바꾼다


def main() -> None:
    global SCENE
    port = sys.argv[sys.argv.index("--port") + 1] if "--port" in sys.argv else None
    if "--scene" in sys.argv:
        SCENE = sys.argv[sys.argv.index("--scene") + 1]
    rotate = track.ROTATE_DEG
    (OUT_DIR / "images").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "labels").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")

    model = YOLO(track.MODEL_PATH)
    cap = cv2.VideoCapture(track.CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("카메라를 열 수 없습니다. 추적 프로그램이 카메라를 쓰고 있지 않은지 확인")
    robot = None
    if port:
        robot = track.Cobot(port)
        robot.move_to(*track.START)

    count = len(list((OUT_DIR / "images").glob("*.jpg")))
    auto = False
    last_auto = 0.0
    print(f"저장 폴더: {OUT_DIR}  (지금 {count}장)")
    print("space 저장 / a 자동 저장 / s 팔 자세 돌며 촬영 / h 시작 자세 / q 종료")
    try:
        while True:
            frame = read_frame(cap, rotate)
            if frame is None:
                print("카메라 프레임을 읽지 못했습니다.")
                break
            if robot:
                robot.poll()

            now = time.time()
            if auto and now - last_auto >= AUTO_INTERVAL_S:
                save_sample(model, frame, "auto")
                count += 1
                last_auto = now

            view = frame.copy()
            # 미리보기: 저장될 라벨 초안을 그대로 보여 준다 (빨강 ambulance / 초록 car, 숫자는 밝기)
            for c, level, x1, y1, x2, y2 in detect_boxes(model, frame):
                color = (0, 0, 255) if c == 0 else (0, 255, 0)
                cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(view, f"{CLASS_NAMES[c]} {level:.0f}", (int(x1), int(y1) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            text = f"saved {count} | auto {'ON' if auto else 'off'} | space save  a auto  s sweep  q quit"
            cv2.rectangle(view, (0, 0), (view.shape[1], 30), (0, 0, 0), -1)
            cv2.putText(view, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255) if auto else (0, 255, 0), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                boxes = save_sample(model, frame, "manual")
                count += 1
                print(f"[저장] {count}장째 (라벨 초안 박스 {boxes}개)")
            if key == ord("a"):
                auto = not auto
                print("[자동 저장]", "켬" if auto else "끔")
            if key == ord("s"):
                if robot is None:
                    print("팔 자동 촬영은 --port COMx 로 실행해야 합니다")
                else:
                    count += run_sweep(robot, cap, model, rotate)
            if key == ord("h") and robot:
                robot.move_to(*track.START)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if robot:
            robot.close()
        print(f"종료. 모은 사진 {count}장 → {OUT_DIR}")


if __name__ == "__main__":
    main()

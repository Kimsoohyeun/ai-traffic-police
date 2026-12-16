"""[PC] 팔 카메라 사진(dataset_arm)으로 YOLO를 추가 학습해 best_arm.pt 를 만든다.

- 지금 모델(best.pt, ③ 담당)에서 이어서 학습한다(처음부터보다 빠르고 적은 사진으로도 잘 된다).
- best.pt 는 고정 카메라도 쓰므로 덮어쓰지 않는다. 결과는 best_arm.pt 로 따로 저장한다.
- dataset_arm 원본은 건드리지 않고, train/val 로 나눈 사본을 dataset_arm_split 에 만든다.

실행:  python train_arm.py            (RTX 4070 기준 수 분)
쓰기:  yolo_track.py 의 MODEL_PATH 를 best_arm.pt 로 바꾸거나, 파일 이름을 바꿔 쓴다.
"""
import random
import shutil
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).parent
SRC = ROOT / "dataset_arm"
SPLIT = ROOT / "dataset_arm_split"
# 이미 팔 카메라로 학습한 best_arm.pt 가 있으면 거기서 이어서, 없으면 ③의 best.pt 에서 시작
BASE_MODEL = ROOT / "best_arm.pt" if (ROOT / "best_arm.pt").exists() else ROOT / "best.pt"
OUT_MODEL = ROOT / "best_arm.pt"
CLASS_NAMES = ["ambulance", "car"]     # best.pt 와 같은 순서
VAL_RATIO = 0.2
SEED = 0                               # 나누는 방식을 매번 같게
EPOCHS = 60
IMGSZ = 640
BATCH = 16


def make_split() -> Path:
    """사진을 train/val 로 나눠 복사하고 data.yaml 경로를 돌려준다"""
    images = sorted((SRC / "images").glob("*.jpg"))
    rng = random.Random(SEED)
    shuffled = images[:]
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * VAL_RATIO))
    parts = {"val": shuffled[:n_val], "train": shuffled[n_val:]}
    if SPLIT.exists():
        shutil.rmtree(SPLIT)                 # 사본만 지운다 (원본 dataset_arm 은 그대로)
    for part, files in parts.items():
        (SPLIT / part / "images").mkdir(parents=True)
        (SPLIT / part / "labels").mkdir(parents=True)
        for img in files:
            shutil.copy2(img, SPLIT / part / "images" / img.name)
            label = SRC / "labels" / (img.stem + ".txt")
            if label.exists():
                shutil.copy2(label, SPLIT / part / "labels" / label.name)
    yaml = SPLIT / "data.yaml"
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
    yaml.write_text(f"path: {SPLIT.as_posix()}\ntrain: train/images\nval: val/images\nnames:\n{names}\n", encoding="utf-8")
    print(f"train {len(parts['train'])}장 / val {len(parts['val'])}장 → {SPLIT}")
    return yaml


def main() -> None:
    data_yaml = make_split()
    print(f"시작 모델: {BASE_MODEL.name}")
    model = YOLO(str(BASE_MODEL))
    model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=0,
        project=str(ROOT / "runs_arm"),
        name="train",
        exist_ok=True,
        patience=20,          # 20 에포크 동안 나아지지 않으면 일찍 멈춤
        workers=2,            # Windows 에서 데이터 로더 프로세스를 적게 (메모리·시작 시간)
        hsv_h=0.0, hsv_s=0.0,  # 흑백 카메라라 색 바꾸기는 의미 없음 (밝기 hsv_v 는 기본값 유지)
        # 팔이 움직이며 생기는 장면 변화를 흉내 낸다 (가볍게)
        degrees=10.0,         # ±10도 기울기: 팔 자세에 따라 화면이 조금 기운다
        fliplr=0.5,           # 좌우 반전: 컵은 좌우가 같고, 팔이 좌우 어느 쪽으로도 돈다
        flipud=0.0,           # 상하 반전은 끈다: 영상을 270도 돌려 늘 바로 세우므로 컵이 거꾸로 보일 일이 없다
        shear=2.0,            # 약간 비스듬히: 비스듬히 내려다보는 각도 변화
        perspective=0.0003,   # 약한 원근 변화: 카메라 높이·숙임이 바뀌는 것
    )
    best = ROOT / "runs_arm" / "train" / "weights" / "best.pt"
    if OUT_MODEL.exists():                    # 예전 모델은 날짜를 붙여 남긴다 (새 모델이 더 나쁘면 되돌리려고)
        backup = ROOT / f"best_arm_{time.strftime('%m%d_%H%M')}.pt"
        shutil.copy2(OUT_MODEL, backup)
        print(f"예전 모델 보관: {backup}")
    shutil.copy2(best, OUT_MODEL)
    metrics = YOLO(str(OUT_MODEL)).val(data=str(data_yaml), device=0, verbose=False)
    print(f"저장: {OUT_MODEL}")
    print(f"val mAP50 = {metrics.box.map50:.3f}, mAP50-95 = {metrics.box.map:.3f}")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name}: mAP50 = {metrics.box.ap50[i]:.3f}")


if __name__ == "__main__":
    main()

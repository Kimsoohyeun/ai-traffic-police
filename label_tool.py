"""[PC] 간단한 YOLO 라벨 수정 도구 (OpenCV만 사용, 설치 필요 없음).

capture_dataset.py 가 만든 dataset_arm/images, labels(라벨 초안)를 열어, 빠진 박스를 그리고 틀린 박스를 지운다.
라벨 형식: 한 줄에 "클래스 cx cy w h" (0~1 정규화). 클래스 0 = ambulance(검은 컵), 1 = car(흰 컵).

실행:  python label_tool.py              <- 아직 안 본 첫 사진부터
       python label_tool.py --start 120  <- 120번째 사진부터
마우스: 왼쪽 끌기 = 새 박스(지금 클래스로),  왼쪽 클릭 = 박스 선택,  오른쪽 클릭 = 그 자리 박스 삭제
키:    0 / 1 = 클래스 고르기 (선택한 박스가 있으면 그 박스 클래스도 바꿈)
       d = 다음 사진,  a = 이전 사진 (넘어갈 때 자동 저장)
       f = 박스가 하나도 없는 다음 사진으로,  z = 방금 그린 박스 취소,  q = 저장하고 종료
본 사진은 dataset_arm/label_progress.txt 에 적혀, 다음에 실행하면 이어서 시작한다.
"""
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).parent / "dataset_arm"
CLASS_NAMES = ["ambulance", "car"]
CLASS_COLORS = [(0, 0, 255), (0, 200, 0)]     # BGR: ambulance 빨강, car 초록
SELECT_COLOR = (0, 255, 255)
DISPLAY_SCALE = 1.3                           # 화면에 키워 보여 주는 배율 (사진 400x640 이 작아서)
MIN_BOX_PX = 6                                # 이보다 작게 끈 것은 클릭으로 본다 (원본 픽셀)
WINDOW = "Label tool"


class Labeler:
    """사진 한 장의 박스 목록을 들고 마우스·키 입력으로 고친다. 박스는 원본 픽셀 [cls, x1, y1, x2, y2]"""

    def __init__(self, images: list) -> None:
        self.images = images
        self.index = 0
        self.boxes = []
        self.image = None
        self.current_class = 0
        self.selected = None          # 선택한 박스 번호
        self.drag_start = None        # 끌기 시작점(원본 픽셀)
        self.drag_now = None
        self.added = []               # 이번 사진에서 새로 그린 박스 (z 취소용)

    # ---------- 파일 ----------
    def label_path(self, i: int) -> Path:
        return ROOT / "labels" / (self.images[i].stem + ".txt")

    def load(self, i: int) -> None:
        self.index = i
        self.image = cv2.imread(str(self.images[i]))
        h, w = self.image.shape[:2]
        self.boxes = []
        path = self.label_path(i)
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
                self.boxes.append([c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        self.selected = None
        self.added = []

    def save(self) -> None:
        h, w = self.image.shape[:2]
        lines = []
        for c, x1, y1, x2, y2 in self.boxes:
            x1, x2 = sorted((max(0.0, x1), min(float(w), x2)))
            y1, y2 = sorted((max(0.0, y1), min(float(h), y2)))
            lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        self.label_path(self.index).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        mark_done(self.images[self.index].stem)

    # ---------- 마우스 ----------
    def box_at(self, x: float, y: float):
        """(x, y)를 품은 박스 중 가장 작은 것의 번호. 없으면 None (겹친 박스 중 안쪽 것을 고르기 쉽게)"""
        hits = [(abs((b[3] - b[1]) * (b[4] - b[2])), k) for k, b in enumerate(self.boxes)
                if b[1] <= x <= b[3] and b[2] <= y <= b[4]]
        return min(hits)[1] if hits else None

    def on_mouse(self, event, dx, dy, flags, param) -> None:
        x, y = dx / DISPLAY_SCALE, dy / DISPLAY_SCALE
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (x, y)
            self.drag_now = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start:
            self.drag_now = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start:
            (x0, y0), self.drag_start = self.drag_start, None
            if abs(x - x0) < MIN_BOX_PX or abs(y - y0) < MIN_BOX_PX:      # 거의 안 끌었으면 클릭 = 선택
                self.selected = self.box_at(x, y)
            else:
                self.boxes.append([self.current_class, min(x0, x), min(y0, y), max(x0, x), max(y0, y)])
                self.added.append(self.boxes[-1])
                self.selected = len(self.boxes) - 1
        elif event == cv2.EVENT_RBUTTONDOWN:
            k = self.box_at(x, y)
            if k is not None:
                removed = self.boxes.pop(k)
                if removed in self.added:
                    self.added.remove(removed)
                self.selected = None

    # ---------- 화면 ----------
    def render(self):
        view = cv2.resize(self.image, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
        s = DISPLAY_SCALE
        for k, (c, x1, y1, x2, y2) in enumerate(self.boxes):
            color = SELECT_COLOR if k == self.selected else CLASS_COLORS[c]
            cv2.rectangle(view, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)), color, 2)
            cv2.putText(view, CLASS_NAMES[c], (int(x1 * s), int(y1 * s) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        if self.drag_start and self.drag_now:
            (x0, y0), (x1, y1) = self.drag_start, self.drag_now
            cv2.rectangle(view, (int(x0 * s), int(y0 * s)), (int(x1 * s), int(y1 * s)), CLASS_COLORS[self.current_class], 1)
        done = "v" if self.images[self.index].stem in load_done() else " "
        bar = (f"[{done}] {self.index + 1}/{len(self.images)}  class={self.current_class} {CLASS_NAMES[self.current_class]}"
               f"  boxes={len(self.boxes)}")
        cv2.rectangle(view, (0, 0), (view.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(view, bar, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, CLASS_COLORS[self.current_class], 1, cv2.LINE_AA)
        help_text = "drag:add  click:select  Rclick:del  0/1:class  a/d:prev/next  f:no-box  z:undo  q:quit"
        cv2.putText(view, help_text, (6, view.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1, cv2.LINE_AA)
        return view

    # ---------- 키 ----------
    def handle_key(self, key: int) -> bool:
        """키 하나 처리. 끝내야 하면 False"""
        if key in (ord("0"), ord("1")):
            self.current_class = key - ord("0")
            if self.selected is not None and self.selected < len(self.boxes):
                self.boxes[self.selected][0] = self.current_class
        elif key == ord("d") and self.index < len(self.images) - 1:
            self.save()
            self.load(self.index + 1)
        elif key == ord("a") and self.index > 0:
            self.save()
            self.load(self.index - 1)
        elif key == ord("f"):
            self.save()
            for i in range(self.index + 1, len(self.images)):
                self.load(i)
                if not self.boxes:
                    break
        elif key == ord("z") and self.added:
            last = self.added.pop()
            if last in self.boxes:
                self.boxes.remove(last)
            self.selected = None
        elif key == ord("q"):
            self.save()
            return False
        return True


PROGRESS = ROOT / "label_progress.txt"


def load_done() -> set:
    return set(PROGRESS.read_text(encoding="utf-8").split()) if PROGRESS.exists() else set()


def mark_done(stem: str) -> None:
    done = load_done()
    if stem not in done:
        with PROGRESS.open("a", encoding="utf-8") as f:
            f.write(stem + "\n")


def main() -> None:
    images = sorted((ROOT / "images").glob("*.jpg"))
    if not images:
        raise SystemExit(f"사진이 없습니다: {ROOT / 'images'}")
    labeler = Labeler(images)
    if "--start" in sys.argv:
        start = int(sys.argv[sys.argv.index("--start") + 1]) - 1
    else:
        done = load_done()
        start = next((i for i, p in enumerate(images) if p.stem not in done), 0)
    labeler.load(max(0, min(start, len(images) - 1)))
    print(__doc__.split("마우스:")[1].split("본 사진은")[0])
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, labeler.on_mouse)
    while True:
        cv2.imshow(WINDOW, labeler.render())
        key = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:   # 창 X 버튼으로 닫아도 저장
            labeler.save()
            break
        if key != 255 and not labeler.handle_key(key):
            break
    cv2.destroyAllWindows()
    print(f"저장했습니다. 본 사진 {len(load_done())}/{len(images)}장")


if __name__ == "__main__":
    main()

"""수신호 판정 규칙 (카메라·MediaPipe와 분리해서 좌표만으로 시험할 수 있게 둔다).

좌표: MediaPipe Pose 정규화 좌표. x는 왼쪽 0 → 오른쪽 1, y는 위 0 → 아래 1 (좌우 반전하지 않은 원본 영상 기준).
왼손·오른손: 관제사 본인 기준 (MediaPipe의 LEFT_* 랜드마크가 본인 왼쪽이다).
"""
from collections import deque
from dataclasses import dataclass

# MediaPipe Pose 랜드마크 번호
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_WRIST, RIGHT_WRIST = 15, 16

# 발행 값 (CLAUDE.md 3절 계약)
STOP_ALL = "STOP_ALL"   # 양팔 벌림: 전체 정지
GO_NS = "STOP_EW"       # 왼손 들고 오른손 흔듦: 동서 정지 = 남북 진행
GO_EW = "STOP_NS"       # 오른손 들고 왼손 흔듦: 남북 정지 = 동서 진행
NONE = "NONE"

# 판정 기준. 길이는 모두 어깨 너비 배수라서 카메라와의 거리가 달라도 같은 기준이 된다.
MIN_VISIBILITY = 0.5
SPREAD_HEIGHT_TOL = 0.6      # 양팔 벌림: 손목과 어깨의 높이 차가 이 안
SPREAD_OUT_DIST = 0.8        # 양팔 벌림: 손목이 자기 어깨에서 옆으로 이만큼 이상 떨어짐
RAISE_MIN = 0.3              # 손 듦: 손목이 어깨보다 이만큼 이상 위
WAVE_MIN_RANGE = 0.5         # 흔듦: 최근 WINDOW_S 동안 손목 x 이동 폭
STILL_MAX_RANGE = 0.35       # 들고 있는 손은 이 폭보다 덜 움직여야 한다
WINDOW_S = 1.0
MIN_SAMPLES = 5              # 흔듦을 판단하려면 최근 1초에 이만큼은 프레임이 있어야 한다


@dataclass
class Point:
    x: float
    y: float
    visibility: float = 1.0


class GestureClassifier:
    """프레임마다 랜드마크를 넣으면 그 순간의 수신호를 돌려준다. 흔듦은 최근 1초 기록으로 판단한다."""

    def __init__(self) -> None:
        # (시각 s, 왼손목 x, 오른손목 x). 단위는 정규화 좌표
        self._history: deque[tuple[float, float, float]] = deque()

    def update(self, t: float, landmarks: dict[int, Point] | None) -> str:
        if landmarks is None or not self._visible(landmarks):
            self._history.clear()          # 사람을 놓치면 흔듦 기록도 버린다
            return NONE

        ls, rs = landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER]
        lw, rw = landmarks[LEFT_WRIST], landmarks[RIGHT_WRIST]
        shoulder_w = abs(ls.x - rs.x)
        if shoulder_w < 1e-3:              # 옆으로 서 있으면 기준을 잡을 수 없다
            return NONE

        self._history.append((t, lw.x, rw.x))
        while self._history and t - self._history[0][0] > WINDOW_S:
            self._history.popleft()

        if self._is_spread(ls, rs, lw, rw, shoulder_w):
            return STOP_ALL

        left_range, right_range = self._x_ranges()
        if left_range is None:
            return NONE
        left_up = (ls.y - lw.y) > RAISE_MIN * shoulder_w
        right_up = (rs.y - rw.y) > RAISE_MIN * shoulder_w
        left_wave = left_range > WAVE_MIN_RANGE * shoulder_w
        right_wave = right_range > WAVE_MIN_RANGE * shoulder_w
        left_still = left_range < STILL_MAX_RANGE * shoulder_w
        right_still = right_range < STILL_MAX_RANGE * shoulder_w

        if left_up and left_still and right_wave:
            return GO_NS
        if right_up and right_still and left_wave:
            return GO_EW
        return NONE

    @staticmethod
    def _visible(landmarks: dict[int, Point]) -> bool:
        needed = (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_WRIST, RIGHT_WRIST)
        return all(i in landmarks and landmarks[i].visibility >= MIN_VISIBILITY for i in needed)

    @staticmethod
    def _is_spread(ls: Point, rs: Point, lw: Point, rw: Point, shoulder_w: float) -> bool:
        def arm_out(s: Point, w: Point) -> bool:
            level = abs(w.y - s.y) < SPREAD_HEIGHT_TOL * shoulder_w
            out = abs(w.x - s.x) > SPREAD_OUT_DIST * shoulder_w
            return level and out

        # 두 손목이 몸 양쪽으로 갈라져 있어야 한다(한쪽으로 두 팔을 뻗은 경우 제외)
        apart = abs(lw.x - rw.x) > shoulder_w * (1 + 2 * SPREAD_OUT_DIST) * 0.9
        return arm_out(ls, lw) and arm_out(rs, rw) and apart

    def _x_ranges(self) -> tuple[float | None, float | None]:
        if len(self._history) < MIN_SAMPLES:
            return None, None
        lxs = [h[1] for h in self._history]
        rxs = [h[2] for h in self._history]
        return max(lxs) - min(lxs), max(rxs) - min(rxs)


class HoldFilter:
    """같은 판정이 hold_s 이상 이어져야 확정한다. 흔들리는 순간 판정으로 신호가 튀지 않게 하려고."""

    def __init__(self, hold_s: float = 0.5) -> None:
        self.hold_s = hold_s
        self._candidate = NONE
        self._since = 0.0
        self.stable = NONE

    def update(self, t: float, raw: str) -> str:
        if raw != self._candidate:
            self._candidate = raw
            self._since = t
        elif t - self._since >= self.hold_s:
            self.stable = raw
        return self.stable

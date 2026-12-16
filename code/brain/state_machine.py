"""
① 두뇌(상태 기계) — CLAUDE.md 4절 규칙을 코드로 옮긴 것.

이 파일은 MQTT도 Flask도 모른다.
  - handle_message() 로 메시지를 받아 "입력 상태"를 바꾸고
  - tick() 을 자주(0.1초마다) 불러 주면 "지금 네 방향 신호가 무엇이어야 하는지" 계산한다.
그래서 브로커 없이도 test_brain.py 로 규칙을 시험할 수 있다.

시간은 전부 time.monotonic() 값(초)을 인자 now 로 받는다.
  왜? 컴퓨터 시계가 바뀌어도(시간 동기화 등) 타이머가 튀지 않고,
      테스트에서 가짜 시간을 넣을 수 있기 때문이다.
"""
import json
import logging
import threading
from collections import deque
from datetime import datetime

log = logging.getLogger("brain")

# ---------- 이름 (CLAUDE.md 2절) ----------
DIRS = ("N", "E", "S", "W")  # traffic/signal 에 쓰는 순서 그대로
PHASE_OF = {"N": "NS", "S": "NS", "E": "EW", "W": "EW"}
OTHER_PHASE = {"NS": "EW", "EW": "NS"}
POSES = ("STOP_EW", "STOP_NS", "STOP_ALL", "NONE")
POSE_TO_PHASE = {"STOP_EW": "NS", "STOP_NS": "EW"}  # 나머지(STOP_ALL/NONE)는 ALL-RED
# 웹캠 포즈 따르기 모드에서 로그에 남길 설명 (④ 담당 수신호 표 그대로)
#   보내는 값: (동작, 화면 표시, 뜻)
POSE_TABLE = {
    "STOP_ALL": ("양팔을 옆으로 쭉 벌림 (손이 어깨 높이)", "STOP ALL", "전체 정지"),
    "STOP_EW": ("왼손 들고 가만히 + 오른손을 좌우로 흔듦", "GO N-S", "남북 진행"),
    "STOP_NS": ("오른손 들고 가만히 + 왼손을 좌우로 흔듦", "GO E-W", "동서 진행"),
    "NONE": ("그 외 전부", "-", "지시 없음"),
}

# ---------- 시간 상수 (초) ----------
YELLOW_SEC = 1.0
ALL_RED_SEC = 1.0
EMERGENCY_TIMEOUT = 2.0   # 3절: 2초 동안 안 오면 긴급차량 없음
POSE_TIMEOUT = 5.0        # 3절: 5초 동안 안 오면 포즈 없음
QUEUE_TIMEOUT = 3.0       # queue 는 1초마다 오므로 3초 끊기면 "안 온다"고 본다
INTERLOCK_TIMEOUT = 3.0   # interlock 도 1초마다 온다
DEFAULT_GREEN = 10.0      # 4절: queue 가 안 오면 기본 10초
GREEN_MIN, GREEN_MAX = 5.0, 15.0


class BadMessage(ValueError):
    """형식이 틀린 메시지. 서버는 이것을 잡아서 로그만 남기고 무시한다(프로그램이 죽으면 안 됨)."""


# ======================================================================
# 메시지 해석 함수들 — 형식이 틀리면 BadMessage
# ======================================================================
def _load_json_object(text):
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise BadMessage(f"JSON 이 아님 ({e})")
    if not isinstance(data, dict):
        raise BadMessage("JSON 객체({...})가 아님")
    return data


def parse_queue(text):
    """'{"N":3,"E":0,"S":1,"W":2}' → {"N":3,...}. 네 방향 모두 0 이상의 숫자여야 한다."""
    data = _load_json_object(text)
    queue = {}
    for d in DIRS:
        v = data.get(d)
        # bool 은 파이썬에서 int 의 일종이라 따로 막는다 (True 가 1대로 세지면 안 됨)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            raise BadMessage(f"{d} 값이 0 이상의 숫자가 아님: {v!r}")
        queue[d] = int(v)
    return queue


def parse_emergency(text):
    """'{"dir":"E","type":"ambulance","conf":0.87}' → dict. dir 만 꼭 필요하다."""
    data = _load_json_object(text)
    d = data.get("dir")
    if d not in DIRS:
        raise BadMessage(f"dir 이 N/E/S/W 가 아님: {d!r}")
    conf = data.get("conf")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool):
        conf = None
    return {"dir": d, "type": str(data.get("type", "")), "conf": conf}


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


# ======================================================================
# 두뇌
# ======================================================================
class Brain:
    def __init__(self, now):
        # MQTT 스레드, 타이머 스레드, Flask 스레드가 동시에 만지므로 자물쇠 하나로 보호한다.
        self.lock = threading.RLock()

        # ---------- 입력: 다른 담당이 보내 준 최신 값 ----------
        self.queue = None             # ③ YOLO 대기 대수 {"N":3,...}
        self.queue_at = None
        self.dashboard_queue = None   # 대체 입력: 대시보드에서 직접 넣은 대기 대수
        self.emergency = None         # ③ {"dir":"E","type":...,"conf":...}
        self.emergency_at = None
        self.pose = "NONE"            # ④ 포즈
        self.pose_at = None
        self.manual_source = "pose"   # MANUAL 입력원: "pose"(웹캠) 또는 "button"(대시보드 대체)
        self.button_cmd = "STOP_ALL"
        self.interlock = None         # ② "occupied"/"clear", None = 아직 못 받음
        self.interlock_at = None
        self.estop = False            # 마지막으로 받은 traffic/estop 값
        self.estop_latched = False    # 0 이 와도 사람이 모드를 다시 고를 때까지 ESTOP 유지
        self.user_mode = "AUTO"       # 대시보드에서 고른 모드: AUTO / MANUAL
        self.clients = {}             # traffic/hello/<이름> → "online"/"offline"

        # ---------- 출력 상태 ----------
        self.mode = "AUTO"            # 실제 모드: AUTO / EVP / MANUAL / ESTOP
        self.stage = "ALL_RED"        # 신호 단계: "G" / "Y" / "ALL_RED"
        self.phase = None             # G·Y 인 위상("NS"/"EW"), ALL_RED 면 None
        self.stage_since = now        # 지금 단계가 시작된 시각
        self.last_phase = None        # 마지막으로 열렸던 위상 (AUTO 에서 번갈아 열기용)
        self.waiting_interlock = False
        self.events = deque(maxlen=200)   # 대시보드에 보여 줄 최근 기록
        self._last_signal = None
        self._logged_pose = None      # 웹캠 포즈 따르기 중 마지막으로 로그에 남긴 포즈

        self._log("두뇌 시작 — 처음에는 모두 R")

    # ------------------------------------------------------------------
    # 기록: 4절 "모든 모드 전환과 신호 변경은 시각과 함께 로그로 남긴다"
    # ------------------------------------------------------------------
    def _log(self, text):
        stamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self.events.appendleft(f"{stamp}  {text}")
        log.info(text)

    def note(self, text):
        """바깥(server.py)에서 대시보드 기록란과 로그 파일에 한 줄 남길 때 쓴다."""
        with self.lock:
            self._log(text)

    # ------------------------------------------------------------------
    # 입력 처리
    # ------------------------------------------------------------------
    def handle_message(self, topic, payload, now):
        """MQTT 메시지 하나를 처리한다. 형식이 틀리면 BadMessage 를 던진다."""
        text = payload.strip()
        with self.lock:
            if topic == "traffic/queue":
                self.queue = parse_queue(text)
                self.queue_at = now

            elif topic == "traffic/emergency":
                self.emergency = parse_emergency(text)
                self.emergency_at = now

            elif topic == "traffic/pose":
                if text not in POSES:
                    raise BadMessage(f"알 수 없는 포즈: {text!r}")
                # 웹캠 포즈 따르기 중이면 tick 에서 표 형식으로 남기므로 여기선 생략 (중복 방지)
                if text != self.pose and not self._following_pose():
                    self._log(f"포즈 {self.pose} → {text}")
                self.pose = text
                self.pose_at = now

            elif topic == "traffic/interlock":
                if text not in ("occupied", "clear"):
                    raise BadMessage(f"interlock 값이 occupied/clear 가 아님: {text!r}")
                if text != self.interlock:
                    self._log(f"인터락 {self.interlock} → {text}")
                self.interlock = text
                self.interlock_at = now

            elif topic == "traffic/estop":
                if text not in ("0", "1"):
                    raise BadMessage(f"estop 값이 0/1 이 아님: {text!r}")
                self.set_estop(text == "1")

            elif topic.startswith("traffic/hello/"):
                name = topic[len("traffic/hello/"):]
                if not name or text not in ("online", "offline"):
                    raise BadMessage(f"hello 형식 오류: {topic} = {text!r}")
                if self.clients.get(name) != text:
                    self._log(f"접속 상태: {name} = {text}")
                self.clients[name] = text

            else:
                raise BadMessage(f"모르는 주제: {topic}")

    def set_estop(self, on):
        """비상정지 켜기/끄기. MQTT 로 받았을 때와 대시보드 버튼 둘 다 여기로 온다."""
        with self.lock:
            if on and not self.estop:
                self._log("비상정지 ON 수신")
            if not on and self.estop:
                self._log("비상정지 OFF 수신 — 대시보드에서 모드를 골라야 다시 움직인다")
            self.estop = on
            if on:
                self.estop_latched = True

    def set_user_mode(self, mode):
        """대시보드에서 AUTO / MANUAL 을 고른다. 성공하면 (True, 설명), 아니면 (False, 이유)."""
        if mode not in ("AUTO", "MANUAL"):
            return False, "모드는 AUTO 또는 MANUAL 만 고를 수 있다"
        with self.lock:
            if self.estop:
                return False, "비상정지가 아직 켜져 있다 (먼저 해제)"
            if self.estop_latched:
                self._log("비상정지 해제 확인 — 사람이 모드를 다시 고름")
            self.estop_latched = False
            if mode != self.user_mode:
                self._log(f"대시보드 모드 선택: {mode}")
            self.user_mode = mode
            return True, f"{mode} 선택됨"

    def set_manual(self, cmd):
        """MANUAL 대체 입력. STOP_EW/STOP_NS/STOP_ALL 은 버튼, POSE 는 웹캠 포즈를 따른다."""
        with self.lock:
            if cmd == "POSE":
                self.manual_source = "pose"
                self._log("MANUAL 입력원: 웹캠 포즈")
            elif cmd in ("STOP_EW", "STOP_NS", "STOP_ALL"):
                self.manual_source = "button"
                self.button_cmd = cmd
                self._log(f"MANUAL 버튼: {cmd}")
            else:
                return False
            return True

    def set_dashboard_queue(self, queue):
        """대체 입력: YOLO 가 안 될 때 대시보드에서 대기 대수를 넣는다. None 이면 지운다."""
        with self.lock:
            self.dashboard_queue = queue
            self._log(f"대시보드 대기 대수: {queue}")

    # ------------------------------------------------------------------
    # 입력을 "지금 유효한 값"으로 바꾸는 도우미들 (시간 초과 처리)
    # ------------------------------------------------------------------
    def _emergency_active(self, now):
        return self.emergency_at is not None and now - self.emergency_at <= EMERGENCY_TIMEOUT

    def interlock_state(self, now):
        """'occupied' / 'clear' / 'unknown'(아직 못 받았거나 3초 넘게 끊김)."""
        if self.interlock_at is None or now - self.interlock_at > INTERLOCK_TIMEOUT:
            return "unknown"
        return self.interlock

    def _interlock_blocks(self, now):
        # unknown 은 막지 않는다.
        # 왜? VL53L0X 를 버리는 경우(10절 대체 순서)에도 시연이 돌아가야 하기 때문.
        # 센서 상태는 대시보드 상태 표의 "인터락" 칸에서 확인한다.
        return self.interlock_state(now) == "occupied"

    def queue_now(self, now):
        """(대기 대수 dict 또는 None, 출처). YOLO 값이 살아 있으면 그것을 먼저 쓴다."""
        if self.queue is not None and now - self.queue_at <= QUEUE_TIMEOUT:
            return self.queue, "yolo"
        if self.dashboard_queue is not None:
            return self.dashboard_queue, "dashboard"
        return None, "none"

    def green_time(self, phase, now):
        """4절: clamp(5 + 1 × 그 위상의 대기 대수 합, 5, 15). queue 가 없으면 10초."""
        queue, _ = self.queue_now(now)
        if queue is None:
            return DEFAULT_GREEN
        cars = sum(queue[d] for d in DIRS if PHASE_OF[d] == phase)
        return _clamp(5 + 1 * cars, GREEN_MIN, GREEN_MAX)

    def manual_cmd(self, now):
        if self.manual_source == "button":
            return self.button_cmd
        if self.pose_at is None or now - self.pose_at > POSE_TIMEOUT:
            return "NONE"   # 포즈 5초 없음 → ALL-RED
        return self.pose

    def _following_pose(self):
        """지금 MANUAL + '웹캠 포즈 따르기' 인가?"""
        return self.mode == "MANUAL" and self.manual_source == "pose"

    def _log_pose(self, now):
        """웹캠 포즈 따르기 중, 실제로 따르는 포즈가 바뀌면 수신호 표 형식으로 한 줄 남긴다.
        포즈가 5초 안 와서 NONE 이 된 경우도 여기서 잡힌다(manual_cmd 가 NONE 을 돌려줌)."""
        if not self._following_pose():
            self._logged_pose = None   # 다시 들어오면 첫 포즈부터 다시 남기도록
            return
        cmd = self.manual_cmd(now)
        if cmd == self._logged_pose:
            return
        action, shown, meaning = POSE_TABLE[cmd]
        if cmd == "NONE" and (self.pose_at is None or now - self.pose_at > POSE_TIMEOUT):
            action = "포즈 5초 없음"
        self._log(f"수신호 [{shown}] {action} → {cmd} ({meaning})")
        self._logged_pose = cmd

    # ------------------------------------------------------------------
    # 1단계: 모드 결정. 우선순위 ESTOP > (인터락) > MANUAL > EVP > AUTO
    #   인터락은 모드가 아니라 "새 위상을 열지 말라"는 브레이크라서 3단계에서 처리한다.
    # ------------------------------------------------------------------
    def _decide_mode(self, now):
        if self.estop or self.estop_latched:
            return "ESTOP"
        if self.user_mode == "MANUAL":
            return "MANUAL"
        if self._emergency_active(now):
            return "EVP"
        # 4절: 긴급차량이 2초간 안 보이고 "인터락이 clear 면" AUTO 로 돌아간다.
        #      중앙에 차(구급차)가 아직 있으면 EVP 를 유지한다.
        if self.mode == "EVP" and self._interlock_blocks(now):
            return "EVP"
        return "AUTO"

    # ------------------------------------------------------------------
    # 2단계: 지금 열려 있어야 할 위상(target) 결정. None = 모두 R
    # ------------------------------------------------------------------
    def _target_phase(self, now):
        if self.mode == "ESTOP":
            return None
        if self.mode == "MANUAL":
            return POSE_TO_PHASE.get(self.manual_cmd(now))
        if self.mode == "EVP":
            return PHASE_OF[self.emergency["dir"]]
        # AUTO: 지금 초록이면 초록 시간이 끝날 때까지 유지, 끝나면 반대쪽
        if self.stage == "G":
            if now - self.stage_since < self.green_time(self.phase, now):
                return self.phase
            return OTHER_PHASE[self.phase]
        # 노랑/ALL-RED 중이면 마지막에 열렸던 위상의 반대쪽 (처음이면 NS)
        return OTHER_PHASE[self.last_phase] if self.last_phase else "NS"

    def _set_stage(self, stage, phase, now):
        self.stage = stage
        self.phase = phase
        self.stage_since = now

    # ------------------------------------------------------------------
    # tick: 0.1초마다 불린다. 1단계 → 2단계 → 3단계(전환 순서 지키기)
    # ------------------------------------------------------------------
    def tick(self, now):
        with self.lock:
            # 1단계: 모드
            new_mode = self._decide_mode(now)
            if new_mode != self.mode:
                extra = f" (긴급차량 방향 {self.emergency['dir']})" if new_mode == "EVP" else ""
                self._log(f"모드 {self.mode} → {new_mode}{extra}")
                self.mode = new_mode

            # 웹캠 포즈 따르기 중이면 수신호를 표 형식으로 로그에 남긴다
            self._log_pose(now)

            if self.mode == "ESTOP":
                # 4절: 즉시 모두 R (전환 순서 생략)
                if self.stage != "ALL_RED":
                    self._set_stage("ALL_RED", None, now)
                self.waiting_interlock = False
            else:
                # 2단계: 목표 위상
                target = self._target_phase(now)
                elapsed = now - self.stage_since

                # 3단계: 초록 → Y 1초 → ALL-RED 1초 → 다음 위상 G
                if self.stage == "G":
                    if target != self.phase:
                        # 닫는 것은 인터락과 상관없이 언제나 허용
                        self._set_stage("Y", self.phase, now)
                elif self.stage == "Y":
                    if elapsed >= YELLOW_SEC:
                        self._set_stage("ALL_RED", None, now)
                elif self.stage == "ALL_RED":
                    if target is None or elapsed < ALL_RED_SEC:
                        self.waiting_interlock = False
                    elif self._interlock_blocks(now):
                        # 새 위상을 열지 않고 ALL-RED 로 기다린다 (꼬리물기 방지)
                        if not self.waiting_interlock:
                            self._log(f"인터락: 중앙에 차가 있어 {target} 를 열지 않고 대기")
                        self.waiting_interlock = True
                    else:
                        if self.waiting_interlock:
                            self._log("인터락 해제 — 진행")
                        self.waiting_interlock = False
                        self._set_stage("G", target, now)
                        self.last_phase = target

            # 신호가 바뀌었으면 기록
            signal = self.signal_string()
            if signal != self._last_signal:
                self._log(f"신호 {signal}")
                self._last_signal = signal

    # ------------------------------------------------------------------
    # 출력
    # ------------------------------------------------------------------
    def signal_dict(self):
        out = {}
        for d in DIRS:
            if self.stage in ("G", "Y") and self.phase == PHASE_OF[d]:
                out[d] = self.stage
            else:
                out[d] = "R"
        return out

    def signal_string(self):
        """traffic/signal 내용: 'NS:G,EW:R' (위상 2개, 이 순서)
        팔이 2대(W, E)로 줄어 방향 4개 대신 위상 기준으로 바꿨다 (① 담당 합의).
        N과 S, E와 W는 항상 같은 신호이므로 정보는 그대로다."""
        sig = self.signal_dict()
        return f"NS:{sig['N']},EW:{sig['E']}"

    def snapshot(self, now):
        """대시보드용 현재 상태 (JSON 으로 바꿀 수 있는 dict)."""
        with self.lock:
            queue, queue_src = self.queue_now(now)
            remaining = None
            if self.mode == "AUTO" and self.stage == "G":
                remaining = max(0.0, self.green_time(self.phase, now) - (now - self.stage_since))
            em_active = self._emergency_active(now)
            return {
                "mode": self.mode,
                "user_mode": self.user_mode,
                "stage": self.stage,
                "phase": self.phase,
                "signal": self.signal_dict(),
                "signal_text": self.signal_string(),
                "green_remaining": None if remaining is None else round(remaining, 1),
                "green_time": {p: self.green_time(p, now) for p in ("NS", "EW")},
                "queue": queue,
                "queue_source": queue_src,
                "emergency": self.emergency if em_active else None,
                "pose": self.pose if (self.pose_at and now - self.pose_at <= POSE_TIMEOUT) else None,
                "manual_source": self.manual_source,
                "manual_cmd": self.manual_cmd(now),
                "interlock": self.interlock_state(now),
                "waiting_interlock": self.waiting_interlock,
                "estop": self.estop,
                "estop_latched": self.estop_latched,
                "clients": dict(self.clients),
                "events": list(self.events)[:60],
            }

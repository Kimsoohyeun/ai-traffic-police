"""② MQTT ↔ 아두이노 통제 팔 브리지. 팔 2대(N팔, E팔)를 맡는다. 한 PC에서 둘 다, 또는 PC마다 하나씩 실행해도 된다.

팔 하나가 도로 2개를 밑판을 돌려 번갈아 막는다 (arms.json의 roads: [도로1, 도로2])
  N팔: 도로1=북(N), 도로2=서(W)      E팔: 도로1=남(S), 도로2=동(E)
팔 자세 (펌웨어와 같은 글자)
  A 도로1 일자(2차선 모두 막음)   B 도로1 절반(들어오는 차선만 막음)
  C 도로2 일자                    D 도로2 절반
  U 들어 올림(두 도로 모두 열림)

구독 traffic/signal  "N:G,E:R,S:G,W:R" (팀 약속 그대로) → 팔마다 자세를 계산해 시리얼로 보낸다
       내 두 도로 중 진행(G 또는 Y)인 도로는 열고, 다른 도로의 들어오는 차선을 막는다.
       둘 다 정지(R)이면 방금까지 진행이던 도로를 일자로 막는다. 메시지에 없는 방향은 R로 본다.
구독 traffic/estop   "1" → 팔마다 일자로 막고, 해제("0") 전까지 신호 무시
발행 traffic/hello/<이름>  online / offline

실행 예 (myenv: paho-mqtt 2.x, pyserial)
  python arm_bridge.py --broker 192.168.0.10 --arm N=COM4 --arm E=COM5
팔 각도는 arms.json에서 읽어 시작할 때 각 팔에 보낸다(다시 업로드할 필요 없음).
"""
import argparse
import json
import re
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt
import serial

TOPIC_SIGNAL = "traffic/signal"
TOPIC_ESTOP = "traffic/estop"
DIRECTIONS = ("N", "E", "S", "W")
ARM_NAMES = ("N", "E")
POSES = ("A", "B", "C", "D", "U")
GO_SIGNALS = ("G", "Y")         # 노랑은 아직 빠져나가는 중이라 열어 둔다
SERIAL_BAUD = 9600
BOOT_WAIT_S = 2.5               # 포트를 열면 Uno가 재시작되므로 READY까지 기다리는 시간
DEFAULT_CONFIG = Path(__file__).parent / "arms.json"

SIGNAL_PATTERN = re.compile(r"^([NESW]):([GYR])$")


def parse_signal(payload: str) -> dict[str, str] | None:
    """'N:G,E:R,S:G,W:R' → {'N':'G',...}. 방향 일부만 있어도 되지만 같은 방향이 두 번 나오거나 형식이 틀리면 None."""
    result: dict[str, str] = {}
    for part in payload.strip().split(","):
        m = SIGNAL_PATTERN.match(part.strip())
        if not m or m.group(1) in result:
            return None
        result[m.group(1)] = m.group(2)
    return result or None


def choose_pose(roads: tuple[str, str], signal: dict[str, str], last_go: str | None) -> tuple[str, str | None]:
    """팔이 맡은 두 도로의 신호로 자세를 고른다. 돌려주는 것: (자세 글자, 마지막으로 진행이던 도로)."""
    road1, road2 = roads
    go1 = signal.get(road1, "R") in GO_SIGNALS
    go2 = signal.get(road2, "R") in GO_SIGNALS
    if go1 and go2:
        return "U", last_go
    if go1:
        return "D", road1            # 도로1 진행 → 도로2의 들어오는 차선을 막는다
    if go2:
        return "B", road2            # 도로2 진행 → 도로1의 들어오는 차선을 막는다
    return full_block_pose(roads, last_go), last_go


def full_block_pose(roads: tuple[str, str], last_go: str | None) -> str:
    """둘 다 정지일 때: 방금까지 진행이던 도로를 일자로 막는다(다른 도로는 이미 절반으로 막혀 있던 쪽)."""
    return "C" if last_go == roads[1] else "A"


class Arm:
    """아두이노 팔 1대. 시리얼 쓰기를 잠그고, 받은 줄은 읽기 스레드에서 처리한다."""

    def __init__(self, name: str, roads: tuple[str, str], port) -> None:
        self.name = name
        self.roads = roads
        self.port = port                     # serial.Serial 또는 같은 메서드를 가진 객체(시험용)
        self.last_go: str | None = None      # 마지막으로 진행(G/Y)이던 도로
        self.last_sent: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)

    def start(self) -> None:
        self._reader.start()

    def send(self, line: str) -> None:
        with self._lock:
            self.port.write((line + "\n").encode("ascii"))
        if line != self.last_sent and len(line) == 1:
            print(f"[{self.name}팔] 자세 {line}")
        self.last_sent = line

    def apply_signal(self, signal: dict[str, str]) -> None:
        pose, self.last_go = choose_pose(self.roads, signal, self.last_go)
        self.send(pose)

    def block_fully(self) -> None:
        self.send(full_block_pose(self.roads, self.last_go))

    def send_presets(self, presets: dict[str, list[int]]) -> None:
        for pose in POSES:
            self.send(f"P,{pose}," + ",".join(str(int(a)) for a in presets[pose]))
            time.sleep(0.05)                 # Uno 수신 버퍼(64바이트)가 넘치지 않게

    def close(self) -> None:
        self._stop.set()
        self.port.close()

    def _read_loop(self) -> None:
        while not self._stop.is_set():
            try:
                raw = self.port.readline()
            except (serial.SerialException, OSError) as e:
                if not self._stop.is_set():
                    print(f"[{self.name}팔] 시리얼 오류: {e}")
                return
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("OK P,"):
                print(f"[{self.name}팔] {line}")


def load_config(path: Path, names: list[str]) -> dict[str, dict]:
    """arms.json에서 팔마다 roads와 자세 각도를 읽고 검사한다."""
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    config = {}
    for name in names:
        arm = data[name]
        roads = arm["roads"]
        if len(roads) != 2 or not all(r in DIRECTIONS for r in roads) or roads[0] == roads[1]:
            raise ValueError(f"{path.name}의 {name}.roads는 서로 다른 방향 2개여야 합니다: {roads}")
        for pose in POSES:
            angles = arm[pose]
            if len(angles) != 4 or not all(0 <= int(a) <= 180 for a in angles):
                raise ValueError(f"{path.name}의 {name}.{pose} 각도는 0~180 숫자 4개여야 합니다: {angles}")
        config[name] = arm
    return config


class Bridge:
    def __init__(self, arms: dict[str, Arm]) -> None:
        self.arms = arms
        self.estop = False

    def on_signal(self, payload: str) -> None:
        if self.estop:
            return
        signal = parse_signal(payload)
        if signal is None:
            print(f"[무시] 신호 형식이 틀림: {payload!r}")
            return
        for arm in self.arms.values():
            arm.apply_signal(signal)

    def on_estop(self, payload: str) -> None:
        active = payload.strip() == "1"
        if active != self.estop:
            print("비상정지!" if active else "비상정지 해제")
        self.estop = active
        if active:
            for arm in self.arms.values():
                arm.block_fully()


def parse_arm_args(values: list[str]) -> dict[str, str]:
    arms = {}
    for v in values:
        name, _, port = v.partition("=")
        name = name.strip().upper()
        if name not in ARM_NAMES or not port:
            raise SystemExit(f"--arm 형식은 N=COM4 (팔 이름 N 또는 E): {v}")
        arms[name] = port.strip()
    return arms


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--broker", default="127.0.0.1")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--arm", action="append", required=True, help="팔이름=COM포트, 여러 번 가능. 예: --arm N=COM4 --arm E=COM5")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = p.parse_args()

    ports = parse_arm_args(args.arm)
    config = load_config(args.config, list(ports))

    arms: dict[str, Arm] = {}
    for name, port in ports.items():
        ser = serial.Serial(port, SERIAL_BAUD, timeout=0.2)
        roads = tuple(config[name]["roads"])
        arms[name] = Arm(name, roads, ser)
        print(f"[{name}팔] {port} 열림, 도로1={roads[0]} 도로2={roads[1]}")
    time.sleep(BOOT_WAIT_S)
    for name, arm in arms.items():
        arm.start()
        arm.send_presets(config[name])

    bridge = Bridge(arms)
    client_name = "arm-" + "".join(sorted(arms))
    topic_hello = f"traffic/hello/{client_name}"
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_name)
    client.will_set(topic_hello, "offline", qos=1, retain=True)

    def on_connect(c, userdata, flags, reason_code, properties):
        if reason_code == 0:
            print(f"MQTT 연결: {args.broker}:{args.port}  (팔 {', '.join(arms)})")
            c.subscribe([(TOPIC_SIGNAL, 0), (TOPIC_ESTOP, 1)])
            c.publish(topic_hello, "online", qos=1, retain=True)
        else:
            print(f"MQTT 연결 실패: {reason_code}")

    def on_message(c, userdata, msg):
        payload = msg.payload.decode("utf-8", errors="replace")
        if msg.topic == TOPIC_SIGNAL:
            bridge.on_signal(payload)
        elif msg.topic == TOPIC_ESTOP:
            bridge.on_estop(payload)

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect_async(args.broker, args.port, keepalive=10)
    client.loop_start()

    try:
        while True:
            time.sleep(1)                    # 일은 MQTT 콜백이 한다. 여기서는 Ctrl+C만 기다린다
    except KeyboardInterrupt:
        print("종료")
    finally:
        for arm in arms.values():
            try:
                arm.block_fully()            # 끝낼 때 길을 막아 둔다
            except (serial.SerialException, OSError):
                pass
            arm.close()
        if client.is_connected():
            client.publish(topic_hello, "offline", qos=1, retain=True).wait_for_publish(timeout=1)
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()

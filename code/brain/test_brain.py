"""
두뇌 규칙(CLAUDE.md 4절) 시험. 브로커 없이 가짜 시간으로 돌린다.
실행:  python -m unittest brain/test_brain.py -v      (project3 폴더에서)
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from state_machine import BadMessage, Brain  # noqa: E402


class Sim:
    """가짜 시계. run(초) 만큼 0.1초씩 tick 을 돌린다."""

    def __init__(self):
        self.t = 1000.0
        self.b = Brain(self.t)

    def msg(self, topic, payload):
        self.b.handle_message(topic, payload, self.t)

    def run(self, seconds, feed=None):
        for _ in range(int(round(seconds / 0.1))):
            self.t += 0.1
            if feed:
                feed()   # 주기적으로 오는 메시지(예: 긴급차량 0.5초마다)를 흉내
            self.b.tick(self.t)

    @property
    def sig(self):
        return self.b.signal_string()


class TestBrain(unittest.TestCase):
    def test_auto_start_and_transition_order(self):
        s = Sim()
        s.run(0.5)
        self.assertEqual(s.sig, "NS:R,EW:R")      # 처음 ALL-RED 1초
        s.run(0.6)
        self.assertEqual(s.sig, "NS:G,EW:R")      # NS 먼저
        s.run(10)                                        # queue 없음 → 10초 초록
        self.assertEqual(s.sig, "NS:Y,EW:R")      # Y 1초
        s.run(1)
        self.assertEqual(s.sig, "NS:R,EW:R")      # ALL-RED 1초
        s.run(1)
        self.assertEqual(s.sig, "NS:R,EW:G")      # EW

    def test_green_time_from_queue(self):
        s = Sim()
        s.msg("traffic/queue", '{"N":3,"E":1,"S":0,"W":0}')
        self.assertEqual(s.b.green_time("NS", s.t), 8)
        self.assertEqual(s.b.green_time("EW", s.t), 6)
        s.msg("traffic/queue", '{"N":30,"E":0,"S":0,"W":0}')
        self.assertEqual(s.b.green_time("NS", s.t), 15)   # 최대 15
        self.assertEqual(s.b.green_time("EW", s.t), 5)    # 최소 5

    def test_interlock_blocks_opening(self):
        s = Sim()
        s.msg("traffic/interlock", "occupied")
        s.run(3, feed=lambda: s.msg("traffic/interlock", "occupied"))
        self.assertEqual(s.sig, "NS:R,EW:R")
        self.assertTrue(s.b.waiting_interlock)
        s.msg("traffic/interlock", "clear")
        s.run(0.2)
        self.assertEqual(s.sig, "NS:G,EW:R")

    def test_evp_opens_ew_then_returns_auto(self):
        s = Sim()
        s.run(2)                                          # NS 초록
        em = lambda: s.msg("traffic/emergency", '{"dir":"E","type":"ambulance","conf":0.9}')
        em()
        s.run(0.2, feed=em)
        self.assertEqual(s.b.mode, "EVP")
        self.assertEqual(s.sig, "NS:Y,EW:R")      # 전환 순서는 지킴
        s.run(2.5, feed=em)
        self.assertEqual(s.sig, "NS:R,EW:G")
        s.run(2.1)                                        # 2초간 안 보임 → AUTO
        self.assertEqual(s.b.mode, "AUTO")

    def test_estop_immediate_and_latched(self):
        s = Sim()
        s.run(2)
        s.msg("traffic/estop", "1")
        s.run(0.1)
        self.assertEqual(s.b.mode, "ESTOP")
        self.assertEqual(s.sig, "NS:R,EW:R")      # 노랑 없이 즉시
        ok, _ = s.b.set_user_mode("AUTO")
        self.assertFalse(ok)                              # 1 인 동안은 거부
        s.msg("traffic/estop", "0")
        s.run(3)
        self.assertEqual(s.b.mode, "ESTOP")               # 0 이 와도 유지
        ok, _ = s.b.set_user_mode("AUTO")
        self.assertTrue(ok)
        s.run(0.2)
        self.assertEqual(s.b.mode, "AUTO")

    def test_manual_pose_and_timeout(self):
        s = Sim()
        s.b.set_user_mode("MANUAL")
        pose = lambda: s.msg("traffic/pose", "STOP_NS")
        pose()
        s.run(1.5, feed=pose)
        self.assertEqual(s.sig, "NS:R,EW:G")      # STOP_NS → EW 진행
        s.run(7)                                          # 포즈 5초 없음 → ALL-RED
        self.assertEqual(s.sig, "NS:R,EW:R")
        s.b.set_manual("STOP_EW")                         # 대체 버튼
        s.run(1.2)
        self.assertEqual(s.sig, "NS:G,EW:R")

    def test_bad_messages_rejected(self):
        s = Sim()
        for topic, payload in [
            ("traffic/queue", "not json"),
            ("traffic/queue", '{"N":1}'),
            ("traffic/queue", '{"N":true,"E":0,"S":0,"W":0}'),
            ("traffic/emergency", '{"dir":"X"}'),
            ("traffic/pose", "WAVE"),
            ("traffic/interlock", "busy"),
            ("traffic/estop", "yes"),
        ]:
            with self.assertRaises(BadMessage, msg=f"{topic} {payload}"):
                s.msg(topic, payload)


if __name__ == "__main__":
    unittest.main()

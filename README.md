# AI 4거리 교통경찰관 & 긴급차량 우선 통행(EVP)

미니 4거리 교차로에서 로봇팔 2대가 신호대로 도로를 막고, 카메라(YOLO)·수신호(웹캠 포즈)·대시보드로 신호를 정한다.
트래킹 암(5축)은 팔 끝 카메라로 불량 객체(ambulance)를 찾아 따라간다. 자세한 규칙과 MQTT 약속은 [CLAUDE.md](CLAUDE.md) 참고.

## 폴더

| 폴더·파일 | 담당 | 내용 |
|---|---|---|
| `code/brain/` | ① | MQTT 두뇌(상태 기계) + 웹 대시보드 (`server.py`) |
| `firmware/arm/` | ② | 통제 팔(N·E) 아두이노 펌웨어 (PlatformIO) |
| `bridge/` | ② | MQTT ↔ 시리얼 브리지, 팔 자세 각도 `arms.json` |
| `firmware/tracker/` | ② | 트래킹 암(5축) 아두이노 펌웨어 |
| `yolo_track.py` | ② | 트래킹 암 추적 (YOLO `best_arm.pt`, 화면 MQTT 전송 `--broker`) |
| `tracker/view_stream.py` | ② | MQTT 로 오는 카메라 화면 확인용 뷰어 |
| `pose/` | ④ | 웹캠 수신호 인식 → `traffic/pose`, 화면 `traffic/pose/frame` |
| `capture_dataset.py`, `label_tool.py`, `train_arm.py` | ② | 트래킹 암 데이터셋 찍기·라벨링·학습 |
| `best.pt` / `best_arm.pt` | ③ / ② | 교차로 카메라 모델 / 트래킹 암 카메라 모델 |

## 받기

```powershell
git clone https://github.com/Kimsoohyeun/ai-traffic-police.git
cd ai-traffic-police
```

## 설치

```powershell
pip install -r code/requirements.txt          # 두뇌·대시보드 (+ pyserial: 팔 브리지·트래킹 암)
pip install pyserial
conda create -n pose python=3.11              # 포즈는 따로
conda activate pose
pip install -r pose/requirements.txt
```
torch 는 PC 의 GPU 에 맞는 것을 따로 설치한다.

## 실행 (브로커 IP 는 당일 `ipconfig` 로 확인, 예: 192.168.0.42)

```powershell
python code/brain/server.py --broker 192.168.0.42            # 대시보드 http://localhost:5000
python bridge/arm_bridge.py --broker 192.168.0.42 --arm N=COM4 --arm E=COM5
python yolo_track.py --port COM9 --broker 192.168.0.42        # 트래킹 암 + 화면 전송
python pose/pose_publisher.py --broker 192.168.0.42           # 수신호 + 화면 전송 (conda 환경 pose)
```

팔을 움직이는 프로그램(브리지, 트래킹)은 팔 주변에 손·물건이 없고 외부 5V 전원이 연결된 것을 확인한 뒤 실행한다.
COM 번호는 장치 관리자에서 확인한다. 한 COM 포트는 한 프로그램만 열 수 있다.
